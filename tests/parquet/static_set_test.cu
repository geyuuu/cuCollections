/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "parquet_test_utils.hpp"

#include <test_utils.hpp>

#include <cuco/parquet.cuh>
#include <cuco/static_multiset.cuh>
#include <cuco/static_set.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <thrust/device_vector.h>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>
#include <stdexcept>

namespace {
template <typename Key>
auto key_iterator(std::int64_t first)
{
  return cuda::make_transform_iterator(cuda::counting_iterator<std::int64_t>{first},
                                       cuco::test::element_op<Key>{});
}

template <typename Set, typename It>
bool contains_all(Set const& set, It first, std::int64_t n)
{
  thrust::device_vector<bool> found(n);
  set.contains(first, first + n, found.begin());
  return cuco::test::all_of(found.begin(), found.end(), cuda::std::identity{});
}

template <typename Set, typename It>
bool contains_none(Set const& set, It first, std::int64_t n)
{
  thrust::device_vector<bool> found(n);
  set.contains(first, first + n, found.begin());
  return cuco::test::none_of(found.begin(), found.end(), cuda::std::identity{});
}
}  // namespace

TEMPLATE_TEST_CASE("static_set parquet round trip",
                   "[parquet][static_set]",
                   std::int32_t,
                   std::uint64_t,
                   float,
                   cuco::test::key128)
{
  using key_type = TestType;
  using set_type = cuco::static_set<key_type>;

  constexpr std::int64_t num_keys   = 50'000;
  constexpr std::int64_t num_erased = 5'000;

  auto const compression = GENERATE(cuco::io::compression_type::none,
                                    cuco::io::compression_type::snappy,
                                    cuco::io::compression_type::zstd,
                                    cuco::io::compression_type::lz4);

  set_type set{static_cast<std::size_t>(num_keys * 2),
               cuco::empty_key<key_type>{cuco::test::all_ones<key_type>()},
               cuco::erased_key<key_type>{cuco::test::all_ones_but_one<key_type>()}};
  auto const keys = key_iterator<key_type>(1);
  set.insert(keys, keys + num_keys);
  set.erase(keys, keys + num_erased);  // leaves tombstones behind
  auto const live_keys = keys + num_erased;
  auto const num_live  = num_keys - num_erased;
  REQUIRE(set.size() == num_live);

  cuco::test::temp_file file{"set"};
  cuco::io::parquet_write_options write_options;
  write_options.compression = compression;
  cuco::io::write_parquet(set, file.path, write_options);

  auto const info = cuco::io::read_parquet_info(file.path);
  REQUIRE(info.container == "static_set");
  REQUIRE(info.capacity == set.capacity());
  REQUIRE(info.size == static_cast<std::size_t>(num_live));
  REQUIRE(info.num_erased == static_cast<std::size_t>(num_erased));
  REQUIRE(info.has_erased_key());
  REQUIRE_FALSE(info.has_payload);
  REQUIRE(info.key_size == sizeof(key_type));
  REQUIRE(info.key_storage == cuco::io::detail::storage_of<key_type>());
  REQUIRE(cuco::test::bytes_equal(info.empty_key_sentinel<key_type>(), set.empty_key_sentinel()));

  SECTION("Exact restore rebuilds the identical slot array")
  {
    auto const restored = cuco::io::read_parquet<set_type>(file.path);
    REQUIRE(restored.capacity() == set.capacity());
    REQUIRE(cuco::test::same_slots<false>(set, restored));
    REQUIRE(restored.size() == num_live);
    REQUIRE(contains_all(restored, live_keys, num_live));
    REQUIRE(contains_none(restored, keys, num_erased));
  }

  SECTION("Exact restore into a user constructed container")
  {
    set_type target{set.capacity(),
                    cuco::empty_key<key_type>{cuco::test::all_ones<key_type>()},
                    cuco::erased_key<key_type>{cuco::test::all_ones_but_one<key_type>()}};
    cuco::io::parquet_read_options options;
    options.mode   = cuco::io::restore_mode::exact;
    options.verify = cuco::io::verify_mode::full;
    REQUIRE(cuco::io::read_parquet_into(file.path, target, options) ==
            cuco::io::restore_mode::exact);
    REQUIRE(cuco::test::same_slots<false>(set, target));
  }

  SECTION("Reinsert into a larger container")
  {
    cuco::io::parquet_read_options options;
    options.capacity    = set.capacity() * 3;
    auto const restored = cuco::io::read_parquet<set_type>(file.path, options);
    REQUIRE(restored.capacity() >= set.capacity() * 3);
    REQUIRE(restored.size() == num_live);
    REQUIRE(contains_all(restored, live_keys, num_live));
    REQUIRE(contains_none(restored, keys, num_erased));
  }

  SECTION("Reinsert sized by load factor (shrinks the container)")
  {
    cuco::io::parquet_read_options options;
    options.desired_load_factor = 0.9;
    auto const restored         = cuco::io::read_parquet<set_type>(file.path, options);
    REQUIRE(restored.capacity() < set.capacity());
    REQUIRE(restored.capacity() >= static_cast<std::size_t>(num_live / 0.9));
    REQUIRE(restored.size() == num_live);
    REQUIRE(contains_all(restored, live_keys, num_live));
  }

  SECTION("Forced reinsert at the same capacity drops the tombstones")
  {
    set_type target{set.capacity(),
                    cuco::empty_key<key_type>{cuco::test::all_ones<key_type>()},
                    cuco::erased_key<key_type>{cuco::test::all_ones_but_one<key_type>()}};
    target.insert(keys, keys + 10);  // previous contents are replaced
    cuco::io::parquet_read_options options;
    options.mode = cuco::io::restore_mode::reinsert;
    REQUIRE(cuco::io::read_parquet_into(file.path, target, options) ==
            cuco::io::restore_mode::reinsert);
    REQUIRE(target.size() == num_live);
    REQUIRE(contains_all(target, live_keys, num_live));
    REQUIRE(contains_none(target, keys, num_erased));
  }

  SECTION("Exact restore into a different capacity is rejected")
  {
    set_type target{set.capacity() * 2,
                    cuco::empty_key<key_type>{cuco::test::all_ones<key_type>()},
                    cuco::erased_key<key_type>{cuco::test::all_ones_but_one<key_type>()}};
    cuco::io::parquet_read_options options;
    options.mode = cuco::io::restore_mode::exact;
    REQUIRE_THROWS_AS(cuco::io::read_parquet_into(file.path, target, options),
                      std::invalid_argument);
  }

  SECTION("A container that is too small is rejected")
  {
    set_type target{static_cast<std::size_t>(num_live / 2),
                    cuco::empty_key<key_type>{cuco::test::all_ones<key_type>()}};
    REQUIRE_THROWS_AS(cuco::io::read_parquet_into(file.path, target), std::invalid_argument);
  }
}

TEST_CASE("static_set parquet chunk and row group boundaries", "[parquet][static_set]")
{
  using key_type = std::int64_t;
  using set_type = cuco::static_set<key_type>;

  constexpr std::int64_t num_keys = 100'000;
  set_type set{static_cast<std::size_t>(num_keys * 1.7), cuco::empty_key<key_type>{-1}};
  auto const keys = key_iterator<key_type>(0);
  set.insert(keys, keys + num_keys);

  cuco::test::temp_file file{"set_chunks"};
  cuco::io::parquet_write_options write_options;
  write_options.chunk_rows          = 10'000;  // not a multiple of 32, rounded down to 9'984
  write_options.row_group_size_rows = 7'000;
  cuco::io::write_parquet(set, file.path, write_options);

  auto const info = cuco::io::read_parquet_info(file.path);
  REQUIRE(info.row_group_num_rows.size() > 20);
  REQUIRE(info.num_erased == 0);
  REQUIRE_FALSE(info.has_erased_key());

  auto const batch_rows = GENERATE(std::size_t{1}, std::size_t{12'345}, std::size_t{1} << 24);
  cuco::io::parquet_read_options options;
  options.batch_rows = batch_rows;
  options.verify     = cuco::io::verify_mode::full;

  auto const restored = cuco::io::read_parquet<set_type>(file.path, options);
  REQUIRE(cuco::test::same_slots<false>(set, restored));

  options.capacity      = num_keys * 4;
  auto const reinserted = cuco::io::read_parquet<set_type>(file.path, options);
  REQUIRE(reinserted.size() == num_keys);
  REQUIRE(contains_all(reinserted, keys, num_keys));
}

TEST_CASE("static_set parquet detects a different hash seed", "[parquet][static_set]")
{
  using key_type                  = std::int32_t;
  using hasher                    = cuda::hash<key_type, cuda::hash_algorithm::xxhash_32>;
  using probing                   = cuco::double_hashing<4, hasher>;
  using set_type                  = cuco::static_set<key_type,
                                                     cuco::extent<std::size_t>,
                                                     cuda::thread_scope_device,
                                                     cuda::std::equal_to<key_type>,
                                                     probing>;
  constexpr std::int64_t num_keys = 20'000;

  set_type set{static_cast<std::size_t>(num_keys * 2),
               cuco::empty_key<key_type>{-1},
               cuda::std::equal_to<key_type>{},
               probing{hasher{12345u}, hasher{678u}}};
  auto const keys = key_iterator<key_type>(0);
  set.insert(keys, keys + num_keys);

  cuco::test::temp_file file{"set_seed"};
  cuco::io::write_parquet(set, file.path);

  SECTION("automatic mode falls back to reinsert")
  {
    // Same type and capacity, but default seeds: the layout check passes, verification fails
    set_type target{set.capacity(), cuco::empty_key<key_type>{-1}};
    REQUIRE(cuco::io::read_parquet_into(file.path, target) == cuco::io::restore_mode::reinsert);
    REQUIRE(target.size() == num_keys);
    REQUIRE(contains_all(target, keys, num_keys));
  }

  SECTION("exact mode throws and leaves the container empty")
  {
    set_type target{set.capacity(), cuco::empty_key<key_type>{-1}};
    cuco::io::parquet_read_options options;
    options.mode = cuco::io::restore_mode::exact;
    REQUIRE_THROWS_AS(cuco::io::read_parquet_into(file.path, target, options), std::runtime_error);
    REQUIRE(target.size() == 0);
  }

  SECTION("matching seeds restore exactly")
  {
    set_type target{set.capacity(),
                    cuco::empty_key<key_type>{-1},
                    cuda::std::equal_to<key_type>{},
                    probing{hasher{12345u}, hasher{678u}}};
    REQUIRE(cuco::io::read_parquet_into(file.path, target) == cuco::io::restore_mode::exact);
    REQUIRE(cuco::test::same_slots<false>(set, target));
  }
}

TEST_CASE("static_multiset parquet round trip", "[parquet][static_multiset]")
{
  using key_type = std::int32_t;
  using set_type = cuco::static_multiset<key_type>;

  constexpr std::int64_t num_keys = 30'000;
  set_type set{static_cast<std::size_t>(num_keys * 2), cuco::empty_key<key_type>{-1}};
  auto const keys = cuda::make_transform_iterator(
    cuda::counting_iterator<std::int64_t>{0},
    cuda::proclaim_return_type<key_type>(
      [] __device__(std::int64_t i) { return static_cast<key_type>(i / 3); }));
  set.insert(keys, keys + num_keys);

  cuco::test::temp_file file{"multiset"};
  cuco::io::write_parquet(set, file.path);

  auto const restored = cuco::io::read_parquet<set_type>(file.path);
  REQUIRE(cuco::test::same_slots<false>(set, restored));
  REQUIRE(restored.count(keys, keys + num_keys) == set.count(keys, keys + num_keys));

  cuco::io::parquet_read_options options;
  options.capacity      = num_keys * 3;
  auto const reinserted = cuco::io::read_parquet<set_type>(file.path, options);
  REQUIRE(reinserted.size() == num_keys);
  REQUIRE(reinserted.count(keys, keys + num_keys) == set.count(keys, keys + num_keys));
}

TEST_CASE("parquet rejects incompatible containers", "[parquet]")
{
  cuco::static_set<std::int32_t> set{1000, cuco::empty_key<std::int32_t>{-1}};
  auto const keys = key_iterator<std::int32_t>(0);
  set.insert(keys, keys + 100);
  cuco::test::temp_file file{"incompatible"};
  cuco::io::write_parquet(set, file.path);

  cuco::static_set<std::int64_t> wider{1000, cuco::empty_key<std::int64_t>{-1}};
  REQUIRE_THROWS_AS(cuco::io::read_parquet_into(file.path, wider), std::invalid_argument);

  cuco::static_set<float> other_type{1000, cuco::empty_key<float>{-1.f}};
  REQUIRE_THROWS_AS(cuco::io::read_parquet_into(file.path, other_type), std::invalid_argument);

  REQUIRE_THROWS_AS(cuco::io::read_parquet_info(file.path + ".missing"), std::runtime_error);
  REQUIRE_THROWS_AS(cuco::io::write_parquet(set, "/nonexistent-cuco-dir/set.parquet"),
                    std::runtime_error);

  cuco::io::parquet_write_options options;
  options.user_metadata["cuco.capacity"] = "1";
  REQUIRE_THROWS_AS(cuco::io::write_parquet(set, file.path, options), std::invalid_argument);

  options.user_metadata = {{"owner", "test"}};
  cuco::io::write_parquet(set, file.path, options);
  REQUIRE(cuco::io::read_parquet_info(file.path).metadata.at("owner") == "test");
}
