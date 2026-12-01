/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "parquet_test_utils.hpp"

#include <test_utils.hpp>

#include <cuco/parquet.cuh>
#include <cuco/static_multimap.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>

namespace {
constexpr std::int64_t multiplicity = 3;

template <typename Key>
auto key_iterator(std::int64_t first)
{
  return cuda::make_transform_iterator(cuda::counting_iterator<std::int64_t>{first},
                                       cuco::test::element_op<Key>{});
}

/// Each key `k` appears `multiplicity` times, with payloads derived from the pair index
template <typename Key, typename T>
auto pair_iterator()
{
  return cuda::make_transform_iterator(
    cuda::counting_iterator<std::int64_t>{0},
    cuco::test::pair_op<cuco::pair<Key, T>, static_cast<int>(multiplicity), 1, 0>{});
}

/// Sorted payloads retrieved for `num_unique` keys
template <typename Multimap>
thrust::host_vector<typename Multimap::mapped_type> retrieved_payloads(Multimap const& mm,
                                                                       std::int64_t num_unique)
{
  using key_type    = typename Multimap::key_type;
  using mapped_type = typename Multimap::mapped_type;
  auto const keys   = key_iterator<key_type>(0);
  auto const n      = mm.count(keys, keys + num_unique);
  thrust::device_vector<key_type> probe(n);
  thrust::device_vector<cuco::pair<key_type, mapped_type>> matches(n);
  auto const [probe_end, match_end] =
    mm.retrieve(keys, keys + num_unique, probe.begin(), matches.begin());
  thrust::device_vector<mapped_type> payloads(match_end - matches.begin());
  thrust::transform(
    matches.begin(),
    match_end,
    payloads.begin(),
    cuda::proclaim_return_type<mapped_type>(
      [] __device__(cuco::pair<key_type, mapped_type> const& p) { return p.second; }));
  thrust::sort(payloads.begin(), payloads.end());
  return thrust::host_vector<mapped_type>(payloads);
}
}  // namespace

TEMPLATE_TEST_CASE_SIG("static_multimap parquet round trip",
                       "[parquet][static_multimap]",
                       ((typename Key, typename T), Key, T),
                       (std::int32_t, std::int32_t),
                       (std::int64_t, std::int64_t),
                       (cuco::test::key48, std::uint16_t))
{
  using multimap_type = cuco::test::test_multimap<Key, T>;

  constexpr std::int64_t num_unique = 15'000;
  constexpr std::int64_t num_pairs  = num_unique * multiplicity;

  multimap_type mm{static_cast<std::size_t>(num_pairs * 2),
                   cuco::empty_key<Key>{cuco::test::all_ones<Key>()},
                   cuco::empty_value<T>{cuco::test::all_ones<T>()}};
  auto const pairs = pair_iterator<Key, T>();
  mm.insert(pairs, pairs + num_pairs);
  REQUIRE(mm.size() == num_pairs);

  auto const keys     = key_iterator<Key>(0);
  auto const expected = retrieved_payloads(mm, num_unique);
  REQUIRE(expected.size() == static_cast<std::size_t>(num_pairs));

  auto const compression =
    GENERATE(cuco::io::compression_type::snappy, cuco::io::compression_type::zstd);
  cuco::test::temp_file file{"multimap"};
  cuco::io::parquet_write_options write_options;
  write_options.compression = compression;
  cuco::io::write_parquet(mm, file.path, write_options);

  auto const info = cuco::io::read_parquet_info(file.path);
  REQUIRE(info.container == "static_multimap");
  REQUIRE(info.size == static_cast<std::size_t>(num_pairs));
  REQUIRE(info.cg_size == multimap_type::cg_size);
  REQUIRE(info.bucket_size == multimap_type::bucket_size);

  SECTION("Exact restore")
  {
    auto const restored = cuco::io::read_parquet<multimap_type>(file.path);
    REQUIRE(cuco::test::same_slots<true>(mm, restored));
    REQUIRE(restored.count(keys, keys + num_unique) == num_pairs);
    REQUIRE(retrieved_payloads(restored, num_unique) == expected);
  }

  SECTION("Reinsert into a smaller container")
  {
    cuco::io::parquet_read_options options;
    options.desired_load_factor = 0.8;
    auto const restored         = cuco::io::read_parquet<multimap_type>(file.path, options);
    REQUIRE(restored.capacity() < mm.capacity());
    REQUIRE(restored.size() == num_pairs);
    REQUIRE(restored.count(keys, keys + num_unique) == num_pairs);
    REQUIRE(retrieved_payloads(restored, num_unique) == expected);
  }
}
