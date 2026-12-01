/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "parquet_test_utils.hpp"

#include <test_utils.hpp>

#include <cuco/parquet.cuh>
#include <cuco/static_map.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>

namespace {
template <typename Key>
auto key_iterator(std::int64_t first)
{
  return cuda::make_transform_iterator(cuda::counting_iterator<std::int64_t>{first},
                                       cuco::test::element_op<Key>{});
}

template <typename Key, typename T>
auto pair_iterator(std::int64_t first)
{
  return cuda::make_transform_iterator(cuda::counting_iterator<std::int64_t>{first},
                                       cuco::test::pair_op<cuco::pair<Key, T>, 1, 7, 3>{});
}

/// Every key of `[first, first + n)` maps to its expected payload
template <typename Map>
bool finds_all(Map const& map, std::int64_t first, std::int64_t n)
{
  using key_type    = typename Map::key_type;
  using mapped_type = typename Map::mapped_type;
  thrust::device_vector<mapped_type> found(n);
  auto const keys = key_iterator<key_type>(first);
  map.find(keys, keys + n, found.begin());
  thrust::host_vector<mapped_type> h_found = found;
  for (std::int64_t i = 0; i < n; ++i) {
    if (not cuco::test::bytes_equal(h_found[i],
                                    cuco::test::make_element<mapped_type>((first + i) * 7 + 3))) {
      return false;
    }
  }
  return true;
}

template <typename Map>
bool contains_none(Map const& map, std::int64_t first, std::int64_t n)
{
  thrust::device_vector<bool> found(n);
  auto const keys = key_iterator<typename Map::key_type>(first);
  map.contains(keys, keys + n, found.begin());
  return cuco::test::none_of(found.begin(), found.end(), cuda::std::identity{});
}
}  // namespace

// Key/payload combinations whose slots cuco can CAS, including 24-, 48- and 96-bit structs that
// have no native Parquet type and are stored as BYTE_ARRAY.
// Slots must not contain padding: cuco CASes the whole slot of <= 8-byte pairs, including
// uninitialized padding bytes, so e.g. `static_map<uint32_t, rgb24>` (7 bytes padded to 8) can
// livelock in `insert` independently of persistence.
TEMPLATE_TEST_CASE_SIG("static_map parquet round trip",
                       "[parquet][static_map]",
                       ((typename Key, typename T), Key, T),
                       (std::int64_t, float),
                       (std::int32_t, std::int32_t),
                       (cuco::test::rgb24, std::uint8_t),
                       (cuco::test::key48, std::uint16_t),
                       (std::uint32_t, cuco::test::vec96))
{
  using map_type = cuco::test::test_map<Key, T>;

  constexpr std::int64_t num_keys   = 40'000;
  constexpr std::int64_t num_erased = 4'000;

  auto const compression =
    GENERATE(cuco::io::compression_type::none, cuco::io::compression_type::zstd);

  map_type map{static_cast<std::size_t>(num_keys * 2),
               cuco::empty_key<Key>{cuco::test::all_ones<Key>()},
               cuco::empty_value<T>{cuco::test::all_ones<T>()},
               cuco::erased_key<Key>{cuco::test::all_ones_but_one<Key>()}};
  auto const pairs = pair_iterator<Key, T>(0);
  map.insert(pairs, pairs + num_keys);
  auto const keys = key_iterator<Key>(0);
  map.erase(keys, keys + num_erased);
  auto const num_live = num_keys - num_erased;
  REQUIRE(map.size() == num_live);

  cuco::test::temp_file file{"map"};
  cuco::io::parquet_write_options write_options;
  write_options.compression = compression;
  write_options.chunk_rows  = 30'000;  // several chunks
  cuco::io::write_parquet(map, file.path, write_options);

  auto const info = cuco::io::read_parquet_info(file.path);
  REQUIRE(info.container == "static_map");
  REQUIRE(info.has_payload);
  REQUIRE(info.size == static_cast<std::size_t>(num_live));
  REQUIRE(info.num_erased == static_cast<std::size_t>(num_erased));
  REQUIRE(info.key_storage == cuco::io::detail::storage_of<Key>());
  REQUIRE(info.mapped_storage == cuco::io::detail::storage_of<T>());
  REQUIRE(info.mapped_size == sizeof(T));
  REQUIRE(cuco::test::bytes_equal(info.empty_value_sentinel<T>(), map.empty_value_sentinel()));

  SECTION("Exact restore")
  {
    auto const restored = cuco::io::read_parquet<map_type>(file.path);
    REQUIRE(cuco::test::same_slots<true>(map, restored));
    REQUIRE(restored.size() == num_live);
    REQUIRE(finds_all(restored, num_erased, num_live));
    REQUIRE(contains_none(restored, 0, num_erased));
  }

  SECTION("Reinsert into a larger container")
  {
    cuco::io::parquet_read_options options;
    options.capacity    = map.capacity() * 2;
    options.batch_rows  = 25'000;
    auto const restored = cuco::io::read_parquet<map_type>(file.path, options);
    REQUIRE(restored.capacity() >= map.capacity() * 2);
    REQUIRE(restored.size() == num_live);
    REQUIRE(finds_all(restored, num_erased, num_live));
    REQUIRE(contains_none(restored, 0, num_erased));
  }

  SECTION("Reinsert into a container with other sentinels")
  {
    map_type target{static_cast<std::size_t>(num_live * 1.5),
                    cuco::empty_key<Key>{cuco::test::make_element<Key>(-5)},
                    cuco::empty_value<T>{cuco::test::make_element<T>(0)}};
    REQUIRE(cuco::io::read_parquet_into(file.path, target) == cuco::io::restore_mode::reinsert);
    REQUIRE(target.size() == num_live);
    REQUIRE(finds_all(target, num_erased, num_live));
  }
}

TEST_CASE("static_map parquet BYTE_ARRAY columns store no padding", "[parquet][static_map]")
{
  // A 24-bit key has no native Parquet type. Stored as BYTE_ARRAY with DELTA_LENGTH_BYTE_ARRAY,
  // the uncompressed key column must hold ~3 bytes per element: not 4 (padding to INT32) nor 7
  // (PLAIN BYTE_ARRAY with its 4-byte length prefix). Empty slots only cost their definition level.
  constexpr std::int64_t num_keys = 200'000;
  using map_type                  = cuco::test::test_map<cuco::test::rgb24, std::uint8_t>;

  map_type map{static_cast<std::size_t>(num_keys * 2),
               cuco::empty_key<cuco::test::rgb24>{cuco::test::all_ones<cuco::test::rgb24>()},
               cuco::empty_value<std::uint8_t>{0xff}};
  auto const pairs = pair_iterator<cuco::test::rgb24, std::uint8_t>(0);
  map.insert(pairs, pairs + num_keys);
  REQUIRE(map.size() == num_keys);

  cuco::test::temp_file file{"map_rgb24"};
  cuco::io::parquet_write_options options;
  options.compression = cuco::io::compression_type::none;
  cuco::io::write_parquet(map, file.path, options);

  auto const info = cuco::io::read_parquet_info(file.path);
  REQUIRE(info.key_storage == cuco::io::value_storage::binary);
  REQUIRE(info.column_uncompressed_bytes.count("key") == 1);
  auto const key_bytes = info.column_uncompressed_bytes.at("key");
  // Definition levels: 1 bit per slot, i.e. capacity / 8 bytes
  auto const level_bytes = static_cast<std::int64_t>(map.capacity() / 8);
  INFO("key column: " << key_bytes << " bytes for " << num_keys << " keys in " << map.capacity()
                      << " slots");
  REQUIRE(key_bytes >= num_keys * 3);
  REQUIRE(key_bytes <= num_keys * 3 + level_bytes + num_keys / 10);

  auto const restored = cuco::io::read_parquet<map_type>(file.path);
  REQUIRE(cuco::test::same_slots<true>(map, restored));
  REQUIRE(finds_all(restored, 0, num_keys));
}

TEST_CASE("static_map parquet 16-bit columns are not padded to INT32", "[parquet][static_map]")
{
  // Parquet stores 16-bit integers as INT32: PLAIN would spend 4 bytes per value
  constexpr std::int64_t num_keys = 200'000;
  using map_type                  = cuco::test::test_map<cuco::test::key48, std::uint16_t>;
  map_type map{static_cast<std::size_t>(num_keys * 2),
               cuco::empty_key<cuco::test::key48>{cuco::test::all_ones<cuco::test::key48>()},
               cuco::empty_value<std::uint16_t>{0xffff}};
  auto const pairs = pair_iterator<cuco::test::key48, std::uint16_t>(0);
  map.insert(pairs, pairs + num_keys);

  cuco::test::temp_file file{"map_u16"};
  cuco::io::parquet_write_options options;
  options.compression = cuco::io::compression_type::none;

  SECTION("automatic encoding packs them below 4 bytes per value")
  {
    cuco::io::write_parquet(map, file.path, options);
    auto const value_bytes =
      cuco::io::read_parquet_info(file.path).column_uncompressed_bytes.at("value");
    INFO("value column: " << value_bytes << " bytes for " << num_keys << " values");
    REQUIRE(value_bytes < num_keys * 3);
    auto const restored = cuco::io::read_parquet<map_type>(file.path);
    REQUIRE(cuco::test::same_slots<true>(map, restored));
  }

  SECTION("BYTE_STREAM_SPLIT, which libcudf cannot read back for 16-bit columns, is rejected")
  {
    options.value_encoding = cuco::io::column_encoding::byte_stream_split;
    REQUIRE_THROWS_AS(cuco::io::write_parquet(map, file.path, options), std::invalid_argument);
  }
}
