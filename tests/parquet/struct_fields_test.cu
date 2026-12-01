/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "parquet_test_utils.hpp"

#include <test_utils.hpp>

#include <cuco/parquet.cuh>
#include <cuco/parquet_fields.hpp>
#include <cuco/static_map.cuh>
#include <cuco/static_multimap.cuh>
#include <cuco/static_set.cuh>

#include <cuda/functional>
#include <cuda/iterator>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace fields_test {

/// 12-byte struct, one uint32 column per member
struct point3 {
  point3() = default;
  __host__ __device__ constexpr point3(std::uint32_t x_, std::uint32_t y_, std::uint32_t z_)
    : x{x_}, y{y_}, z{z_}
  {
  }
  __host__ __device__ friend bool operator==(point3 const& l, point3 const& r)
  {
    return l.x == r.x and l.y == r.y and l.z == r.z;
  }
  __host__ __device__ friend bool operator!=(point3 const& l, point3 const& r)
  {
    return not(l == r);
  }
  std::uint32_t x, y, z;
};

/// 8-byte struct with members of mixed types, including a 24-bit one (a BYTE_ARRAY leaf)
struct pixel {
  pixel() = default;
  __host__ __device__ constexpr pixel(cuco::test::rgb24 c,
                                      std::uint8_t a,
                                      std::uint16_t d,
                                      std::uint16_t e)
    : color{c}, alpha{a}, depth{d}, extra{e}
  {
  }
  __host__ __device__ friend bool operator==(pixel const& l, pixel const& r)
  {
    return l.color == r.color and l.alpha == r.alpha and l.depth == r.depth and l.extra == r.extra;
  }
  __host__ __device__ friend bool operator!=(pixel const& l, pixel const& r) { return not(l == r); }
  cuco::test::rgb24 color;
  std::uint8_t alpha;
  std::uint16_t depth;
  std::uint16_t extra;
};
static_assert(sizeof(pixel) == 8);

/// 48-bit key
struct key48f {
  key48f() = default;
  __host__ __device__ constexpr key48f(std::uint16_t a_, std::uint16_t b_, std::uint16_t c_)
    : a{a_}, b{b_}, c{c_}
  {
  }
  __host__ __device__ friend bool operator==(key48f const& l, key48f const& r)
  {
    return l.a == r.a and l.b == r.b and l.c == r.c;
  }
  __host__ __device__ friend bool operator!=(key48f const& l, key48f const& r)
  {
    return not(l == r);
  }
  std::uint16_t a, b, c;
};

/// 128-bit key
struct key128f {
  key128f() = default;
  __host__ __device__ constexpr key128f(std::uint64_t lo_, std::uint64_t hi_) : lo{lo_}, hi{hi_} {}
  __host__ __device__ friend bool operator==(key128f const& l, key128f const& r)
  {
    return l.lo == r.lo and l.hi == r.hi;
  }
  __host__ __device__ friend bool operator!=(key128f const& l, key128f const& r)
  {
    return not(l == r);
  }
  std::uint64_t lo, hi;
};

/// Hashes keys of at most 8 bytes through a zero-extended uint64
template <typename T>
struct bytes_hasher {
  __host__ __device__ constexpr bytes_hasher(std::uint32_t seed = 0) : seed_{seed} {}
  __host__ __device__ std::uint32_t operator()(T const& key) const
  {
    std::uint64_t v = 0;
    memcpy(&v, &key, sizeof(T));
    return cuda::hash<std::uint64_t, cuda::hash_algorithm::xxhash_32>{seed_}(v);
  }
  std::uint32_t seed_;
};

template <typename Key>
struct hasher_for {
  using type = cuco::default_hash_function<Key>;
};
template <>
struct hasher_for<key48f> {
  using type = bytes_hasher<key48f>;
};

template <typename Key, typename T>
using map_type = cuco::static_map<Key,
                                  T,
                                  cuco::extent<std::size_t>,
                                  cuda::thread_scope_device,
                                  cuda::std::equal_to<Key>,
                                  cuco::double_hashing<4, typename hasher_for<Key>::type>>;

template <typename Key, typename T>
using multimap_type =
  cuco::static_multimap<Key,
                        T,
                        cuco::extent<std::size_t>,
                        cuda::thread_scope_device,
                        cuda::std::equal_to<Key>,
                        cuco::double_hashing<8, typename hasher_for<Key>::type>>;

/// Deterministic, unique (for i < 2^24) element derived from an index
template <typename T>
__host__ __device__ T make(std::int64_t i)
{
  auto const h = static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ull;
  if constexpr (std::is_same_v<T, point3>) {
    return point3{static_cast<std::uint32_t>(i),
                  static_cast<std::uint32_t>(h),
                  static_cast<std::uint32_t>(h >> 32)};
  } else if constexpr (std::is_same_v<T, pixel>) {
    return pixel{cuco::test::make_element<cuco::test::rgb24>(i),
                 static_cast<std::uint8_t>(i * 3),
                 static_cast<std::uint16_t>(i * 5),
                 static_cast<std::uint16_t>(h >> 48)};
  } else if constexpr (std::is_same_v<T, key48f>) {
    return key48f{static_cast<std::uint16_t>(i),
                  static_cast<std::uint16_t>(i >> 16),
                  static_cast<std::uint16_t>(h >> 48)};
  } else if constexpr (std::is_same_v<T, key128f>) {
    return key128f{static_cast<std::uint64_t>(i), h};
  } else {
    return cuco::test::make_element<T>(i);
  }
}

template <typename T>
struct make_op {
  __host__ __device__ T operator()(std::int64_t i) const { return make<T>(i); }
};

/// `pair{make<Key>(i / KeyDiv), make<T>(i * 7 + 3)}`
template <typename Key, typename T, int KeyDiv = 1>
struct make_pair_op {
  __host__ __device__ cuco::pair<Key, T> operator()(std::int64_t i) const
  {
    return {make<Key>(i / KeyDiv), make<T>(i * 7 + 3)};
  }
};

template <typename Key>
auto key_iterator(std::int64_t first)
{
  return cuda::make_transform_iterator(cuda::counting_iterator<std::int64_t>{first},
                                       make_op<Key>{});
}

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
    if (not cuco::test::bytes_equal(h_found[i], make<mapped_type>((first + i) * 7 + 3))) {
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

}  // namespace fields_test

CUCO_PARQUET_FIELDS(fields_test::point3, x, y, z)
CUCO_PARQUET_FIELDS(fields_test::pixel, color, alpha, depth, extra)
CUCO_PARQUET_FIELDS(fields_test::key48f, a, b, c)

// Explicit form of the customization point
template <>
struct cuco::io::parquet_fields<fields_test::key128f> {
  using members = cuco::io::members<&fields_test::key128f::lo, &fields_test::key128f::hi>;
  static constexpr char const* names = "lo, hi";
};

using fields_test::key128f;
using fields_test::key48f;
using fields_test::pixel;
using fields_test::point3;

TEST_CASE("parquet struct member layout", "[parquet][fields]")
{
  auto const fields = cuco::io::detail::fields_of<pixel>();
  REQUIRE(fields.size() == 4);
  REQUIRE(fields[0].name == "color");
  REQUIRE(fields[0].storage == cuco::io::value_storage::binary);
  REQUIRE(fields[0].offset == 0);
  REQUIRE(fields[1].name == "alpha");
  REQUIRE(fields[1].storage == cuco::io::value_storage::uint8);
  REQUIRE(fields[1].offset == 3);
  REQUIRE(fields[2].name == "depth");
  REQUIRE(fields[2].storage == cuco::io::value_storage::uint16);
  REQUIRE(fields[2].offset == 4);
  REQUIRE(fields[3].name == "extra");
  REQUIRE(fields[3].offset == 6);
  REQUIRE(cuco::io::detail::column_storage_of<pixel>() == cuco::io::value_storage::structure);
  REQUIRE(cuco::io::detail::column_storage_of<cuco::test::vec96>() ==
          cuco::io::value_storage::binary);
}

TEMPLATE_TEST_CASE_SIG("static_map parquet round trip with per-member columns",
                       "[parquet][fields][static_map]",
                       ((typename Key, typename T), Key, T),
                       (std::uint64_t, pixel),
                       (std::uint32_t, point3),
                       (key48f, std::uint16_t))
{
  using map_type = fields_test::map_type<Key, T>;

  constexpr std::int64_t num_keys   = 40'000;
  constexpr std::int64_t num_erased = 4'000;

  auto const compression =
    GENERATE(cuco::io::compression_type::none, cuco::io::compression_type::zstd);

  map_type map{static_cast<std::size_t>(num_keys * 2),
               cuco::empty_key<Key>{cuco::test::all_ones<Key>()},
               cuco::empty_value<T>{cuco::test::all_ones<T>()},
               cuco::erased_key<Key>{cuco::test::all_ones_but_one<Key>()}};
  auto const pairs = cuda::make_transform_iterator(cuda::counting_iterator<std::int64_t>{0},
                                                   fields_test::make_pair_op<Key, T>{});
  map.insert(pairs, pairs + num_keys);
  auto const keys = fields_test::key_iterator<Key>(0);
  map.erase(keys, keys + num_erased);
  auto const num_live = num_keys - num_erased;

  cuco::test::temp_file file{"map_fields"};
  cuco::io::parquet_write_options options;
  options.compression = compression;
  options.chunk_rows  = 30'000;
  cuco::io::write_parquet(map, file.path, options);

  auto const info = cuco::io::read_parquet_info(file.path);
  REQUIRE(info.key_storage == cuco::io::detail::column_storage_of<Key>());
  REQUIRE(info.mapped_storage == cuco::io::detail::column_storage_of<T>());
  REQUIRE(info.key_fields.size() == cuco::io::detail::fields_of<Key>().size());
  REQUIRE(info.mapped_fields.size() == cuco::io::detail::fields_of<T>().size());
  // Every member is its own leaf column, e.g. "value.x"
  for (auto const& field : info.mapped_fields) {
    INFO("value." << field.name);
    REQUIRE(info.column_uncompressed_bytes.count("value." + field.name) == 1);
  }
  for (auto const& field : info.key_fields) {
    INFO("key." << field.name);
    REQUIRE(info.column_uncompressed_bytes.count("key." + field.name) == 1);
  }

  SECTION("Exact restore")
  {
    auto const restored = cuco::io::read_parquet<map_type>(file.path);
    REQUIRE(cuco::test::same_slots<true>(map, restored));
    REQUIRE(restored.size() == num_live);
    REQUIRE(fields_test::finds_all(restored, num_erased, num_live));
    REQUIRE(fields_test::contains_none(restored, 0, num_erased));
  }

  SECTION("Reinsert into a larger container")
  {
    cuco::io::parquet_read_options read_options;
    read_options.capacity   = map.capacity() * 2;
    read_options.batch_rows = 25'000;
    auto const restored     = cuco::io::read_parquet<map_type>(file.path, read_options);
    REQUIRE(restored.size() == num_live);
    REQUIRE(fields_test::finds_all(restored, num_erased, num_live));
    REQUIRE(fields_test::contains_none(restored, 0, num_erased));
  }
}

TEST_CASE("static_set parquet round trip with per-member key columns", "[parquet][fields]")
{
  using set_type                  = cuco::static_set<key128f>;
  constexpr std::int64_t num_keys = 30'000;

  set_type set{static_cast<std::size_t>(num_keys * 2),
               cuco::empty_key<key128f>{cuco::test::all_ones<key128f>()}};
  auto const keys = fields_test::key_iterator<key128f>(0);
  set.insert(keys, keys + num_keys);

  cuco::test::temp_file file{"set_fields"};
  cuco::io::write_parquet(set, file.path);
  auto const info = cuco::io::read_parquet_info(file.path);
  REQUIRE(info.key_storage == cuco::io::value_storage::structure);
  REQUIRE(info.key_fields.size() == 2);
  REQUIRE(info.key_fields[1].name == "hi");
  REQUIRE(info.key_fields[1].offset == 8);

  auto const restored = cuco::io::read_parquet<set_type>(file.path);
  REQUIRE(cuco::test::same_slots<false>(set, restored));

  cuco::io::parquet_read_options options;
  options.capacity      = num_keys * 3;
  auto const reinserted = cuco::io::read_parquet<set_type>(file.path, options);
  thrust::device_vector<bool> found(num_keys);
  reinserted.contains(keys, keys + num_keys, found.begin());
  REQUIRE(cuco::test::all_of(found.begin(), found.end(), cuda::std::identity{}));
}

TEST_CASE("static_multimap parquet round trip with per-member key columns", "[parquet][fields]")
{
  using multimap_type                 = fields_test::multimap_type<key48f, std::uint16_t>;
  constexpr std::int64_t num_unique   = 10'000;
  constexpr std::int64_t multiplicity = 3;
  constexpr std::int64_t num_pairs    = num_unique * multiplicity;

  multimap_type mm{static_cast<std::size_t>(num_pairs * 2),
                   cuco::empty_key<key48f>{cuco::test::all_ones<key48f>()},
                   cuco::empty_value<std::uint16_t>{0xffff}};
  auto const pairs = cuda::make_transform_iterator(
    cuda::counting_iterator<std::int64_t>{0},
    fields_test::make_pair_op<key48f, std::uint16_t, static_cast<int>(multiplicity)>{});
  mm.insert(pairs, pairs + num_pairs);
  auto const keys = fields_test::key_iterator<key48f>(0);

  cuco::test::temp_file file{"multimap_fields"};
  cuco::io::write_parquet(mm, file.path);

  auto const restored = cuco::io::read_parquet<multimap_type>(file.path);
  REQUIRE(cuco::test::same_slots<true>(mm, restored));
  REQUIRE(restored.count(keys, keys + num_unique) == num_pairs);

  cuco::io::parquet_read_options options;
  options.desired_load_factor = 0.8;
  auto const reinserted       = cuco::io::read_parquet<multimap_type>(file.path, options);
  REQUIRE(reinserted.size() == num_pairs);
  REQUIRE(reinserted.count(keys, keys + num_unique) == num_pairs);
}

TEST_CASE("parquet per-member columns store each member at its own width", "[parquet][fields]")
{
  using map_type                  = fields_test::map_type<std::uint64_t, pixel>;
  constexpr std::int64_t num_keys = 200'000;

  map_type map{static_cast<std::size_t>(num_keys * 2),
               cuco::empty_key<std::uint64_t>{~0ull},
               cuco::empty_value<pixel>{cuco::test::all_ones<pixel>()}};
  auto const pairs = cuda::make_transform_iterator(
    cuda::counting_iterator<std::int64_t>{0}, fields_test::make_pair_op<std::uint64_t, pixel>{});
  map.insert(pairs, pairs + num_keys);

  cuco::test::temp_file file{"pixel"};
  cuco::io::parquet_write_options options;
  options.compression = cuco::io::compression_type::none;
  cuco::io::write_parquet(map, file.path, options);

  auto const info  = cuco::io::read_parquet_info(file.path);
  auto const bytes = [&](char const* leaf) { return info.column_uncompressed_bytes.at(leaf); };
  // Every member leaf carries one definition level bit per slot, plus page headers
  auto const levels = static_cast<std::int64_t>(map.capacity() / 8) + num_keys / 10;
  INFO("color " << bytes("value.color") << ", alpha " << bytes("value.alpha") << ", depth "
                << bytes("value.depth") << ", extra " << bytes("value.extra"));
  // 24-bit member: BYTE_ARRAY of exactly 3 bytes, no INT32 padding, no length prefix
  REQUIRE(bytes("value.color") >= num_keys * 3);
  REQUIRE(bytes("value.color") <= num_keys * 3 + levels);
  // 8-bit and 16-bit members are not stored as 4-byte INT32 values
  REQUIRE(bytes("value.alpha") < num_keys * 2);
  REQUIRE(bytes("value.depth") < num_keys * 3);
  REQUIRE(bytes("value.extra") < num_keys * 3);
}

TEST_CASE("parquet rejects member layout mismatches", "[parquet][fields]")
{
  // vec96 (12 bytes, single BYTE_ARRAY column) and point3 (12 bytes, 3 member columns)
  using blob_map   = fields_test::map_type<std::uint32_t, cuco::test::vec96>;
  using fields_map = fields_test::map_type<std::uint32_t, point3>;

  blob_map blob{1000,
                cuco::empty_key<std::uint32_t>{~0u},
                cuco::empty_value<cuco::test::vec96>{cuco::test::all_ones<cuco::test::vec96>()}};
  fields_map fields{1000,
                    cuco::empty_key<std::uint32_t>{~0u},
                    cuco::empty_value<point3>{cuco::test::all_ones<point3>()}};

  cuco::test::temp_file blob_file{"blob"};
  cuco::test::temp_file fields_file{"fields"};
  cuco::io::write_parquet(blob, blob_file.path);
  cuco::io::write_parquet(fields, fields_file.path);

  REQUIRE_THROWS_AS(cuco::io::read_parquet_into(blob_file.path, fields), std::invalid_argument);
  REQUIRE_THROWS_AS(cuco::io::read_parquet_into(fields_file.path, blob), std::invalid_argument);
  REQUIRE_NOTHROW(cuco::io::read_parquet_into(fields_file.path, fields));

  // BYTE_STREAM_SPLIT is rejected as soon as one member is an 8/16-bit integer
  cuco::io::parquet_write_options options;
  options.value_encoding = cuco::io::column_encoding::byte_stream_split;
  REQUIRE_NOTHROW(cuco::io::write_parquet(fields, fields_file.path, options));
  fields_test::map_type<std::uint64_t, pixel> pixels{
    1000,
    cuco::empty_key<std::uint64_t>{~0ull},
    cuco::empty_value<pixel>{cuco::test::all_ones<pixel>()}};
  REQUIRE_THROWS_AS(cuco::io::write_parquet(pixels, fields_file.path, options),
                    std::invalid_argument);
}
