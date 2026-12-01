/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuco/detail/error.hpp>
#include <cuco/hash_functions.cuh>
#include <cuco/probing_scheme.cuh>
#include <cuco/static_map.cuh>
#include <cuco/static_multimap.cuh>
#include <cuco/utility/traits.hpp>

#include <cuda/functional>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include <cuda_runtime_api.h>

#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace cuco {
// Floating point keys/payloads are compared bitwise; the tests never produce NaNs other than the
// all-ones sentinels
template <>
struct is_bitwise_comparable<float> : cuda::std::true_type {};
}  // namespace cuco

namespace cuco::test {

/// 24-bit element: not representable by a native Parquet type
struct rgb24 {
  rgb24() = default;
  __host__ __device__ constexpr rgb24(cuda::std::uint8_t r_,
                                      cuda::std::uint8_t g_,
                                      cuda::std::uint8_t b_)
    : r{r_}, g{g_}, b{b_}
  {
  }
  __host__ __device__ friend bool operator==(rgb24 const& x, rgb24 const& y)
  {
    return x.r == y.r and x.g == y.g and x.b == y.b;
  }
  __host__ __device__ friend bool operator!=(rgb24 const& x, rgb24 const& y) { return not(x == y); }
  cuda::std::uint8_t r, g, b;
};
static_assert(sizeof(rgb24) == 3);

/// 48-bit element
struct key48 {
  key48() = default;
  __host__ __device__ constexpr key48(cuda::std::uint16_t a_,
                                      cuda::std::uint16_t b_,
                                      cuda::std::uint16_t c_)
    : a{a_}, b{b_}, c{c_}
  {
  }
  __host__ __device__ friend bool operator==(key48 const& x, key48 const& y)
  {
    return x.a == y.a and x.b == y.b and x.c == y.c;
  }
  __host__ __device__ friend bool operator!=(key48 const& x, key48 const& y) { return not(x == y); }
  cuda::std::uint16_t a, b, c;
};

/// `cuda::hash`'s xxhash cannot bit-cast 6-byte keys (its byte holder is padded to 8 bytes)
struct key48_hasher {
  __host__ __device__ constexpr key48_hasher(cuda::std::uint32_t seed = 0) : seed_{seed} {}
  __host__ __device__ cuda::std::uint32_t operator()(key48 const& k) const
  {
    auto const v = static_cast<cuda::std::uint64_t>(k.a) |
                   (static_cast<cuda::std::uint64_t>(k.b) << 16) |
                   (static_cast<cuda::std::uint64_t>(k.c) << 32);
    return cuda::hash<cuda::std::uint64_t, cuda::hash_algorithm::xxhash_32>{seed_}(v);
  }
  cuda::std::uint32_t seed_;
};
static_assert(sizeof(key48) == 6);

/// 96-bit element
struct vec96 {
  vec96() = default;
  __host__ __device__ constexpr vec96(cuda::std::uint32_t x_,
                                      cuda::std::uint32_t y_,
                                      cuda::std::uint32_t z_)
    : x{x_}, y{y_}, z{z_}
  {
  }
  __host__ __device__ friend bool operator==(vec96 const& l, vec96 const& r)
  {
    return l.x == r.x and l.y == r.y and l.z == r.z;
  }
  __host__ __device__ friend bool operator!=(vec96 const& l, vec96 const& r) { return not(l == r); }
  cuda::std::uint32_t x, y, z;
};
static_assert(sizeof(vec96) == 12);

/// 128-bit element
struct key128 {
  key128() = default;
  __host__ __device__ constexpr key128(cuda::std::uint64_t lo_, cuda::std::uint64_t hi_)
    : lo{lo_}, hi{hi_}
  {
  }
  __host__ __device__ friend bool operator==(key128 const& l, key128 const& r)
  {
    return l.lo == r.lo and l.hi == r.hi;
  }
  __host__ __device__ friend bool operator!=(key128 const& l, key128 const& r)
  {
    return not(l == r);
  }
  cuda::std::uint64_t lo, hi;
};
static_assert(sizeof(key128) == 16);

/// Deterministic element derived from an index (never all-ones, which is used as sentinel)
template <typename T>
__host__ __device__ T make_element(cuda::std::int64_t i)
{
  auto const h = static_cast<cuda::std::uint64_t>(i) * 0x9E3779B97F4A7C15ull;
  if constexpr (cuda::std::is_same_v<T, rgb24>) {
    return rgb24{static_cast<cuda::std::uint8_t>(i),
                 static_cast<cuda::std::uint8_t>(i >> 8),
                 static_cast<cuda::std::uint8_t>(i >> 16)};
  } else if constexpr (cuda::std::is_same_v<T, key48>) {
    return key48{static_cast<cuda::std::uint16_t>(i),
                 static_cast<cuda::std::uint16_t>(i >> 16),
                 static_cast<cuda::std::uint16_t>(h >> 48)};
  } else if constexpr (cuda::std::is_same_v<T, vec96>) {
    return vec96{static_cast<cuda::std::uint32_t>(i),
                 static_cast<cuda::std::uint32_t>(h),
                 static_cast<cuda::std::uint32_t>(h >> 32)};
  } else if constexpr (cuda::std::is_same_v<T, key128>) {
    return key128{static_cast<cuda::std::uint64_t>(i), h};
  } else {
    return static_cast<T>(i);
  }
}

/// Hasher for 24-bit keys
struct rgb24_hasher {
  __host__ __device__ constexpr rgb24_hasher(cuda::std::uint32_t seed = 0) : seed_{seed} {}
  __host__ __device__ cuda::std::uint32_t operator()(rgb24 const& k) const
  {
    auto const v = static_cast<cuda::std::uint32_t>(k.r) |
                   (static_cast<cuda::std::uint32_t>(k.g) << 8) |
                   (static_cast<cuda::std::uint32_t>(k.b) << 16);
    return cuda::hash<cuda::std::uint32_t, cuda::hash_algorithm::xxhash_32>{seed_}(v);
  }
  cuda::std::uint32_t seed_;
};

/// Hash function used by the tests for a key type
template <typename Key>
struct test_hasher {
  using type = cuco::default_hash_function<Key>;
};
template <>
struct test_hasher<key48> {
  using type = key48_hasher;
};
template <>
struct test_hasher<rgb24> {
  using type = rgb24_hasher;
};

/// `static_map` with the default configuration, except for the test hasher
template <typename Key, typename T>
using test_map = cuco::static_map<Key,
                                  T,
                                  cuco::extent<std::size_t>,
                                  cuda::thread_scope_device,
                                  cuda::std::equal_to<Key>,
                                  cuco::double_hashing<4, typename test_hasher<Key>::type>>;

/// `static_multimap` with the default configuration, except for the test hasher
template <typename Key, typename T>
using test_multimap =
  cuco::static_multimap<Key,
                        T,
                        cuco::extent<std::size_t>,
                        cuda::thread_scope_device,
                        cuda::std::equal_to<Key>,
                        cuco::double_hashing<8, typename test_hasher<Key>::type>>;

/// Functor form of `make_element` (extended lambdas cannot live in `auto` functions)
template <typename T>
struct element_op {
  __host__ __device__ T operator()(cuda::std::int64_t i) const { return make_element<T>(i); }
};

/// `pair{make_element<Key>(i / KeyDiv), make_element<T>(i * PayloadMul + PayloadAdd)}`
template <typename Pair, int KeyDiv, int PayloadMul, int PayloadAdd>
struct pair_op {
  __host__ __device__ Pair operator()(cuda::std::int64_t i) const
  {
    return Pair{make_element<typename Pair::first_type>(i / KeyDiv),
                make_element<typename Pair::second_type>(i * PayloadMul + PayloadAdd)};
  }
};

/// All-ones sentinel
template <typename T>
T all_ones()
{
  T value;
  std::memset(static_cast<void*>(&value), 0xff, sizeof(T));
  return value;
}

/// All-ones minus one in the first byte (erased sentinel)
template <typename T>
T all_ones_but_one()
{
  T value                                     = all_ones<T>();
  reinterpret_cast<unsigned char*>(&value)[0] = 0xfe;
  return value;
}

template <typename T>
bool bytes_equal(T const& a, T const& b)
{
  return std::memcmp(&a, &b, sizeof(T)) == 0;
}

/// Unique temporary file path, removed on destruction
struct temp_file {
  std::string path;

  explicit temp_file(std::string const& name)
  {
    static std::atomic<int> counter{0};
    path = (std::filesystem::temp_directory_path() /
            ("cuco_parquet_" + std::to_string(::getpid()) + "_" + std::to_string(counter++) + "_" +
             name + ".parquet"))
             .string();
  }
  ~temp_file()
  {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
  [[nodiscard]] std::uintmax_t size() const { return std::filesystem::file_size(path); }
};

/// Copies the slot array of a container to the host
template <typename Container>
std::vector<typename Container::value_type> host_slots(Container const& container)
{
  std::vector<typename Container::value_type> slots(container.capacity());
  CUCO_CUDA_TRY(cudaMemcpy(slots.data(),
                           container.data(),
                           sizeof(typename Container::value_type) * slots.size(),
                           cudaMemcpyDeviceToHost));
  return slots;
}

/// Whether two containers have bitwise identical slots (padding bytes excluded)
template <bool HasPayload, typename Container>
bool same_slots(Container const& a, Container const& b)
{
  if (a.capacity() != b.capacity()) { return false; }
  auto const sa = host_slots(a);
  auto const sb = host_slots(b);
  for (std::size_t i = 0; i < sa.size(); ++i) {
    if constexpr (HasPayload) {
      if (not bytes_equal(sa[i].first, sb[i].first) or
          not bytes_equal(sa[i].second, sb[i].second)) {
        return false;
      }
    } else {
      if (not bytes_equal(sa[i], sb[i])) { return false; }
    }
  }
  return true;
}

}  // namespace cuco::test
