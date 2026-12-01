/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuco/detail/bitwise_compare.cuh>
#include <cuco/parquet_fields.hpp>
#include <cuco/parquet_types.hpp>

#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuco::io::detail {

/**
 * @brief Parquet storage chosen for elements of type `T`.
 *
 * - `bool` and arithmetic types of 1, 2, 4 or 8 bytes keep their native Parquet type
 * - other 4- and 8-byte types are bit-cast to `uint32`/`uint64`
 * - every other size (e.g. 24-, 48- or 96-bit structs) becomes a `BYTE_ARRAY` of exactly
 *   `sizeof(T)` bytes, so the padding a wider native type would need is never stored
 */
template <typename T>
constexpr value_storage storage_of() noexcept
{
  constexpr auto size = sizeof(T);
  if constexpr (cuda::std::is_same_v<T, bool>) {
    return value_storage::boolean;
  } else if constexpr (cuda::std::is_integral_v<T> and cuda::std::is_signed_v<T>) {
    if constexpr (size == 1) { return value_storage::int8; }
    if constexpr (size == 2) { return value_storage::int16; }
    if constexpr (size == 4) { return value_storage::int32; }
    if constexpr (size == 8) { return value_storage::int64; }
    return value_storage::binary;
  } else if constexpr (cuda::std::is_integral_v<T>) {
    if constexpr (size == 1) { return value_storage::uint8; }
    if constexpr (size == 2) { return value_storage::uint16; }
    if constexpr (size == 4) { return value_storage::uint32; }
    if constexpr (size == 8) { return value_storage::uint64; }
    return value_storage::binary;
  } else if constexpr (cuda::std::is_floating_point_v<T> and size == 4) {
    return value_storage::float32;
  } else if constexpr (cuda::std::is_floating_point_v<T> and size == 8) {
    return value_storage::float64;
  } else if constexpr (size == 4) {
    return value_storage::uint32;
  } else if constexpr (size == 8) {
    return value_storage::uint64;
  } else {
    return value_storage::binary;
  }
}

/// Whether `T` is stored as a BYTE_ARRAY column
template <typename T>
inline constexpr bool is_binary_v = storage_of<T>() == value_storage::binary;

/// Unsigned integer with the same size as `T` (fixed-width storage only)
template <std::size_t N>
struct bits_of;
template <>
struct bits_of<1> {
  using type = cuda::std::uint8_t;
};
template <>
struct bits_of<2> {
  using type = cuda::std::uint16_t;
};
template <>
struct bits_of<4> {
  using type = cuda::std::uint32_t;
};
template <>
struct bits_of<8> {
  using type = cuda::std::uint64_t;
};

/// @return Human readable name of a storage
inline char const* to_string(value_storage s) noexcept
{
  switch (s) {
    case value_storage::boolean: return "boolean";
    case value_storage::int8: return "int8";
    case value_storage::int16: return "int16";
    case value_storage::int32: return "int32";
    case value_storage::int64: return "int64";
    case value_storage::uint8: return "uint8";
    case value_storage::uint16: return "uint16";
    case value_storage::uint32: return "uint32";
    case value_storage::uint64: return "uint64";
    case value_storage::float32: return "float32";
    case value_storage::float64: return "float64";
    case value_storage::binary: return "binary";
    case value_storage::structure: return "struct";
  }
  return "unknown";
}

/// @return The storage named `s`, throws if unknown
inline value_storage storage_from_string(std::string const& s)
{
  for (auto i = 0; i <= static_cast<int>(value_storage::structure); ++i) {
    auto const v = static_cast<value_storage>(i);
    if (s == to_string(v)) { return v; }
  }
  throw std::invalid_argument("cuco::io: unknown value storage '" + s + "'");
}

// ------------------------------------------------------------------------------------------------
// Leaf layout: a plain element is one leaf column, a struct declared with `parquet_fields` is one
// leaf column per member
// ------------------------------------------------------------------------------------------------

/// Accesses the whole element (plain types)
struct whole_access {
  template <typename V>
  __host__ __device__ static constexpr V& get(V& v) noexcept
  {
    return v;
  }
};

/// Accesses the member `Member` of a struct
template <auto Member>
struct member_access {
  template <typename V>
  __host__ __device__ static constexpr auto& get(V& v) noexcept
  {
    return v.*Member;
  }
};

/// Type of the data member pointed to by a pointer to member
template <typename P>
struct member_type;
template <typename C, typename M>
struct member_type<M C::*> {
  using type  = M;  ///< Member type
  using owner = C;  ///< Class declaring the member
};

/// Type of a leaf of `T` accessed through `Access`
template <typename T, typename Access>
using leaf_type_t = cuda::std::remove_cv_t<
  cuda::std::remove_reference_t<decltype(Access::get(cuda::std::declval<T&>()))>>;

/// `parquet_fields<T>::members`, or `void` if `T` has no declared members
template <typename T, typename = void>
struct members_of {
  using type = void;
};
template <typename T>
struct members_of<T, cuda::std::void_t<typename parquet_fields<T>::members>> {
  using type = typename parquet_fields<T>::members;
};

/// Leaf layout of a plain element
template <typename T, typename Members = typename members_of<T>::type>
struct layout {
  static constexpr bool is_struct         = false;
  static constexpr std::size_t num_leaves = 1;
  using accesses                          = cuda::std::tuple<whole_access>;

  static constexpr bool has_binary               = is_binary_v<T>;
  static constexpr std::int64_t max_binary_width = has_binary ? sizeof(T) : 0;

  /// @return Size of every leaf
  static constexpr std::array<std::size_t, num_leaves> sizes() noexcept { return {{sizeof(T)}}; }
  /// @return Storage of every leaf
  static constexpr std::array<value_storage, num_leaves> storages() noexcept
  {
    return {{storage_of<T>()}};
  }
  /// @return Byte offset of every leaf in `T`
  static std::array<std::size_t, num_leaves> offsets() { return {{0}}; }

  /// Calls `f(index, access)` for every leaf
  template <typename F>
  __host__ __device__ static constexpr void for_each(F&& f)
  {
    f(cuda::std::integral_constant<std::size_t, 0>{}, whole_access{});
  }
};

/// Leaf layout of a struct whose members are declared with `parquet_fields`
template <typename T, auto... Members>
struct layout<T, members<Members...>> {
  static constexpr bool is_struct         = true;
  static constexpr std::size_t num_leaves = sizeof...(Members);
  using accesses                          = cuda::std::tuple<member_access<Members>...>;

  static_assert(num_leaves > 0, "cuco::io::parquet_fields: at least one member is required");
  static_assert((cuda::std::is_base_of_v<typename member_type<decltype(Members)>::owner, T> and
                 ...),
                "cuco::io::parquet_fields: every entry must point to a data member of T");
  static_assert((not cuda::std::is_array_v<typename member_type<decltype(Members)>::type> and ...),
                "cuco::io::parquet_fields: array members are not supported, wrap them in a struct");
  static_assert(
    (cuda::std::is_trivially_copyable_v<typename member_type<decltype(Members)>::type> and ...),
    "cuco::io::parquet_fields: members must be trivially copyable");
  static_assert(((sizeof(typename member_type<decltype(Members)>::type) <= 16) and ...),
                "cuco::io::parquet_fields: members are limited to 16 bytes");
  static_assert(not cuda::std::has_unique_object_representations_v<T> or
                  (sizeof(typename member_type<decltype(Members)>::type) + ...) == sizeof(T),
                "cuco::io::parquet_fields: every member of T must be listed");

  static constexpr bool has_binary =
    (is_binary_v<typename member_type<decltype(Members)>::type> or ...);
  static constexpr std::int64_t max_binary_width =
    std::max({std::int64_t{0},
              (is_binary_v<typename member_type<decltype(Members)>::type>
                 ? static_cast<std::int64_t>(sizeof(typename member_type<decltype(Members)>::type))
                 : std::int64_t{0})...});

  /// @return Size of every member
  static constexpr std::array<std::size_t, num_leaves> sizes() noexcept
  {
    return {{sizeof(typename member_type<decltype(Members)>::type)...}};
  }
  /// @return Storage of every member
  static constexpr std::array<value_storage, num_leaves> storages() noexcept
  {
    return {{storage_of<typename member_type<decltype(Members)>::type>()...}};
  }
  /// @return Byte offset of every member in `T`
  static std::array<std::size_t, num_leaves> offsets()
  {
    T object;
    auto const* base = reinterpret_cast<unsigned char const*>(&object);
    return {{static_cast<std::size_t>(reinterpret_cast<unsigned char const*>(&(object.*Members)) -
                                      base)...}};
  }

  /// Calls `f(index, access)` for every member
  template <typename F>
  __host__ __device__ static constexpr void for_each(F&& f)
  {
    apply(f, cuda::std::make_index_sequence<num_leaves>{});
  }

 private:
  template <typename F, std::size_t... Is>
  __host__ __device__ static constexpr void apply(F& f, cuda::std::index_sequence<Is...>)
  {
    (f(cuda::std::integral_constant<std::size_t, Is>{}, cuda::std::tuple_element_t<Is, accesses>{}),
     ...);
  }
};

/// Storage of the top-level column holding elements of `T`
template <typename T>
constexpr value_storage column_storage_of() noexcept
{
  return layout<T>::is_struct ? value_storage::structure : storage_of<T>();
}

/// @return The comma separated member names of `parquet_fields<T>::names`
template <typename T>
std::vector<std::string> member_names()
{
  std::vector<std::string> names;
  std::string const all = parquet_fields<T>::names;
  std::size_t begin     = 0;
  while (begin <= all.size()) {
    auto end = all.find(',', begin);
    if (end == std::string::npos) { end = all.size(); }
    auto name        = all.substr(begin, end - begin);
    auto const first = name.find_first_not_of(" \t\n");
    auto const last  = name.find_last_not_of(" \t\n");
    names.push_back(first == std::string::npos ? std::string{}
                                               : name.substr(first, last - first + 1));
    begin = end + 1;
  }
  if (names.size() != layout<T>::num_leaves) {
    throw std::logic_error("cuco::io::parquet_fields: " + std::to_string(names.size()) +
                           " names given for " + std::to_string(layout<T>::num_leaves) +
                           " members ('" + all + "')");
  }
  return names;
}

/// @return Layout of the members of `T` (empty if `T` is stored as a single column)
template <typename T>
std::vector<field_info> fields_of()
{
  using layout_type = layout<T>;
  if constexpr (not layout_type::is_struct) {
    return {};
  } else {
    auto const names    = member_names<T>();
    auto const sizes    = layout_type::sizes();
    auto const storages = layout_type::storages();
    auto const offsets  = layout_type::offsets();
    std::vector<field_info> fields;
    for (std::size_t i = 0; i < layout_type::num_leaves; ++i) {
      fields.push_back({names[i], storages[i], sizes[i], offsets[i]});
    }
    return fields;
  }
}

// ------------------------------------------------------------------------------------------------
// Device encoders / decoders
// ------------------------------------------------------------------------------------------------

/// Output buffers of one leaf column of a chunk
struct leaf_out {
  void* data;                   ///< Fixed width: row aligned. Binary: densely packed bytes
  cuda::std::int32_t* offsets;  ///< Binary only: `n + 1` offsets
};

/**
 * @brief Encodes elements of `T` into its leaf columns.
 *
 * Fixed-width leaves are written in the first pass (`write_fixed`), BYTE_ARRAY leaves in the second
 * one (`write_binary`), once the rank of every valid row is known.
 */
template <typename T>
struct column_encoder {
  using layout_type                = layout<T>;
  static constexpr bool has_binary = layout_type::has_binary;
  cuda::std::array<leaf_out, layout_type::num_leaves> leaves;  ///< One entry per leaf

  /// Writes the fixed-width leaves of `value` at `row`
  __device__ void write_fixed(cuda::std::int64_t row, T const& value) const noexcept
  {
    layout_type::for_each([&](auto i, auto access) {
      using leaf_type = leaf_type_t<T, decltype(access)>;
      if constexpr (not is_binary_v<leaf_type>) {
        using bits_type = typename bits_of<sizeof(leaf_type)>::type;
        static_cast<bits_type*>(leaves[i].data)[row] =
          cuda::std::bit_cast<bits_type>(access.get(value));
      }
    });
  }

  /// Writes the BYTE_ARRAY leaves of `value` at `row`, whose rank among the valid rows is `rank`
  __device__ void write_binary(cuda::std::int64_t row,
                               cuda::std::int32_t rank,
                               bool valid,
                               T const& value,
                               cuda::std::int64_t n,
                               cuda::std::int32_t num_valid) const noexcept
  {
    layout_type::for_each([&](auto i, auto access) {
      using leaf_type = leaf_type_t<T, decltype(access)>;
      if constexpr (is_binary_v<leaf_type>) {
        constexpr auto width   = static_cast<cuda::std::int32_t>(sizeof(leaf_type));
        leaves[i].offsets[row] = rank * width;
        if (valid) {
          memcpy(static_cast<cuda::std::byte*>(leaves[i].data) +
                   static_cast<cuda::std::int64_t>(rank) * width,
                 &access.get(value),
                 width);
        }
        if (row == n - 1) { leaves[i].offsets[n] = num_valid * width; }
      }
    });
  }
};

/// Input buffers of one decoded leaf column
struct leaf_in {
  void const* data;                 ///< Fixed width: row aligned. Binary: densely packed bytes
  void const* offsets;              ///< Binary only: `n + 1` offsets
  cuda::std::int32_t offset_width;  ///< Binary only: 4 or 8
};

/// Offset `row` of a binary leaf
__host__ __device__ inline cuda::std::int64_t offset_at(leaf_in const& leaf,
                                                        cuda::std::int64_t row) noexcept
{
  return leaf.offset_width == 8 ? static_cast<cuda::std::int64_t const*>(leaf.offsets)[row]
                                : static_cast<cuda::std::int32_t const*>(leaf.offsets)[row];
}

/**
 * @brief Decodes the element of type `T` stored in a row of its leaf columns.
 *
 * Bytes of `T` not covered by a leaf (padding) are zero.
 */
template <typename T>
struct column_decoder {
  using value_type  = T;  ///< Decoded element type
  using layout_type = layout<T>;
  cuda::std::array<leaf_in, layout_type::num_leaves> leaves;  ///< One entry per leaf
  int* error;  ///< Set to 1 if a BYTE_ARRAY element does not have the expected size

  __host__ __device__ T operator()(cuda::std::int64_t row) const noexcept
  {
    T value;
    memset(static_cast<void*>(&value), 0, sizeof(T));
    layout_type::for_each([&](auto i, auto access) {
      using leaf_type  = leaf_type_t<T, decltype(access)>;
      auto& dst        = access.get(value);
      auto const& leaf = leaves[i];
      if constexpr (is_binary_v<leaf_type>) {
        auto const begin = offset_at(leaf, row);
        if (offset_at(leaf, row + 1) - begin !=
            static_cast<cuda::std::int64_t>(sizeof(leaf_type))) {
          *error = 1;
        } else {
          memcpy(static_cast<void*>(&dst),
                 static_cast<cuda::std::byte const*>(leaf.data) + begin,
                 sizeof(leaf_type));
        }
      } else {
        using bits_type = typename bits_of<sizeof(leaf_type)>::type;
        auto const bits = static_cast<bits_type const*>(leaf.data)[row];
        memcpy(static_cast<void*>(&dst), &bits, sizeof(leaf_type));
      }
    });
    return value;
  }
};

/// Tests bit `row` of an LSB-first validity bitmask, `nullptr` meaning "all valid"
__host__ __device__ inline bool is_valid(cuda::std::uint32_t const* mask,
                                         cuda::std::int64_t row) noexcept
{
  return mask == nullptr or ((mask[row / 32] >> (row % 32)) & 1u) != 0;
}

}  // namespace cuco::io::detail
