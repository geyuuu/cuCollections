/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/**
 * @file parquet_fields.hpp
 * @brief Opt-in description of the members of a struct key or payload, so that
 * `cuco::io::write_parquet` stores every member in its own Parquet column.
 *
 * By default a struct is persisted as a single column holding its raw bytes (bit-cast to
 * `uint32`/`uint64` for 4/8-byte structs, `BYTE_ARRAY` otherwise). Once its members are
 * declared, it is persisted as a Parquet `STRUCT` column whose children are the members, e.g.
 * `value.x`, `value.y`, `value.z`. Each member then gets its own encoding and compression, is
 * visible to other Parquet readers, and padding between members is not stored.
 *
 * @code
 * struct vec96 { std::uint32_t x, y, z; };
 * CUCO_PARQUET_FIELDS(vec96, x, y, z)  // at global namespace scope
 *
 * // equivalent explicit specialization
 * template <>
 * struct cuco::io::parquet_fields<vec96> {
 *   using members = cuco::io::members<&vec96::x, &vec96::y, &vec96::z>;
 *   static constexpr char const* names = "x, y, z";
 * };
 * @endcode
 *
 * Requirements:
 * - every member must be listed (checked at compile time when the struct has no padding)
 * - members must be trivially copyable, non-array and at most 16 bytes; each member is stored
 *   like a top-level element of its type (native Parquet type, `uint32`/`uint64` bit pattern,
 *   or a `BYTE_ARRAY` of `sizeof(member)` bytes). Nested structs are not expanded further
 * - `names` holds the comma separated column names, in the order of `members`
 */

namespace cuco::io {

/// List of pointers to data members (`&T::member`)
template <auto... Members>
struct members {};

/**
 * @brief Customization point: specialize with `members` and `names` (or use
 * `CUCO_PARQUET_FIELDS`) to persist the members of `T` as separate columns.
 */
template <typename T, typename Enable = void>
struct parquet_fields {};

}  // namespace cuco::io

/// @cond
#define CUCO_PARQUET_DETAIL_MEMBER(T, m)        &T::m
#define CUCO_PARQUET_DETAIL_FE_1(F, T, a)       F(T, a)
#define CUCO_PARQUET_DETAIL_FE_2(F, T, a, ...)  F(T, a), CUCO_PARQUET_DETAIL_FE_1(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_3(F, T, a, ...)  F(T, a), CUCO_PARQUET_DETAIL_FE_2(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_4(F, T, a, ...)  F(T, a), CUCO_PARQUET_DETAIL_FE_3(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_5(F, T, a, ...)  F(T, a), CUCO_PARQUET_DETAIL_FE_4(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_6(F, T, a, ...)  F(T, a), CUCO_PARQUET_DETAIL_FE_5(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_7(F, T, a, ...)  F(T, a), CUCO_PARQUET_DETAIL_FE_6(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_8(F, T, a, ...)  F(T, a), CUCO_PARQUET_DETAIL_FE_7(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_9(F, T, a, ...)  F(T, a), CUCO_PARQUET_DETAIL_FE_8(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_10(F, T, a, ...) F(T, a), CUCO_PARQUET_DETAIL_FE_9(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_11(F, T, a, ...) \
  F(T, a), CUCO_PARQUET_DETAIL_FE_10(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_12(F, T, a, ...) \
  F(T, a), CUCO_PARQUET_DETAIL_FE_11(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_13(F, T, a, ...) \
  F(T, a), CUCO_PARQUET_DETAIL_FE_12(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_14(F, T, a, ...) \
  F(T, a), CUCO_PARQUET_DETAIL_FE_13(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_15(F, T, a, ...) \
  F(T, a), CUCO_PARQUET_DETAIL_FE_14(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_FE_16(F, T, a, ...) \
  F(T, a), CUCO_PARQUET_DETAIL_FE_15(F, T, __VA_ARGS__)
#define CUCO_PARQUET_DETAIL_PICK(                                                   \
  _1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, NAME, ...) \
  NAME
#define CUCO_PARQUET_DETAIL_FOR_EACH(F, T, ...)       \
  CUCO_PARQUET_DETAIL_PICK(__VA_ARGS__,               \
                           CUCO_PARQUET_DETAIL_FE_16, \
                           CUCO_PARQUET_DETAIL_FE_15, \
                           CUCO_PARQUET_DETAIL_FE_14, \
                           CUCO_PARQUET_DETAIL_FE_13, \
                           CUCO_PARQUET_DETAIL_FE_12, \
                           CUCO_PARQUET_DETAIL_FE_11, \
                           CUCO_PARQUET_DETAIL_FE_10, \
                           CUCO_PARQUET_DETAIL_FE_9,  \
                           CUCO_PARQUET_DETAIL_FE_8,  \
                           CUCO_PARQUET_DETAIL_FE_7,  \
                           CUCO_PARQUET_DETAIL_FE_6,  \
                           CUCO_PARQUET_DETAIL_FE_5,  \
                           CUCO_PARQUET_DETAIL_FE_4,  \
                           CUCO_PARQUET_DETAIL_FE_3,  \
                           CUCO_PARQUET_DETAIL_FE_2,  \
                           CUCO_PARQUET_DETAIL_FE_1)  \
  (F, T, __VA_ARGS__)
/// @endcond

/**
 * @brief Declares the members of `Type` (1 to 16) so that they are persisted as separate Parquet
 * columns. Must be used at global namespace scope; `Type` must not contain unparenthesized commas
 * (use an alias for template specializations).
 */
#define CUCO_PARQUET_FIELDS(Type, ...)                                                     \
  template <>                                                                              \
  struct cuco::io::parquet_fields<Type> {                                                  \
    using members                      = ::cuco::io::members<CUCO_PARQUET_DETAIL_FOR_EACH( \
      CUCO_PARQUET_DETAIL_MEMBER, Type, __VA_ARGS__)>;                \
    static constexpr char const* names = #__VA_ARGS__;                                     \
  };
