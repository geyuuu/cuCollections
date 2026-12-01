/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuco/detail/parquet/backend.hpp>
#include <cuco/parquet_types.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

#if __has_include(<cxxabi.h>)
#include <cxxabi.h>
#define CUCO_PARQUET_HAS_CXXABI
#endif

namespace cuco::io::detail {

/// Version of the on-disk layout written by this implementation
inline constexpr std::int32_t format_version = 1;

/// Value of the `cuco.format` footer key
inline constexpr char const* format_name = "cuco.open_addressing.dense_slots";

/// Metadata keys
namespace keys {
inline constexpr char const* format               = "cuco.format";
inline constexpr char const* format_version       = "cuco.format_version";
inline constexpr char const* container            = "cuco.container";
inline constexpr char const* capacity             = "cuco.capacity";
inline constexpr char const* size                 = "cuco.size";
inline constexpr char const* num_erased           = "cuco.num_erased";
inline constexpr char const* cg_size              = "cuco.cg_size";
inline constexpr char const* bucket_size          = "cuco.bucket_size";
inline constexpr char const* key_size             = "cuco.key_size";
inline constexpr char const* key_storage          = "cuco.key_storage";
inline constexpr char const* key_type             = "cuco.key_type";
inline constexpr char const* key_fields           = "cuco.key_fields";
inline constexpr char const* mapped_fields        = "cuco.mapped_fields";
inline constexpr char const* mapped_size          = "cuco.mapped_size";
inline constexpr char const* mapped_storage       = "cuco.mapped_storage";
inline constexpr char const* mapped_type          = "cuco.mapped_type";
inline constexpr char const* key_equal            = "cuco.key_equal";
inline constexpr char const* probing_scheme       = "cuco.probing_scheme";
inline constexpr char const* empty_key_sentinel   = "cuco.empty_key_sentinel";
inline constexpr char const* erased_key_sentinel  = "cuco.erased_key_sentinel";
inline constexpr char const* empty_value_sentinel = "cuco.empty_value_sentinel";
}  // namespace keys

/// Names of the Parquet columns
inline constexpr char const* key_column   = "key";
inline constexpr char const* value_column = "value";

/// @return Lower-case hex string of `size` raw bytes
inline std::string to_hex(void const* data, std::size_t size)
{
  static constexpr char digits[] = "0123456789abcdef";
  auto const* bytes              = static_cast<std::uint8_t const*>(data);
  std::string out(2 * size, '0');
  for (std::size_t i = 0; i < size; ++i) {
    out[2 * i]     = digits[bytes[i] >> 4];
    out[2 * i + 1] = digits[bytes[i] & 0xf];
  }
  return out;
}

/// @return Raw bytes of the object representation of `value`
template <typename T>
std::string to_hex(T const& value)
{
  return to_hex(static_cast<void const*>(&value), sizeof(T));
}

/// @return Bytes encoded by a hex string
inline std::vector<std::uint8_t> from_hex(std::string const& hex)
{
  auto const nibble = [&](char c) -> std::uint8_t {
    if (c >= '0' and c <= '9') { return static_cast<std::uint8_t>(c - '0'); }
    if (c >= 'a' and c <= 'f') { return static_cast<std::uint8_t>(c - 'a' + 10); }
    if (c >= 'A' and c <= 'F') { return static_cast<std::uint8_t>(c - 'A' + 10); }
    throw std::invalid_argument("cuco::io: invalid hex string '" + hex + "'");
  };
  if (hex.size() % 2 != 0) {
    throw std::invalid_argument("cuco::io: invalid hex string '" + hex + "'");
  }
  std::vector<std::uint8_t> out(hex.size() / 2);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<std::uint8_t>((nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]));
  }
  return out;
}

/// @return Demangled name of `T`
template <typename T>
std::string type_name()
{
  char const* mangled = typeid(T).name();
#if defined(CUCO_PARQUET_HAS_CXXABI)
  int status = 0;
  std::unique_ptr<char, void (*)(void*)> demangled{
    abi::__cxa_demangle(mangled, nullptr, nullptr, &status), std::free};
  if (status == 0 and demangled) { return demangled.get(); }
#endif
  return mangled;
}

/// @return Value of a required key
inline std::string const& require(std::map<std::string, std::string> const& kv,
                                  char const* key,
                                  std::string const& path)
{
  auto const it = kv.find(key);
  if (it == kv.end()) {
    throw std::runtime_error("cuco::io: '" + path + "' lacks the footer key '" + key +
                             "', it was not written by cuco::io::write_parquet");
  }
  return it->second;
}

}  // namespace cuco::io::detail
