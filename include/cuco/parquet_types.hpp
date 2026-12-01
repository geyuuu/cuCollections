/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * @file parquet_types.hpp
 * @brief Host-only option and metadata types of the cuco Parquet persistence layer.
 *
 * This header deliberately depends on nothing but the C++ standard library so that it can be
 * shared between the header-only cuco front-end (`cuco/parquet.cuh`) and the separately compiled
 * libcudf backend (`cuco::parquet` target).
 */

namespace cuco::io {

/**
 * @brief Compression codec used for the Parquet pages. Forwarded to libcudf.
 */
enum class compression_type : std::int32_t {
  none,    ///< No compression
  snappy,  ///< Snappy
  zstd,    ///< Zstandard
  lz4,     ///< LZ4 (raw)
  gzip,    ///< GZIP
};

/**
 * @brief Parquet encoding requested for a column. Forwarded to libcudf as a hint.
 */
enum class column_encoding : std::int32_t {
  /// `DELTA_LENGTH_BYTE_ARRAY` for BYTE_ARRAY columns, `DELTA_BINARY_PACKED` for 16-bit
  /// integers (physically INT32 in Parquet), libcudf's default otherwise
  automatic,
  plain,                    ///< PLAIN
  dictionary,               ///< RLE_DICTIONARY
  delta_binary_packed,      ///< DELTA_BINARY_PACKED (integer columns only)
  delta_length_byte_array,  ///< DELTA_LENGTH_BYTE_ARRAY (BYTE_ARRAY columns only)
  delta_byte_array,         ///< DELTA_BYTE_ARRAY (BYTE_ARRAY columns only)
  /// BYTE_STREAM_SPLIT (32- and 64-bit columns only: libcudf 26.10 cannot read back 8/16-bit
  /// integer columns written with it)
  byte_stream_split,
};

/**
 * @brief Granularity of the min/max statistics written to the file.
 */
enum class statistics_level : std::int32_t {
  none,      ///< No statistics
  rowgroup,  ///< Per row group statistics
  page,      ///< Per row group and per page statistics
  column,    ///< Per row group, per page and column-index statistics
};

/**
 * @brief How the elements of a Parquet column are stored.
 *
 * Arithmetic types are written with their native Parquet type. Any other 4- or 8-byte type is
 * bit-cast to `uint32`/`uint64`. Every other size (e.g. 3, 6, 12 bytes) is written as a
 * `BYTE_ARRAY` holding exactly `sizeof(T)` bytes, so no padding is ever stored.
 */
enum class value_storage : std::int32_t {
  boolean,  ///< BOOLEAN
  int8,     ///< INT32 annotated INT(8, signed)
  int16,    ///< INT32 annotated INT(16, signed)
  int32,    ///< INT32
  int64,    ///< INT64
  uint8,    ///< INT32 annotated INT(8, unsigned)
  uint16,   ///< INT32 annotated INT(16, unsigned)
  uint32,   ///< INT32 annotated INT(32, unsigned)
  uint64,   ///< INT64 annotated INT(64, unsigned)
  float32,  ///< FLOAT
  float64,  ///< DOUBLE
  binary,   ///< BYTE_ARRAY of exactly `sizeof(T)` bytes per element
  /// STRUCT group with one child column per member (see `cuco/parquet_fields.hpp`)
  structure,
};

/**
 * @brief Selects how `read_parquet_into` restores a container.
 */
enum class restore_mode : std::int32_t {
  automatic,  ///< `exact` when the file layout matches the container, `reinsert` otherwise
  exact,      ///< Copy the slot array as-is, no hashing. Throws if the layout does not match
  reinsert,   ///< Clear the container and bulk-insert every stored element
};

/**
 * @brief Post-restore check performed after an `exact` restore.
 *
 * The hash function's state (e.g. its seed) cannot be inspected generically, so an exact restore
 * can only be trusted after probing for some of the restored keys.
 */
enum class verify_mode : std::int32_t {
  none,    ///< No check
  sample,  ///< Look up the live keys stored in the first slots of the file
  full,    ///< Re-read every stored key and look all of them up
};

/**
 * @brief Options of `cuco::io::write_parquet`.
 */
struct parquet_write_options {
  compression_type compression     = compression_type::zstd;      ///< Page compression codec
  column_encoding key_encoding     = column_encoding::automatic;  ///< Encoding of the key column
  column_encoding value_encoding   = column_encoding::automatic;  ///< Encoding of the value column
  statistics_level statistics      = statistics_level::none;      ///< Statistics granularity
  std::size_t chunk_rows           = std::size_t{1} << 24;  ///< Slots encoded per libcudf write
  std::size_t row_group_size_rows  = 0;      ///< Max rows per row group (0: libcudf default)
  std::size_t row_group_size_bytes = 0;      ///< Max bytes per row group (0: libcudf default)
  bool write_v2_headers            = false;  ///< Write V2 data page headers
  std::map<std::string, std::string> user_metadata;  ///< Extra footer key-value metadata
};

/**
 * @brief Options of `cuco::io::read_parquet_into` and `cuco::io::read_parquet`.
 */
struct parquet_read_options {
  restore_mode mode      = restore_mode::automatic;  ///< Restore strategy
  verify_mode verify     = verify_mode::sample;      ///< Check performed after an exact restore
  std::size_t batch_rows = std::size_t{1} << 24;     ///< Rows (rounded to row groups) read at once
  /// `read_parquet` only: capacity of the new container. 0 keeps the capacity stored in the file
  std::size_t capacity = 0;
  /// `read_parquet` only: if > 0 and `capacity == 0`, sizes the new container as
  /// `size / desired_load_factor`
  double desired_load_factor = 0.0;
};

/// Layout of one member of a struct key or payload stored with `structure` storage
struct field_info {
  std::string name;         ///< Member (child column) name
  value_storage storage{};  ///< Storage of the member column
  std::size_t size{};       ///< `sizeof(member)`
  std::size_t offset{};     ///< Byte offset of the member in the struct

  /// @return Whether two members are stored identically (names are not compared)
  [[nodiscard]] bool same_layout(field_info const& other) const noexcept
  {
    return storage == other.storage and size == other.size and offset == other.offset;
  }
};

/**
 * @brief Description of a container persisted by `cuco::io::write_parquet`, decoded from the
 * Parquet footer key-value metadata.
 */
struct parquet_file_info {
  std::string container;                  ///< Container kind, e.g. "static_map"
  std::int32_t format_version{};          ///< Version of the cuco persistence format
  std::size_t capacity{};                 ///< Number of slots (= number of Parquet rows)
  std::size_t size{};                     ///< Number of live elements
  std::size_t num_erased{};               ///< Number of erased (tombstone) slots
  std::int32_t cg_size{};                 ///< CG size of the probing scheme
  std::int32_t bucket_size{};             ///< Bucket size of the storage
  bool has_payload{};                     ///< Whether a "value" column exists
  std::size_t key_size{};                 ///< `sizeof(key_type)`
  value_storage key_storage{};            ///< Storage of the key column
  std::size_t mapped_size{};              ///< `sizeof(mapped_type)` (0 if no payload)
  value_storage mapped_storage{};         ///< Storage of the value column
  std::vector<field_info> key_fields;     ///< Members of the key (`structure` storage only)
  std::vector<field_info> mapped_fields;  ///< Members of the payload (`structure` storage only)
  std::string key_type;                   ///< Demangled key type name
  std::string mapped_type;                ///< Demangled mapped type name
  std::string key_equal;                  ///< Demangled key equality type name
  std::string probing_scheme;             ///< Demangled probing scheme type name
  std::vector<std::uint8_t> empty_key_sentinel_bytes;    ///< Raw bytes of the empty key
  std::vector<std::uint8_t> erased_key_sentinel_bytes;   ///< Raw bytes of the erased key
  std::vector<std::uint8_t> empty_value_sentinel_bytes;  ///< Raw bytes of the empty payload
  std::int64_t num_rows{};                               ///< Number of Parquet rows
  std::vector<std::int64_t> row_group_num_rows;          ///< Rows of every row group
  std::map<std::string, std::string> metadata;           ///< All footer key-value metadata
  /// Uncompressed on-disk bytes of each leaf column ("key", "value", or "key.x" for struct
  /// members), summed over row groups
  std::map<std::string, std::int64_t> column_uncompressed_bytes;

  /// @return Whether the container was configured with a dedicated erased key sentinel
  [[nodiscard]] bool has_erased_key() const noexcept
  {
    return erased_key_sentinel_bytes != empty_key_sentinel_bytes;
  }

  /**
   * @brief Decodes the stored empty key sentinel.
   * @tparam T Key type, `sizeof(T)` must match the stored key size
   * @return The empty key sentinel
   */
  template <typename T>
  [[nodiscard]] T empty_key_sentinel() const
  {
    return from_bytes<T>(empty_key_sentinel_bytes, "empty key sentinel");
  }

  /**
   * @brief Decodes the stored erased key sentinel (equals the empty key if erase is not enabled).
   * @tparam T Key type, `sizeof(T)` must match the stored key size
   * @return The erased key sentinel
   */
  template <typename T>
  [[nodiscard]] T erased_key_sentinel() const
  {
    return from_bytes<T>(erased_key_sentinel_bytes, "erased key sentinel");
  }

  /**
   * @brief Decodes the stored empty payload sentinel.
   * @tparam T Mapped type, `sizeof(T)` must match the stored payload size
   * @return The empty payload sentinel
   */
  template <typename T>
  [[nodiscard]] T empty_value_sentinel() const
  {
    return from_bytes<T>(empty_value_sentinel_bytes, "empty value sentinel");
  }

 private:
  template <typename T>
  static T from_bytes(std::vector<std::uint8_t> const& bytes, char const* what)
  {
    if (bytes.size() != sizeof(T)) {
      throw std::invalid_argument(
        std::string{"cuco::io: size of the stored "} + what + " (" + std::to_string(bytes.size()) +
        " bytes) does not match sizeof(T) (" + std::to_string(sizeof(T)) + " bytes)");
    }
    T value;
    std::memcpy(static_cast<void*>(&value), bytes.data(), sizeof(T));
    return value;
  }
};

}  // namespace cuco::io
