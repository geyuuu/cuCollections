/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuco/parquet_types.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

/**
 * @file backend.hpp
 * @brief Type-erased interface of the libcudf Parquet backend (`cuco::parquet` library).
 *
 * The backend is compiled separately against libcudf. Only raw device pointers and standard
 * library types cross this boundary, so translation units including cuco never include libcudf
 * (and its bundled CCCL) and vice versa.
 */

#if defined(_WIN32)
#define CUCO_PARQUET_EXPORT
#else
#define CUCO_PARQUET_EXPORT __attribute__((visibility("default")))
#endif

namespace cuco::io::detail {

/// Description of one output column
struct column_spec {
  std::string name;                                       ///< Column name
  value_storage storage{};                                ///< Parquet storage of the column
  std::int32_t width{};                                   ///< Bytes per element
  column_encoding encoding = column_encoding::automatic;  ///< Requested encoding
  /// `structure` only: one leaf per member. The struct is REQUIRED, its members carry the
  /// validity of the row
  std::vector<column_spec> children;
};

/// Writer configuration
struct writer_config {
  std::vector<column_spec> columns;                           ///< Output columns
  compression_type compression     = compression_type::zstd;  ///< Compression codec
  statistics_level statistics      = statistics_level::none;  ///< Statistics granularity
  std::size_t row_group_size_rows  = 0;                       ///< 0: libcudf default
  std::size_t row_group_size_bytes = 0;                       ///< 0: libcudf default
  bool write_v2_headers            = false;                   ///< V2 page headers
  std::map<std::string, std::string> key_value_metadata;      ///< Footer key-value metadata
};

/// Non-owning device buffers of one column of a chunk
struct device_column {
  /// Fixed width: `num_rows * width` bytes, row aligned. Binary: densely packed bytes of the
  /// non-null rows. Unused for `structure`
  void const* data{};
  std::int32_t const* offsets{};        ///< Binary only: `num_rows + 1` byte offsets into `data`
  std::uint32_t const* null_mask{};     ///< LSB-first validity bitmask, `nullptr` if no nulls
  std::int64_t null_count{};            ///< Number of null rows
  std::vector<device_column> children;  ///< `structure` only, in `column_spec::children` order
};

/**
 * @brief Streaming Parquet writer backed by `cudf::io::chunked_parquet_writer`.
 */
class CUCO_PARQUET_EXPORT parquet_writer {
 public:
  /**
   * @brief Opens `path` for writing.
   *
   * @param path Output file path
   * @param config Column layout and writer settings
   * @param stream CUDA stream used for encoding
   */
  parquet_writer(std::string const& path, writer_config config, cudaStream_t stream);
  ~parquet_writer();

  parquet_writer(parquet_writer const&)            = delete;
  parquet_writer& operator=(parquet_writer const&) = delete;

  /**
   * @brief Appends `num_rows` rows. All columns of `config.columns` must be provided.
   *
   * @note Synchronous: the device buffers can be reused as soon as this returns.
   *
   * @param num_rows Number of rows of this chunk (<= `INT32_MAX`)
   * @param columns Device buffers of every column, in `config.columns` order
   */
  void write(std::int64_t num_rows, std::vector<device_column> const& columns);

  /// @brief Writes the footer and closes the file
  void close();

 private:
  struct impl;
  std::unique_ptr<impl> impl_;
};

/// Footer information of a Parquet file
struct raw_file_info {
  std::int64_t num_rows{};                                ///< Total number of rows
  std::vector<std::int64_t> row_group_num_rows;           ///< Rows of each row group
  std::map<std::string, std::string> key_value_metadata;  ///< Footer key-value metadata
  /// Uncompressed bytes (data pages, levels and headers) of each column, summed over row groups
  std::map<std::string, std::int64_t> column_uncompressed_bytes;
};

/**
 * @brief Reads the footer of a Parquet file without touching its data pages.
 *
 * @param path Input file path
 * @return Footer information
 */
CUCO_PARQUET_EXPORT raw_file_info read_raw_file_info(std::string const& path);

/// Non-owning view of one decoded column of a batch
struct read_column {
  value_storage storage{};  ///< Decoded storage (binary columns are decoded as strings)
  /// Fixed width: row aligned data. Binary: densely packed bytes
  void const* data{};
  void const* offsets{};              ///< Binary only: `num_rows + 1` offsets
  std::int32_t offset_width{};        ///< Binary only: 4 or 8 bytes per offset
  std::uint32_t const* null_mask{};   ///< LSB-first validity bitmask, `nullptr` if no nulls
  std::int64_t null_count{};          ///< Number of null rows
  std::vector<read_column> children;  ///< `structure` only: the member columns
};

/**
 * @brief Decoded rows of a contiguous range of row groups. Owns the device memory.
 */
class CUCO_PARQUET_EXPORT parquet_batch {
 public:
  struct impl;
  explicit parquet_batch(std::unique_ptr<impl> impl);
  ~parquet_batch();

  parquet_batch(parquet_batch const&)            = delete;
  parquet_batch& operator=(parquet_batch const&) = delete;

  /// @return Number of decoded rows
  [[nodiscard]] std::int64_t num_rows() const;

  /// @return Number of decoded columns
  [[nodiscard]] std::size_t num_columns() const;

  /**
   * @param i Column index, in the order requested from `read_row_groups`
   * @return View of the decoded column
   */
  [[nodiscard]] read_column column(std::size_t i) const;

 private:
  std::unique_ptr<impl> impl_;
};

/**
 * @brief Decodes the given row groups of the given columns into device memory.
 *
 * @param path Input file path
 * @param columns Names of the columns to decode
 * @param row_groups Indices of the row groups to decode (contiguous and ascending)
 * @param stream CUDA stream used for decoding
 * @return The decoded batch
 */
CUCO_PARQUET_EXPORT std::unique_ptr<parquet_batch> read_row_groups(
  std::string const& path,
  std::vector<std::string> const& columns,
  std::vector<std::int32_t> const& row_groups,
  cudaStream_t stream);

/**
 * @brief Makes libcudf allocate device memory from `pool` (stream ordered), or restores
 * libcudf's default device resource if `pool` is `nullptr`. Process wide, current device only.
 *
 * @param pool CUDA memory pool, e.g. the device's default pool
 */
CUCO_PARQUET_EXPORT void set_libcudf_memory_pool(cudaMemPool_t pool);

}  // namespace cuco::io::detail
