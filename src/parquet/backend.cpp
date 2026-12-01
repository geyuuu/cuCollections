/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// libcudf implementation of the type-erased Parquet backend declared in
// <cuco/detail/parquet/backend.hpp>. This is the only translation unit that includes libcudf.

#include <cuco/detail/parquet/backend.hpp>

#include <cuda/stream>

#include <cudf/column/column_view.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <rmm/mr/cuda_async_view_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cuco::io::detail {
namespace {

[[noreturn]] void rethrow_with_context(char const* what)
{
  try {
    throw;
  } catch (std::exception const& e) {
    throw std::runtime_error(std::string{"cuco::io: "} + what + ": " + e.what());
  }
}

cudf::type_id to_cudf_type(value_storage storage)
{
  switch (storage) {
    case value_storage::boolean: return cudf::type_id::BOOL8;
    case value_storage::int8: return cudf::type_id::INT8;
    case value_storage::int16: return cudf::type_id::INT16;
    case value_storage::int32: return cudf::type_id::INT32;
    case value_storage::int64: return cudf::type_id::INT64;
    case value_storage::uint8: return cudf::type_id::UINT8;
    case value_storage::uint16: return cudf::type_id::UINT16;
    case value_storage::uint32: return cudf::type_id::UINT32;
    case value_storage::uint64: return cudf::type_id::UINT64;
    case value_storage::float32: return cudf::type_id::FLOAT32;
    case value_storage::float64: return cudf::type_id::FLOAT64;
    case value_storage::binary: return cudf::type_id::STRING;
    case value_storage::structure: return cudf::type_id::STRUCT;
  }
  throw std::invalid_argument("cuco::io: unknown value_storage");
}

std::optional<value_storage> from_cudf_type(cudf::type_id id)
{
  switch (id) {
    case cudf::type_id::BOOL8: return value_storage::boolean;
    case cudf::type_id::INT8: return value_storage::int8;
    case cudf::type_id::INT16: return value_storage::int16;
    case cudf::type_id::INT32: return value_storage::int32;
    case cudf::type_id::INT64: return value_storage::int64;
    case cudf::type_id::UINT8: return value_storage::uint8;
    case cudf::type_id::UINT16: return value_storage::uint16;
    case cudf::type_id::UINT32: return value_storage::uint32;
    case cudf::type_id::UINT64: return value_storage::uint64;
    case cudf::type_id::FLOAT32: return value_storage::float32;
    case cudf::type_id::FLOAT64: return value_storage::float64;
    case cudf::type_id::STRING: return value_storage::binary;
    case cudf::type_id::STRUCT: return value_storage::structure;
    default: return std::nullopt;
  }
}

cudf::io::compression_type to_cudf(compression_type c)
{
  switch (c) {
    case compression_type::none: return cudf::io::compression_type::NONE;
    case compression_type::snappy: return cudf::io::compression_type::SNAPPY;
    case compression_type::zstd: return cudf::io::compression_type::ZSTD;
    case compression_type::lz4: return cudf::io::compression_type::LZ4;
    case compression_type::gzip: return cudf::io::compression_type::GZIP;
  }
  throw std::invalid_argument("cuco::io: unknown compression_type");
}

cudf::io::statistics_freq to_cudf(statistics_level s)
{
  switch (s) {
    case statistics_level::none: return cudf::io::statistics_freq::STATISTICS_NONE;
    case statistics_level::rowgroup: return cudf::io::statistics_freq::STATISTICS_ROWGROUP;
    case statistics_level::page: return cudf::io::statistics_freq::STATISTICS_PAGE;
    case statistics_level::column: return cudf::io::statistics_freq::STATISTICS_COLUMN;
  }
  throw std::invalid_argument("cuco::io: unknown statistics_level");
}

cudf::io::column_encoding to_cudf(column_encoding e, value_storage storage)
{
  switch (e) {
    case column_encoding::automatic:
      switch (storage) {
        // BYTE_ARRAY values all have the same length: DELTA_LENGTH_BYTE_ARRAY stores those
        // lengths in a few bits per block instead of the 4-byte length prefix PLAIN would add to
        // each value
        case value_storage::binary: return cudf::io::column_encoding::DELTA_LENGTH_BYTE_ARRAY;
        // 16-bit integers are physically INT32 in Parquet. libcudf rejects dictionaries of more
        // than 64Ki entries and would fall back to PLAIN, i.e. 4 bytes per value
        case value_storage::int16:
        case value_storage::uint16: return cudf::io::column_encoding::DELTA_BINARY_PACKED;
        default: return cudf::io::column_encoding::USE_DEFAULT;
      }
    case column_encoding::plain: return cudf::io::column_encoding::PLAIN;
    case column_encoding::dictionary: return cudf::io::column_encoding::DICTIONARY;
    case column_encoding::delta_binary_packed:
      return cudf::io::column_encoding::DELTA_BINARY_PACKED;
    case column_encoding::delta_length_byte_array:
      return cudf::io::column_encoding::DELTA_LENGTH_BYTE_ARRAY;
    case column_encoding::delta_byte_array: return cudf::io::column_encoding::DELTA_BYTE_ARRAY;
    case column_encoding::byte_stream_split: return cudf::io::column_encoding::BYTE_STREAM_SPLIT;
  }
  throw std::invalid_argument("cuco::io: unknown column_encoding");
}

cudf::size_type checked_size(std::int64_t n, char const* what)
{
  if (n < 0 || n > std::numeric_limits<cudf::size_type>::max()) {
    throw std::invalid_argument(std::string{"cuco::io: "} + what +
                                " exceeds the libcudf row limit");
  }
  return static_cast<cudf::size_type>(n);
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// Writer
// ------------------------------------------------------------------------------------------------

struct parquet_writer::impl {
  std::string path;
  writer_config config;
  cuda::stream_ref stream;
  std::unique_ptr<cudf::io::chunked_parquet_writer> writer;
  bool closed = false;

  impl(std::string p, writer_config c, cudaStream_t s)
    : path{std::move(p)}, config{std::move(c)}, stream{s}
  {
  }

  static cudf::column_view make_view(column_spec const& spec,
                                     device_column const& col,
                                     cudf::size_type n)
  {
    auto const nulls = checked_size(col.null_count, "null count");
    auto const* mask = reinterpret_cast<cudf::bitmask_type const*>(col.null_mask);
    switch (spec.storage) {
      case value_storage::binary: {
        auto const offsets =
          cudf::column_view{cudf::data_type{cudf::type_id::INT32}, n + 1, col.offsets, nullptr, 0};
        return cudf::column_view{cudf::data_type{cudf::type_id::STRING},
                                 n,
                                 col.data,
                                 mask,
                                 nulls,
                                 0,
                                 std::vector<cudf::column_view>{offsets}};
      }
      case value_storage::structure: {
        if (col.children.size() != spec.children.size()) {
          throw std::invalid_argument("cuco::io: struct member count does not match the layout");
        }
        std::vector<cudf::column_view> children;
        for (std::size_t i = 0; i < spec.children.size(); ++i) {
          children.push_back(make_view(spec.children[i], col.children[i], n));
        }
        return cudf::column_view{
          cudf::data_type{cudf::type_id::STRUCT}, n, nullptr, mask, nulls, 0, children};
      }
      default:
        return cudf::column_view{
          cudf::data_type{to_cudf_type(spec.storage)}, n, col.data, mask, nulls};
    }
  }

  cudf::table_view make_table(std::int64_t num_rows, std::vector<device_column> const& columns)
  {
    if (columns.size() != config.columns.size()) {
      throw std::invalid_argument("cuco::io: column count does not match the writer layout");
    }
    auto const n = checked_size(num_rows, "chunk size");

    std::vector<cudf::column_view> views;
    views.reserve(columns.size());
    for (std::size_t i = 0; i < columns.size(); ++i) {
      views.push_back(make_view(config.columns[i], columns[i], n));
    }
    return cudf::table_view{views};
  }

  static void configure(column_spec const& spec, cudf::io::column_in_metadata& meta)
  {
    meta.set_name(spec.name);
    if (spec.storage == value_storage::binary) { meta.set_output_as_binary(true); }
    if (spec.storage == value_storage::structure) {
      // REQUIRED group of OPTIONAL members: every member holds the validity of the slot, so each
      // member leaf has a maximum definition level of 1 (one bit per slot) instead of 2
      meta.set_nullability(false);
      for (std::size_t i = 0; i < spec.children.size(); ++i) {
        configure(spec.children[i], meta.child(static_cast<cudf::size_type>(i)));
      }
    } else {
      // Every chunk must agree on the schema: empty slots are nulls, so always declare OPTIONAL
      meta.set_nullability(true);
      meta.set_encoding(to_cudf(spec.encoding, spec.storage));
    }
  }

  void open(cudf::table_view const& first_chunk)
  {
    auto metadata = cudf::io::table_input_metadata{first_chunk};
    for (std::size_t i = 0; i < config.columns.size(); ++i) {
      configure(config.columns[i], metadata.column_metadata[i]);
    }

    auto builder = cudf::io::chunked_parquet_writer_options::builder(cudf::io::sink_info{path});
    builder.metadata(std::move(metadata))
      .key_value_metadata({config.key_value_metadata})
      .compression(to_cudf(config.compression))
      .stats_level(to_cudf(config.statistics))
      .write_v2_headers(config.write_v2_headers);
    if (config.row_group_size_rows > 0) {
      builder.row_group_size_rows(
        checked_size(static_cast<std::int64_t>(config.row_group_size_rows), "row group size"));
    }
    if (config.row_group_size_bytes > 0) {
      builder.row_group_size_bytes(config.row_group_size_bytes);
    }
    writer = std::make_unique<cudf::io::chunked_parquet_writer>(builder.build(), stream);
  }
};

parquet_writer::parquet_writer(std::string const& path, writer_config config, cudaStream_t stream)
  : impl_{std::make_unique<impl>(path, std::move(config), stream)}
{
}

parquet_writer::~parquet_writer()
{
  if (impl_ && !impl_->closed && impl_->writer) {
    try {
      impl_->writer->close();
    } catch (...) {
    }
  }
}

void parquet_writer::write(std::int64_t num_rows, std::vector<device_column> const& columns)
{
  if (impl_->closed) { throw std::logic_error("cuco::io: write to a closed parquet writer"); }
  try {
    auto const table = impl_->make_table(num_rows, columns);
    if (!impl_->writer) { impl_->open(table); }
    impl_->writer->write(table);
    impl_->stream.sync();
  } catch (...) {
    rethrow_with_context("failed to write parquet file");
  }
}

void parquet_writer::close()
{
  if (impl_->closed) { return; }
  try {
    if (!impl_->writer) {
      throw std::logic_error("cannot close a parquet writer before the first write");
    }
    impl_->writer->close();
    impl_->closed = true;
  } catch (...) {
    rethrow_with_context("failed to finalize parquet file");
  }
}

// ------------------------------------------------------------------------------------------------
// Reader
// ------------------------------------------------------------------------------------------------

raw_file_info read_raw_file_info(std::string const& path)
{
  try {
    auto const meta = cudf::io::read_parquet_metadata(cudf::io::source_info{path});
    raw_file_info info;
    info.num_rows = meta.num_rows();
    info.row_group_num_rows.reserve(meta.rowgroup_metadata().size());
    for (auto const& rg : meta.rowgroup_metadata()) {
      auto const it = rg.find("num_rows");
      if (it == rg.end()) { throw std::runtime_error("row group without num_rows"); }
      info.row_group_num_rows.push_back(it->second);
    }
    info.key_value_metadata.insert(meta.metadata().begin(), meta.metadata().end());
    for (auto const& [name, sizes] : meta.columnchunk_metadata()) {
      std::int64_t total = 0;
      for (auto const size : sizes) {
        total += size;
      }
      info.column_uncompressed_bytes[name] = total;
    }
    return info;
  } catch (...) {
    rethrow_with_context(("failed to read parquet metadata of '" + path + "'").c_str());
  }
}

struct parquet_batch::impl {
  std::unique_ptr<cudf::table> table;
};

parquet_batch::parquet_batch(std::unique_ptr<impl> impl) : impl_{std::move(impl)} {}

parquet_batch::~parquet_batch() = default;

std::int64_t parquet_batch::num_rows() const { return impl_->table->num_rows(); }

std::size_t parquet_batch::num_columns() const
{
  return static_cast<std::size_t>(impl_->table->num_columns());
}

namespace {
read_column to_read_column(cudf::column_view const& view)
{
  auto const storage = from_cudf_type(view.type().id());
  if (!storage) { throw std::runtime_error("cuco::io: unsupported parquet column type"); }
  if (view.offset() != 0) { throw std::runtime_error("cuco::io: unexpected column offset"); }

  read_column col;
  col.storage = *storage;
  col.null_mask =
    view.nullable() ? reinterpret_cast<std::uint32_t const*>(view.null_mask()) : nullptr;
  col.null_count = view.null_count();
  col.data       = view.head();
  if (*storage == value_storage::binary and view.size() > 0) {
    auto const offsets = view.child(0);
    col.offsets        = offsets.head();
    col.offset_width   = static_cast<std::int32_t>(cudf::size_of(offsets.type()));
  }
  if (*storage == value_storage::structure) {
    for (auto c = 0; c < view.num_children(); ++c) {
      col.children.push_back(to_read_column(view.child(c)));
    }
  }
  return col;
}
}  // namespace

read_column parquet_batch::column(std::size_t i) const
{
  return to_read_column(impl_->table->get_column(static_cast<cudf::size_type>(i)).view());
}

std::unique_ptr<parquet_batch> read_row_groups(std::string const& path,
                                               std::vector<std::string> const& columns,
                                               std::vector<std::int32_t> const& row_groups,
                                               cudaStream_t stream)
{
  try {
    auto options =
      cudf::io::parquet_reader_options::builder(cudf::io::source_info{path})
        .column_names(columns)
        .row_groups({std::vector<cudf::size_type>(row_groups.begin(), row_groups.end())})
        .build();
    auto result = cudf::io::read_parquet(options, cuda::stream_ref{stream});
    if (static_cast<std::size_t>(result.tbl->num_columns()) != columns.size()) {
      throw std::runtime_error("missing columns");
    }
    // The reader returns columns in the requested order; double check against the names
    for (std::size_t i = 0; i < columns.size(); ++i) {
      if (result.metadata.schema_info[i].name != columns[i]) {
        throw std::runtime_error("unexpected column '" + result.metadata.schema_info[i].name +
                                 "', expected '" + columns[i] + "'");
      }
    }
    auto impl   = std::make_unique<parquet_batch::impl>();
    impl->table = std::move(result.tbl);
    return std::make_unique<parquet_batch>(std::move(impl));
  } catch (...) {
    rethrow_with_context(("failed to read parquet file '" + path + "'").c_str());
  }
}

void set_libcudf_memory_pool(cudaMemPool_t pool)
{
  try {
    if (pool == nullptr) {
      rmm::mr::reset_current_device_resource();
    } else {
      rmm::mr::set_current_device_resource(rmm::mr::cuda_async_view_memory_resource{pool});
    }
  } catch (...) {
    rethrow_with_context("failed to set the libcudf memory pool");
  }
}

}  // namespace cuco::io::detail
