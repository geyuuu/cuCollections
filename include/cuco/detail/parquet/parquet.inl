/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuco/detail/error.hpp>
#include <cuco/detail/parquet/backend.hpp>
#include <cuco/detail/parquet/codec.cuh>
#include <cuco/detail/parquet/container_traits.cuh>
#include <cuco/detail/parquet/kernels.cuh>
#include <cuco/detail/parquet/metadata.hpp>
#include <cuco/parquet_types.hpp>

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cuco::io {
namespace detail {

/// Move-only, stream-ordered device allocation
class device_buffer {
 public:
  device_buffer() = default;
  device_buffer(std::size_t bytes, cuda::stream_ref stream) : size_{bytes}, stream_{stream}
  {
    if (bytes > 0) { CUCO_CUDA_TRY(cudaMallocAsync(&ptr_, bytes, stream.get())); }
  }
  device_buffer(device_buffer&& other) noexcept
    : ptr_{std::exchange(other.ptr_, nullptr)},
      size_{std::exchange(other.size_, 0)},
      stream_{other.stream_}
  {
  }
  device_buffer& operator=(device_buffer&& other) noexcept
  {
    if (this != &other) {
      release();
      ptr_    = std::exchange(other.ptr_, nullptr);
      size_   = std::exchange(other.size_, 0);
      stream_ = other.stream_;
    }
    return *this;
  }
  device_buffer(device_buffer const&)            = delete;
  device_buffer& operator=(device_buffer const&) = delete;
  ~device_buffer() { release(); }

  template <typename T = void>
  [[nodiscard]] T* data() const noexcept
  {
    return static_cast<T*>(ptr_);
  }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  void release() noexcept
  {
    if (ptr_ != nullptr) { cudaFreeAsync(ptr_, stream_.get()); }
    ptr_ = nullptr;
  }

  void* ptr_        = nullptr;
  std::size_t size_ = 0;
  cuda::stream_ref stream_{cudaStream_t{nullptr}};
};

inline void sync(cuda::stream_ref stream) { CUCO_CUDA_TRY(cudaStreamSynchronize(stream.get())); }

/// Grid size of the grid-stride persistence kernels
inline int grid_size(std::int64_t n) noexcept
{
  constexpr std::int64_t max_grid = std::int64_t{1} << 16;
  auto const blocks               = (n + encode_block_size - 1) / encode_block_size;
  return static_cast<int>(std::clamp<std::int64_t>(blocks, 1, max_grid));
}

/// Copies one device value to the host (synchronizes `stream`)
template <typename T>
T load_to_host(T const* d_value, cuda::stream_ref stream)
{
  T h_value{};
  CUCO_CUDA_TRY(
    cudaMemcpyAsync(&h_value, d_value, sizeof(T), cudaMemcpyDeviceToHost, stream.get()));
  sync(stream);
  return h_value;
}

/// Key, payload and slot types of a container (`mapped_type` is a placeholder for sets)
template <typename Container>
struct element_types {
  using traits                      = container_traits<Container>;
  static constexpr bool has_payload = traits::has_payload;
  using key_type                    = typename Container::key_type;
  using value_type                  = typename Container::value_type;
  using mapped_type =
    typename cuda::std::conditional_t<has_payload, typename traits::mapped_type, key_type>;
};

/// @return Human readable layout of a column holding elements of `T`, e.g. "6 bytes stored as
/// struct{a:uint16@0, b:uint16@2, c:uint16@4}"
inline std::string describe(std::size_t size,
                            value_storage storage,
                            std::vector<field_info> const& fields)
{
  auto out = std::to_string(size) + " bytes stored as " + to_string(storage);
  if (storage == value_storage::structure) {
    out += "{";
    for (std::size_t i = 0; i < fields.size(); ++i) {
      out += (i ? ", " : "") + fields[i].name + ":" + to_string(fields[i].storage) + "@" +
             std::to_string(fields[i].offset);
    }
    out += "}";
  }
  return out;
}

/// @return Whether elements of `T` can be decoded from a column of the given layout
template <typename T>
bool same_element_layout(std::size_t size,
                         value_storage storage,
                         std::vector<field_info> const& fields)
{
  if (size != sizeof(T) or storage != column_storage_of<T>()) { return false; }
  if constexpr (layout<T>::is_struct) {
    auto const expected = fields_of<T>();
    if (fields.size() != expected.size()) { return false; }
    for (std::size_t i = 0; i < fields.size(); ++i) {
      if (not fields[i].same_layout(expected[i])) { return false; }
    }
  }
  return true;
}

/// Throws unless the element types of `Container` can decode the file
template <typename Container>
void check_element_compatibility(parquet_file_info const& info, std::string const& path)
{
  using types    = element_types<Container>;
  using key_type = typename types::key_type;

  auto const fail = [&](std::string const& what) {
    throw std::invalid_argument("cuco::io: cannot load '" + path + "' into a " +
                                container_traits<Container>::name + ": " + what);
  };
  if (info.has_payload != types::has_payload) {
    fail(info.has_payload ? "the file stores key/value pairs (" + info.container + ")"
                          : "the file stores keys only (" + info.container + ")");
  }
  if (not same_element_layout<key_type>(info.key_size, info.key_storage, info.key_fields)) {
    fail("key type mismatch (file: " + describe(info.key_size, info.key_storage, info.key_fields) +
         ", container: " +
         describe(sizeof(key_type), column_storage_of<key_type>(), fields_of<key_type>()) + ")");
  }
  if constexpr (types::has_payload) {
    using mapped_type = typename types::mapped_type;
    if (not same_element_layout<mapped_type>(
          info.mapped_size, info.mapped_storage, info.mapped_fields)) {
      fail(
        "mapped type mismatch (file: " +
        describe(info.mapped_size, info.mapped_storage, info.mapped_fields) + ", container: " +
        describe(sizeof(mapped_type), column_storage_of<mapped_type>(), fields_of<mapped_type>()) +
        ")");
    }
  }
}

/// @return Why the slot array of the file cannot be copied into `container` (empty if it can)
template <typename Container>
std::string exact_incompatibility(parquet_file_info const& info, Container const& container)
{
  using types = element_types<Container>;
  if (info.container != container_traits<Container>::name) {
    return "container kind differs (file: " + info.container + ")";
  }
  if (info.capacity != static_cast<std::size_t>(container.capacity()) or
      static_cast<std::size_t>(info.num_rows) != info.capacity) {
    return "capacity differs (file: " + std::to_string(info.capacity) +
           ", container: " + std::to_string(static_cast<std::size_t>(container.capacity())) + ")";
  }
  if (info.cg_size != Container::cg_size or info.bucket_size != Container::bucket_size) {
    return "cg size or bucket size differs";
  }
  if (info.probing_scheme != type_name<typename Container::probing_scheme_type>()) {
    return "probing scheme type differs (file: " + info.probing_scheme + ")";
  }
  if (info.key_equal != type_name<typename Container::key_equal>()) {
    return "key equality type differs (file: " + info.key_equal + ")";
  }
  if (info.empty_key_sentinel_bytes != from_hex(to_hex(container.empty_key_sentinel())) or
      info.erased_key_sentinel_bytes != from_hex(to_hex(container.erased_key_sentinel()))) {
    return "key sentinels differ";
  }
  if constexpr (types::has_payload) {
    if (info.empty_value_sentinel_bytes != from_hex(to_hex(container.empty_value_sentinel()))) {
      return "empty value sentinel differs";
    }
  }
  return {};
}

/// Number of slots whose key is not the empty key (live and erased slots)
template <bool HasPayload, typename Slot, typename Key>
std::int64_t count_non_empty(Slot const* slots,
                             std::int64_t n,
                             Key empty_key,
                             cuda::stream_ref stream)
{
  device_buffer d_count{sizeof(std::int64_t), stream};
  auto const op          = slot_is_non_empty<HasPayload, Key>{empty_key};
  std::size_t temp_bytes = 0;
  CUCO_CUDA_TRY(cub::DeviceReduce::TransformReduce(nullptr,
                                                   temp_bytes,
                                                   slots,
                                                   d_count.data<std::int64_t>(),
                                                   n,
                                                   cuda::std::plus<std::int64_t>{},
                                                   op,
                                                   std::int64_t{0},
                                                   stream.get()));
  device_buffer temp{temp_bytes, stream};
  CUCO_CUDA_TRY(cub::DeviceReduce::TransformReduce(temp.data(),
                                                   temp_bytes,
                                                   slots,
                                                   d_count.data<std::int64_t>(),
                                                   n,
                                                   cuda::std::plus<std::int64_t>{},
                                                   op,
                                                   std::int64_t{0},
                                                   stream.get()));
  return load_to_host(d_count.data<std::int64_t>(), stream);
}

/// Builds the device decoder of the elements of type `T` held by a decoded column
template <typename T>
column_decoder<T> make_decoder(read_column const& col, int* d_error, char const* column_name)
{
  using layout_type = layout<T>;
  auto const fail   = [&](std::string const& what) {
    throw std::runtime_error(std::string{"cuco::io: column '"} + column_name + "' " + what);
  };
  auto const leaf = [](read_column const& c) { return leaf_in{c.data, c.offsets, c.offset_width}; };

  column_decoder<T> decoder{};
  decoder.error = d_error;
  if constexpr (layout_type::is_struct) {
    auto const storages = layout_type::storages();
    if (col.storage != value_storage::structure or col.children.size() != layout_type::num_leaves) {
      fail("decoded as " + std::string{to_string(col.storage)} + " with " +
           std::to_string(col.children.size()) + " children, expected a struct of " +
           std::to_string(layout_type::num_leaves) + " members");
    }
    for (std::size_t i = 0; i < layout_type::num_leaves; ++i) {
      if (col.children[i].storage != storages[i]) {
        fail("member " + std::to_string(i) + " decoded as " + to_string(col.children[i].storage) +
             ", expected " + to_string(storages[i]));
      }
      decoder.leaves[i] = leaf(col.children[i]);
    }
  } else {
    if (col.storage != storage_of<T>()) {
      fail("decoded as " + std::string{to_string(col.storage)} + ", expected " +
           to_string(storage_of<T>()));
    }
    decoder.leaves[0] = leaf(col);
  }
  return decoder;
}

/**
 * @brief Calls `f(key_decoder, value_decoder, key_mask)` for a decoded batch.
 *
 * `value_decoder` is `nullptr` for key-only containers or if `KeysOnly`.
 */
template <typename Container, bool KeysOnly = false, typename F>
void with_batch_decoders(parquet_batch const& batch, int* d_error, F&& f)
{
  using types            = element_types<Container>;
  auto const key_col     = batch.column(0);
  auto const key_decoder = make_decoder<typename types::key_type>(key_col, d_error, key_column);
  // Struct columns are REQUIRED: their members hold the validity of the row
  auto const* const valid = key_col.storage == value_storage::structure and
                                key_col.null_mask == nullptr and not key_col.children.empty()
                              ? key_col.children.front().null_mask
                              : key_col.null_mask;
  if constexpr (types::has_payload and not KeysOnly) {
    if (batch.num_columns() < 2) { throw std::runtime_error("cuco::io: missing value column"); }
    auto const value_decoder =
      make_decoder<typename types::mapped_type>(batch.column(1), d_error, value_column);
    f(key_decoder, value_decoder, valid);
  } else {
    f(key_decoder, cuda::std::nullptr_t{}, valid);
  }
}

/// A contiguous range of row groups read at once
struct batch_plan {
  std::vector<std::int32_t> row_groups;  ///< Row group indices
  std::int64_t first_row;                ///< Index of the first row (= slot) of the batch
  std::int64_t num_rows;                 ///< Number of rows of the batch
};

/// Splits the row groups into batches of about `batch_rows` rows (at most `INT32_MAX`)
inline std::vector<batch_plan> plan_batches(parquet_file_info const& info, std::size_t batch_rows)
{
  constexpr std::int64_t max_rows = std::numeric_limits<std::int32_t>::max();
  auto const target = std::clamp<std::int64_t>(static_cast<std::int64_t>(batch_rows), 1, max_rows);

  std::vector<batch_plan> plans;
  batch_plan current{{}, 0, 0};
  std::int64_t row = 0;
  for (std::size_t rg = 0; rg < info.row_group_num_rows.size(); ++rg) {
    auto const rows = info.row_group_num_rows[rg];
    if (not current.row_groups.empty() and current.num_rows + rows > max_rows) {
      plans.push_back(std::move(current));
      current = batch_plan{{}, row, 0};
    }
    current.row_groups.push_back(static_cast<std::int32_t>(rg));
    current.num_rows += rows;
    row += rows;
    if (current.num_rows >= target) {
      plans.push_back(std::move(current));
      current = batch_plan{{}, row, 0};
    }
  }
  if (not current.row_groups.empty()) { plans.push_back(std::move(current)); }
  return plans;
}

/// Reads one planned batch and checks its row count
inline std::unique_ptr<parquet_batch> read_batch(std::string const& path,
                                                 std::vector<std::string> const& columns,
                                                 batch_plan const& plan,
                                                 cuda::stream_ref stream)
{
  auto batch = read_row_groups(path, columns, plan.row_groups, stream.get());
  if (batch->num_rows() != plan.num_rows) {
    throw std::runtime_error("cuco::io: '" + path + "': unexpected number of decoded rows");
  }
  return batch;
}

/// Column names a container needs
template <typename Container>
std::vector<std::string> columns_of(bool keys_only = false)
{
  if (element_types<Container>::has_payload and not keys_only) {
    return {key_column, value_column};
  }
  return {key_column};
}

/// Exact restore: rebuilds the slot array from the decoded rows
template <typename Container>
void restore_exact(parquet_file_info const& info,
                   std::string const& path,
                   Container& container,
                   parquet_read_options const& options,
                   cuda::stream_ref stream)
{
  using types       = element_types<Container>;
  auto* const slots = container.data();

  // Empty slots are not written by `decode_slots`: start from cuco's own empty slots
  container.clear_async(stream);

  device_buffer d_error{sizeof(int), stream};
  CUCO_CUDA_TRY(cudaMemsetAsync(d_error.data(), 0, sizeof(int), stream.get()));

  auto const columns = columns_of<Container>();
  for (auto const& plan : plan_batches(info, options.batch_rows)) {
    auto const batch = read_batch(path, columns, plan, stream);
    with_batch_decoders<Container>(
      *batch, d_error.data<int>(), [&](auto key_decoder, auto value_decoder, auto const* mask) {
        decode_slots<types::has_payload>
          <<<grid_size(plan.num_rows), encode_block_size, 0, stream.get()>>>(
            slots + plan.first_row, plan.num_rows, mask, key_decoder, value_decoder);
        CUCO_CUDA_TRY(cudaGetLastError());
      });
    // The batch owns the decoded columns: finish using them before releasing it
    sync(stream);
  }
  if (load_to_host(d_error.data<int>(), stream) != 0) {
    throw std::runtime_error("cuco::io: '" + path + "': a BYTE_ARRAY element has the wrong size");
  }
}

/// Reinsert restore: clears the container and bulk-inserts the live elements of every batch
template <typename Container>
void restore_reinsert(parquet_file_info const& info,
                      std::string const& path,
                      Container& container,
                      parquet_read_options const& options,
                      cuda::stream_ref stream)
{
  using types      = element_types<Container>;
  using key_type   = typename types::key_type;
  using value_type = typename types::value_type;

  if (info.size > static_cast<std::size_t>(container.capacity())) {
    throw std::invalid_argument("cuco::io: '" + path + "' holds " + std::to_string(info.size) +
                                " elements, more than the container capacity (" +
                                std::to_string(static_cast<std::size_t>(container.capacity())) +
                                ")");
  }

  auto const file_erased = info.erased_key_sentinel<key_type>();
  auto const has_erased  = info.has_erased_key();
  auto const empty_key   = container.empty_key_sentinel();
  auto const erased_key  = container.erased_key_sentinel();

  container.clear(stream);

  device_buffer d_flags{2 * sizeof(int), stream};  // [0]: decode error, [1]: sentinel collision
  CUCO_CUDA_TRY(cudaMemsetAsync(d_flags.data(), 0, 2 * sizeof(int), stream.get()));
  auto* const d_error     = d_flags.data<int>();
  auto* const d_collision = d_flags.data<int>() + 1;

  auto const columns = columns_of<Container>();
  for (auto const& plan : plan_batches(info, options.batch_rows)) {
    if (info.size == 0) { break; }
    auto const batch = read_batch(path, columns, plan, stream);
    with_batch_decoders<Container>(
      *batch, d_error, [&](auto key_decoder, auto value_decoder, auto const* mask) {
        using key_decoder_type   = decltype(key_decoder);
        using value_decoder_type = decltype(value_decoder);
        auto const elements      = cuda::make_transform_iterator(
          cuda::counting_iterator<cuda::std::int64_t>{0},
          row_to_element<types::has_payload, value_type, key_decoder_type, value_decoder_type>{
            key_decoder, value_decoder});
        auto const is_live = row_is_live<key_type, key_decoder_type>{
          mask, key_decoder, file_erased, has_erased, empty_key, erased_key, d_collision};
        container.insert_if_async(elements,
                                  elements + plan.num_rows,
                                  cuda::counting_iterator<cuda::std::int64_t>{0},
                                  is_live,
                                  stream);
      });
    sync(stream);
  }

  int h_flags[2] = {0, 0};
  CUCO_CUDA_TRY(cudaMemcpyAsync(
    h_flags, d_flags.data(), sizeof(h_flags), cudaMemcpyDeviceToHost, stream.get()));
  sync(stream);
  if (h_flags[0] != 0) {
    throw std::runtime_error("cuco::io: '" + path + "': a BYTE_ARRAY element has the wrong size");
  }
  if (h_flags[1] != 0) {
    throw std::runtime_error("cuco::io: '" + path +
                             "' contains a key equal to a sentinel of the target container; those "
                             "elements were not inserted");
  }
}

/**
 * @brief Looks up the live keys stored in the file and returns how many are missing.
 *
 * `full == false` only checks the live keys among the first `sample_rows` slots.
 */
template <typename Container>
std::int64_t count_missing_keys(parquet_file_info const& info,
                                std::string const& path,
                                Container const& container,
                                bool full,
                                parquet_read_options const& options,
                                cuda::stream_ref stream)
{
  using types                        = element_types<Container>;
  using key_type                     = typename types::key_type;
  constexpr std::int64_t sample_rows = std::int64_t{1} << 16;

  if (info.size == 0) { return 0; }

  auto const file_erased = info.erased_key_sentinel<key_type>();
  auto const has_erased  = info.has_erased_key();
  auto const empty_key   = info.empty_key_sentinel<key_type>();

  device_buffer d_flags{sizeof(int) + sizeof(std::int64_t) * 2, stream};
  CUCO_CUDA_TRY(cudaMemsetAsync(d_flags.data(), 0, d_flags.size(), stream.get()));
  auto* const d_error = d_flags.data<int>();
  auto* const d_count =
    reinterpret_cast<std::int64_t*>(d_flags.data<char>() + sizeof(std::int64_t));

  std::int64_t missing = 0;
  auto const columns   = columns_of<Container>(true);
  auto const plans     = plan_batches(info, full ? options.batch_rows : sample_rows);
  for (auto const& plan : plans) {
    auto const batch  = read_batch(path, columns, plan, stream);
    auto const n_rows = full ? plan.num_rows : std::min(plan.num_rows, sample_rows);
    with_batch_decoders<Container, true>(
      *batch, d_error, [&](auto key_decoder, auto, auto const* mask) {
        using key_decoder_type = decltype(key_decoder);
        auto const is_live     = row_is_live<key_type, key_decoder_type>{
          mask, key_decoder, file_erased, has_erased, empty_key, file_erased, d_error};

        // Rows holding a live key
        device_buffer rows{sizeof(std::int64_t) * n_rows, stream};
        auto const all_rows    = cuda::counting_iterator<std::int64_t>{0};
        std::size_t temp_bytes = 0;
        CUCO_CUDA_TRY(cub::DeviceSelect::If(nullptr,
                                            temp_bytes,
                                            all_rows,
                                            rows.data<std::int64_t>(),
                                            d_count,
                                            n_rows,
                                            is_live,
                                            stream.get()));
        device_buffer temp{temp_bytes, stream};
        CUCO_CUDA_TRY(cub::DeviceSelect::If(temp.data(),
                                            temp_bytes,
                                            all_rows,
                                            rows.data<std::int64_t>(),
                                            d_count,
                                            n_rows,
                                            is_live,
                                            stream.get()));
        auto const num_live = load_to_host(d_count, stream);
        if (num_live == 0) { return; }

        // Look them up
        device_buffer found{sizeof(bool) * num_live, stream};
        auto const keys = cuda::make_transform_iterator(rows.data<std::int64_t>(),
                                                        row_to_key<key_decoder_type>{key_decoder});
        container.contains(keys, keys + num_live, found.data<bool>(), stream);

        std::size_t reduce_bytes = 0;
        CUCO_CUDA_TRY(cub::DeviceReduce::TransformReduce(nullptr,
                                                         reduce_bytes,
                                                         found.data<bool>(),
                                                         d_count,
                                                         num_live,
                                                         cuda::std::plus<std::int64_t>{},
                                                         is_false{},
                                                         std::int64_t{0},
                                                         stream.get()));
        device_buffer reduce_temp{reduce_bytes, stream};
        CUCO_CUDA_TRY(cub::DeviceReduce::TransformReduce(reduce_temp.data(),
                                                         reduce_bytes,
                                                         found.data<bool>(),
                                                         d_count,
                                                         num_live,
                                                         cuda::std::plus<std::int64_t>{},
                                                         is_false{},
                                                         std::int64_t{0},
                                                         stream.get()));
        missing += load_to_host(d_count, stream);
      });
    sync(stream);
    if (not full) { break; }
  }
  if (load_to_host(d_error, stream) != 0) {
    throw std::runtime_error("cuco::io: '" + path + "': a BYTE_ARRAY element has the wrong size");
  }
  return missing;
}

/// Serializes member layouts as `name:storage:size:offset;...`
inline std::string serialize_fields(std::vector<field_info> const& fields)
{
  std::string out;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    out += (i ? ";" : "") + fields[i].name + ":" + to_string(fields[i].storage) + ":" +
           std::to_string(fields[i].size) + ":" + std::to_string(fields[i].offset);
  }
  return out;
}

/// Parses the output of `serialize_fields`
inline std::vector<field_info> parse_fields(std::string const& text, std::string const& path)
{
  std::vector<field_info> fields;
  std::size_t begin = 0;
  while (begin < text.size()) {
    auto end = text.find(';', begin);
    if (end == std::string::npos) { end = text.size(); }
    auto const entry = text.substr(begin, end - begin);
    std::vector<std::string> parts;
    std::size_t p = 0;
    while (true) {
      auto const q = entry.find(':', p);
      parts.push_back(entry.substr(p, q == std::string::npos ? std::string::npos : q - p));
      if (q == std::string::npos) { break; }
      p = q + 1;
    }
    if (parts.size() != 4) {
      throw std::runtime_error("cuco::io: '" + path + "': malformed member layout '" + entry + "'");
    }
    fields.push_back({parts[0],
                      storage_from_string(parts[1]),
                      static_cast<std::size_t>(std::stoull(parts[2])),
                      static_cast<std::size_t>(std::stoull(parts[3]))});
    begin = end + 1;
  }
  return fields;
}

/// Device buffers of the leaf columns of one chunk holding elements of type `T`
template <typename T>
class column_buffers {
 public:
  using layout_type                       = layout<T>;
  static constexpr std::size_t num_leaves = layout_type::num_leaves;

  /// Allocates the buffers of `chunk_rows` rows
  column_buffers(std::int64_t chunk_rows, cuda::stream_ref stream)
  {
    auto const sizes    = layout_type::sizes();
    auto const storages = layout_type::storages();
    auto const rows     = static_cast<std::size_t>(chunk_rows);
    for (std::size_t i = 0; i < num_leaves; ++i) {
      data_[i] = device_buffer{rows * sizes[i], stream};
      if (storages[i] == value_storage::binary and rows > 0) {
        offsets_[i] = device_buffer{sizeof(std::int32_t) * (rows + 1), stream};
      }
    }
  }

  /// @return Device encoder writing into the buffers
  [[nodiscard]] column_encoder<T> encoder() const
  {
    column_encoder<T> encoder{};
    for (std::size_t i = 0; i < num_leaves; ++i) {
      encoder.leaves[i] = leaf_out{data_[i].data(), offsets_[i].template data<std::int32_t>()};
    }
    return encoder;
  }

  /**
   * @return Backend view of the buffers. A struct column is never null: every member carries the
   * validity of the row instead (libcudf only encodes member values its own mask marks valid), so
   * each member leaf costs one definition level bit per slot
   */
  [[nodiscard]] device_column view(std::uint32_t const* null_mask, std::int64_t null_count) const
  {
    if constexpr (layout_type::is_struct) {
      device_column parent{nullptr, nullptr, nullptr, 0, {}};
      for (std::size_t i = 0; i < num_leaves; ++i) {
        parent.children.push_back(
          {data_[i].data(), offsets_[i].template data<std::int32_t>(), null_mask, null_count, {}});
      }
      return parent;
    } else {
      return {
        data_[0].data(), offsets_[0].template data<std::int32_t>(), null_mask, null_count, {}};
    }
  }

  /// @return Backend description of the column
  static column_spec spec(char const* name, column_encoding encoding)
  {
    if constexpr (layout_type::is_struct) {
      column_spec spec{
        name, value_storage::structure, static_cast<std::int32_t>(sizeof(T)), encoding, {}};
      auto const names    = member_names<T>();
      auto const sizes    = layout_type::sizes();
      auto const storages = layout_type::storages();
      for (std::size_t i = 0; i < num_leaves; ++i) {
        spec.children.push_back(
          {names[i], storages[i], static_cast<std::int32_t>(sizes[i]), encoding, {}});
      }
      return spec;
    } else {
      return {name, storage_of<T>(), static_cast<std::int32_t>(sizeof(T)), encoding, {}};
    }
  }

  /**
   * @throw std::invalid_argument for BYTE_STREAM_SPLIT on 8/16-bit leaves: libcudf 26.10 writes
   * it for INT32-backed narrow integers but cannot decode it (pyarrow can)
   */
  static void check_encoding(column_encoding encoding, char const* name)
  {
    if (encoding != column_encoding::byte_stream_split) { return; }
    for (auto const storage : layout_type::storages()) {
      if (storage == value_storage::int8 or storage == value_storage::uint8 or
          storage == value_storage::int16 or storage == value_storage::uint16 or
          storage == value_storage::boolean) {
        throw std::invalid_argument(std::string{"cuco::io::write_parquet: BYTE_STREAM_SPLIT is "
                                                "not supported for the 8/16-bit "} +
                                    name + " column");
      }
    }
  }

 private:
  std::array<device_buffer, num_leaves> data_;
  std::array<device_buffer, num_leaves> offsets_;
};

/// Decodes the footer metadata of a cuco file
inline parquet_file_info parse_file_info(raw_file_info raw, std::string const& path)
{
  auto const& kv = raw.key_value_metadata;
  auto const it  = kv.find(keys::format);
  if (it == kv.end() or it->second != format_name) {
    throw std::runtime_error("cuco::io: '" + path +
                             "' was not written by cuco::io::write_parquet (missing '" +
                             keys::format + "' footer metadata)");
  }
  auto const get = [&](char const* key) -> std::string const& { return require(kv, key, path); };
  auto const to_size = [&](char const* key) {
    return static_cast<std::size_t>(std::stoull(get(key)));
  };

  parquet_file_info info;
  info.format_version = std::stoi(get(keys::format_version));
  if (info.format_version > format_version) {
    throw std::runtime_error("cuco::io: '" + path + "' uses format version " +
                             std::to_string(info.format_version) + ", this build supports up to " +
                             std::to_string(format_version));
  }
  info.container   = get(keys::container);
  info.capacity    = to_size(keys::capacity);
  info.size        = to_size(keys::size);
  info.num_erased  = to_size(keys::num_erased);
  info.cg_size     = std::stoi(get(keys::cg_size));
  info.bucket_size = std::stoi(get(keys::bucket_size));
  info.key_size    = to_size(keys::key_size);
  info.key_storage = storage_from_string(get(keys::key_storage));
  if (info.key_storage == value_storage::structure) {
    info.key_fields = parse_fields(get(keys::key_fields), path);
  }
  info.key_type                  = get(keys::key_type);
  info.key_equal                 = get(keys::key_equal);
  info.probing_scheme            = get(keys::probing_scheme);
  info.empty_key_sentinel_bytes  = from_hex(get(keys::empty_key_sentinel));
  info.erased_key_sentinel_bytes = from_hex(get(keys::erased_key_sentinel));
  info.has_payload               = kv.count(keys::mapped_size) != 0;
  if (info.has_payload) {
    info.mapped_size    = to_size(keys::mapped_size);
    info.mapped_storage = storage_from_string(get(keys::mapped_storage));
    if (info.mapped_storage == value_storage::structure) {
      info.mapped_fields = parse_fields(get(keys::mapped_fields), path);
    }
    info.mapped_type                = get(keys::mapped_type);
    info.empty_value_sentinel_bytes = from_hex(get(keys::empty_value_sentinel));
  }
  info.num_rows                  = raw.num_rows;
  info.row_group_num_rows        = std::move(raw.row_group_num_rows);
  info.metadata                  = std::move(raw.key_value_metadata);
  info.column_uncompressed_bytes = std::move(raw.column_uncompressed_bytes);

  if (static_cast<std::size_t>(info.num_rows) != info.capacity) {
    throw std::runtime_error("cuco::io: '" + path + "' has " + std::to_string(info.num_rows) +
                             " rows but a capacity of " + std::to_string(info.capacity));
  }
  return info;
}

}  // namespace detail

inline parquet_file_info read_parquet_info(std::string const& path)
{
  return detail::parse_file_info(detail::read_raw_file_info(path), path);
}

template <typename Container>
void write_parquet(Container const& container,
                   std::string const& path,
                   parquet_write_options const& options,
                   cuda::stream_ref stream)
{
  using traits = detail::container_traits<Container>;
  static_assert(traits::supported,
                "cuco::io::write_parquet supports static_set, static_multiset, static_map and "
                "static_multimap");
  using types                = detail::element_types<Container>;
  using key_type             = typename types::key_type;
  using mapped_type          = typename types::mapped_type;
  using key_buffers          = detail::column_buffers<key_type>;
  using value_buffers        = detail::column_buffers<mapped_type>;
  constexpr bool has_payload = types::has_payload;
  constexpr bool any_binary  = detail::layout<key_type>::has_binary or
                              (has_payload and detail::layout<mapped_type>::has_binary);

  auto const capacity  = static_cast<std::int64_t>(container.capacity());
  auto const* slots    = container.data();
  auto const empty_key = container.empty_key_sentinel();

  key_buffers::check_encoding(options.key_encoding, detail::key_column);
  if constexpr (has_payload) {
    value_buffers::check_encoding(options.value_encoding, detail::value_column);
  }

  // Footer metadata
  auto const size      = static_cast<std::int64_t>(container.size(stream));
  auto const non_empty = detail::count_non_empty<has_payload>(slots, capacity, empty_key, stream);

  std::map<std::string, std::string> kv;
  for (auto const& [key, value] : options.user_metadata) {
    if (key.rfind("cuco.", 0) == 0) {
      throw std::invalid_argument("cuco::io::write_parquet: user metadata key '" + key +
                                  "' uses the reserved 'cuco.' prefix");
    }
    kv.emplace(key, value);
  }
  namespace keys                = detail::keys;
  kv[keys::format]              = detail::format_name;
  kv[keys::format_version]      = std::to_string(detail::format_version);
  kv[keys::container]           = traits::name;
  kv[keys::capacity]            = std::to_string(capacity);
  kv[keys::size]                = std::to_string(size);
  kv[keys::num_erased]          = std::to_string(non_empty - size);
  kv[keys::cg_size]             = std::to_string(Container::cg_size);
  kv[keys::bucket_size]         = std::to_string(Container::bucket_size);
  kv[keys::key_size]            = std::to_string(sizeof(key_type));
  kv[keys::key_storage]         = detail::to_string(detail::column_storage_of<key_type>());
  kv[keys::key_type]            = detail::type_name<key_type>();
  kv[keys::key_equal]           = detail::type_name<typename Container::key_equal>();
  kv[keys::probing_scheme]      = detail::type_name<typename Container::probing_scheme_type>();
  kv[keys::empty_key_sentinel]  = detail::to_hex(empty_key);
  kv[keys::erased_key_sentinel] = detail::to_hex(container.erased_key_sentinel());
  if constexpr (detail::layout<key_type>::is_struct) {
    kv[keys::key_fields] = detail::serialize_fields(detail::fields_of<key_type>());
  }
  if constexpr (has_payload) {
    kv[keys::mapped_size]          = std::to_string(sizeof(mapped_type));
    kv[keys::mapped_storage]       = detail::to_string(detail::column_storage_of<mapped_type>());
    kv[keys::mapped_type]          = detail::type_name<mapped_type>();
    kv[keys::empty_value_sentinel] = detail::to_hex(container.empty_value_sentinel());
    if constexpr (detail::layout<mapped_type>::is_struct) {
      kv[keys::mapped_fields] = detail::serialize_fields(detail::fields_of<mapped_type>());
    }
  }

  detail::writer_config config;
  config.columns.push_back(key_buffers::spec(detail::key_column, options.key_encoding));
  if constexpr (has_payload) {
    config.columns.push_back(value_buffers::spec(detail::value_column, options.value_encoding));
  }
  config.compression          = options.compression;
  config.statistics           = options.statistics;
  config.row_group_size_rows  = options.row_group_size_rows;
  config.row_group_size_bytes = options.row_group_size_bytes;
  config.write_v2_headers     = options.write_v2_headers;
  config.key_value_metadata   = std::move(kv);

  // Chunk geometry: a multiple of 32 rows (one mask word per warp), small enough for libcudf's
  // 32-bit row count and binary offsets
  constexpr std::int64_t max_binary_width =
    std::max<std::int64_t>({std::int64_t{1},
                            detail::layout<key_type>::max_binary_width,
                            has_payload ? detail::layout<mapped_type>::max_binary_width : 0});
  constexpr std::int64_t max_chunk =
    (std::numeric_limits<std::int32_t>::max() / max_binary_width) / 32 * 32;
  auto const rounded_capacity = (capacity + 31) / 32 * 32;
  auto const chunk_rows       = std::min<std::int64_t>(
    {std::max<std::int64_t>(static_cast<std::int64_t>(options.chunk_rows) / 32 * 32, 32),
           max_chunk,
           rounded_capacity});
  auto const num_words = chunk_rows / 32;

  key_buffers key_data{chunk_rows, stream};
  value_buffers value_data{has_payload ? chunk_rows : 0, stream};
  // Padded to 64 bytes like libcudf bitmask allocations
  detail::device_buffer mask{(static_cast<std::size_t>(num_words) * 4 + 63) / 64 * 64, stream};
  detail::device_buffer word_rank{any_binary ? sizeof(std::int32_t) * num_words : 0, stream};
  detail::device_buffer d_num_valid{sizeof(unsigned long long), stream};
  detail::device_buffer scan_temp;

  auto const key_encoder   = key_data.encoder();
  auto const value_encoder = value_data.encoder();

  // A failed write must not leave a truncated (but well-formed) file behind
  try {
    detail::parquet_writer writer{path, std::move(config), stream.get()};
    for (std::int64_t begin = 0; begin < capacity; begin += chunk_rows) {
      auto const n     = std::min(chunk_rows, capacity - begin);
      auto const words = (n + 31) / 32;

      CUCO_CUDA_TRY(
        cudaMemsetAsync(d_num_valid.data(), 0, sizeof(unsigned long long), stream.get()));
      detail::encode_fixed<has_payload>
        <<<detail::grid_size(n), detail::encode_block_size, 0, stream.get()>>>(
          slots + begin,
          n,
          empty_key,
          key_encoder,
          value_encoder,
          mask.data<std::uint32_t>(),
          d_num_valid.data<unsigned long long>());
      CUCO_CUDA_TRY(cudaGetLastError());
      auto const num_valid = static_cast<std::int64_t>(
        detail::load_to_host(d_num_valid.data<unsigned long long>(), stream));

      if constexpr (any_binary) {
        auto const popcounts =
          cuda::make_transform_iterator(mask.data<std::uint32_t>(), detail::popcount_op{});
        std::size_t temp_bytes = 0;
        CUCO_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
          nullptr, temp_bytes, popcounts, word_rank.data<std::int32_t>(), words, stream.get()));
        if (temp_bytes > scan_temp.size()) {
          scan_temp = detail::device_buffer{temp_bytes, stream};
        }
        CUCO_CUDA_TRY(cub::DeviceScan::ExclusiveSum(scan_temp.data(),
                                                    temp_bytes,
                                                    popcounts,
                                                    word_rank.data<std::int32_t>(),
                                                    words,
                                                    stream.get()));
        detail::encode_binary<has_payload>
          <<<detail::grid_size(n), detail::encode_block_size, 0, stream.get()>>>(
            slots + begin,
            n,
            mask.data<std::uint32_t>(),
            word_rank.data<std::int32_t>(),
            static_cast<std::int32_t>(num_valid),
            key_encoder,
            value_encoder);
        CUCO_CUDA_TRY(cudaGetLastError());
        detail::sync(stream);
      }

      auto const null_count = n - num_valid;
      auto const* null_mask = null_count > 0 ? mask.data<std::uint32_t>() : nullptr;
      std::vector<detail::device_column> columns;
      columns.push_back(key_data.view(null_mask, null_count));
      if constexpr (has_payload) { columns.push_back(value_data.view(null_mask, null_count)); }
      writer.write(n, columns);
    }
    writer.close();
  } catch (...) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(path, ec)) { std::filesystem::remove(path, ec); }
    throw;
  }
}

template <typename Container>
restore_mode read_parquet_into(std::string const& path,
                               Container& container,
                               parquet_read_options const& options,
                               cuda::stream_ref stream)
{
  static_assert(detail::container_traits<Container>::supported,
                "cuco::io::read_parquet_into supports static_set, static_multiset, static_map and "
                "static_multimap");

  auto const info = read_parquet_info(path);
  detail::check_element_compatibility<Container>(info, path);

  if (options.mode != restore_mode::reinsert) {
    auto const reason = detail::exact_incompatibility(info, container);
    if (not reason.empty() and options.mode == restore_mode::exact) {
      throw std::invalid_argument("cuco::io::read_parquet_into: cannot restore '" + path +
                                  "' exactly: " + reason);
    }
    if (reason.empty()) {
      detail::restore_exact(info, path, container, options, stream);
      if (options.verify == verify_mode::none) { return restore_mode::exact; }
      auto const missing = detail::count_missing_keys(
        info, path, container, options.verify == verify_mode::full, options, stream);
      if (missing == 0) { return restore_mode::exact; }
      if (options.mode == restore_mode::exact) {
        container.clear(stream);
        throw std::runtime_error(
          "cuco::io::read_parquet_into: exact restore of '" + path + "' failed verification (" +
          std::to_string(missing) +
          " keys not found). The container's hash function or probing scheme state (e.g. its "
          "seed) likely differs from the one used to write the file");
      }
      // automatic: the layout cannot be trusted, rebuild by hashing
    }
  }
  detail::restore_reinsert(info, path, container, options, stream);
  return restore_mode::reinsert;
}

template <typename Container>
Container read_parquet(std::string const& path,
                       parquet_read_options const& options,
                       cuda::stream_ref stream)
{
  using traits = detail::container_traits<Container>;
  static_assert(traits::supported,
                "cuco::io::read_parquet supports static_set, static_multiset, static_map and "
                "static_multimap");

  auto const info     = read_parquet_info(path);
  auto const capacity = [&]() -> std::size_t {
    if (options.capacity > 0) { return options.capacity; }
    if (options.desired_load_factor > 0.) {
      if (options.desired_load_factor > 1.) {
        throw std::invalid_argument("cuco::io::read_parquet: desired_load_factor must be <= 1");
      }
      return std::max<std::size_t>(
        1,
        static_cast<std::size_t>(
          std::ceil(static_cast<double>(info.size) / options.desired_load_factor)));
    }
    return info.capacity;
  }();

  auto container = traits::make(capacity, info, stream);
  read_parquet_into(path, container, options, stream);
  return container;
}

}  // namespace cuco::io
