/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuco/parquet.cuh>
#include <cuco/static_map.cuh>

#include <cuda/iterator>
#include <thrust/device_vector.h>
#include <thrust/equal.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>

/**
 * @file parquet_persistence_example.cu
 * @brief Persists a `cuco::static_map` as a Parquet file and restores it, either exactly (the slot
 * array is rebuilt in GPU memory without rehashing) or into a container of another capacity (the
 * elements are bulk-inserted again).
 *
 * Requires cuco configured with `-DCUCO_BUILD_PARQUET=ON` (links `cuco::parquet`, i.e. libcudf).
 */

struct make_pair {
  __host__ __device__ cuco::pair<std::int32_t, std::int32_t> operator()(std::int32_t i) const
  {
    return {i, i * 10};
  }
};

struct times_ten {
  __host__ __device__ std::int32_t operator()(std::int32_t i) const { return i * 10; }
};

template <typename F>
double time_ms(F&& f)
{
  auto const start = std::chrono::steady_clock::now();
  f();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
    .count();
}

int main(int argc, char** argv)
{
  using map_type = cuco::static_map<std::int32_t, std::int32_t>;

  std::string const path =
    argc > 1 ? argv[1]
             : (std::filesystem::temp_directory_path() / "cuco_static_map.parquet").string();
  std::size_t constexpr num_keys = 10'000'000;

  // Build a map at a 50% load factor
  map_type map{
    num_keys * 2, cuco::empty_key<std::int32_t>{-1}, cuco::empty_value<std::int32_t>{-1}};
  auto const pairs =
    cuda::make_transform_iterator(cuda::counting_iterator<std::int32_t>{0}, make_pair{});
  map.insert(pairs, pairs + num_keys);

  // Save: one Parquet row per slot, empty slots are nulls; ZSTD compressed by libcudf
  cuco::io::parquet_write_options write_options;
  write_options.compression = cuco::io::compression_type::zstd;
  auto const write_ms       = time_ms([&] { cuco::io::write_parquet(map, path, write_options); });

  auto const info       = cuco::io::read_parquet_info(path);
  auto const slot_bytes = map.capacity() * sizeof(map_type::value_type);
  std::printf("wrote %s in %.1f ms\n", path.c_str(), write_ms);
  std::printf("  container=%s capacity=%zu size=%zu key=%s(%s) value=%s(%s)\n",
              info.container.c_str(),
              info.capacity,
              info.size,
              info.key_type.c_str(),
              cuco::io::detail::to_string(info.key_storage),
              info.mapped_type.c_str(),
              cuco::io::detail::to_string(info.mapped_storage));
  std::printf("  file: %.1f MB, slot array in GPU memory: %.1f MB\n",
              std::filesystem::file_size(path) / 1e6,
              slot_bytes / 1e6);

  // Restore exactly: same capacity, sentinels and hash function -> no insert needed
  cuco::io::restore_mode mode{};
  auto const exact_ms = time_ms([&] {
    map_type restored = cuco::io::read_parquet<map_type>(path);
    mode              = restored.capacity() == map.capacity() ? cuco::io::restore_mode::exact
                                                              : cuco::io::restore_mode::reinsert;
    std::printf("exact restore: size=%zu\n", static_cast<std::size_t>(restored.size()));
  });
  std::printf("  %s restore in %.1f ms\n",
              mode == cuco::io::restore_mode::exact ? "exact" : "reinsert",
              exact_ms);

  // Restore into a container with a different capacity (here 80% load factor) -> bulk insert
  map_type resized{static_cast<std::size_t>(num_keys / 0.8),
                   cuco::empty_key<std::int32_t>{-1},
                   cuco::empty_value<std::int32_t>{-1}};
  auto const resize_ms = time_ms([&] { mode = cuco::io::read_parquet_into(path, resized); });
  std::printf("resized restore (%s): capacity=%zu size=%zu in %.1f ms\n",
              mode == cuco::io::restore_mode::exact ? "exact" : "reinsert",
              static_cast<std::size_t>(resized.capacity()),
              static_cast<std::size_t>(resized.size()),
              resize_ms);

  // Check the payloads
  thrust::device_vector<std::int32_t> found(num_keys);
  auto const keys = cuda::counting_iterator<std::int32_t>{0};
  resized.find(keys, keys + num_keys, found.begin());
  auto const expected = cuda::make_transform_iterator(keys, times_ten{});
  bool const ok       = thrust::equal(found.begin(), found.end(), expected);
  std::printf("%s\n", ok ? "all payloads match" : "payload mismatch!");

  std::filesystem::remove(path);
  return ok ? 0 : 1;
}
