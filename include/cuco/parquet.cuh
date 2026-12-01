/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuco/detail/parquet/backend.hpp>
#include <cuco/detail/parquet/container_traits.cuh>
#include <cuco/parquet_fields.hpp>
#include <cuco/parquet_types.hpp>

#include <cuda/stream>

#include <string>

/**
 * @file parquet.cuh
 * @brief Persistence of `cuco::static_set`, `cuco::static_multiset`, `cuco::static_map` and
 * `cuco::static_multimap` as Parquet files, using libcudf for encoding, compression and I/O.
 *
 * @note Requires linking against the `cuco::parquet` library (configure cuco with
 * `-DCUCO_BUILD_PARQUET=ON`). The header itself does not include libcudf.
 *
 * ## File layout
 * A container with capacity `C` is stored as a Parquet table of exactly `C` rows: row `i` is
 * slot `i` of the underlying slot array.
 * - column `key`: the slot key; null for empty slots (an empty slot only costs its definition
 *   level, i.e. about a bit before compression). Erased slots (tombstones) are kept.
 * - column `value` (maps only): the slot payload, null for empty slots.
 *
 * Arithmetic types keep their native Parquet type, other 4- and 8-byte types are stored as
 * `uint32`/`uint64` bit patterns, and every other size (e.g. 24-, 48- or 96-bit structs) is
 * stored as a `BYTE_ARRAY` of exactly `sizeof(T)` bytes, encoded with `DELTA_LENGTH_BYTE_ARRAY`
 * by default, so neither the padding of a wider native type nor the padding of the slot
 * (`cuco::pair` alignment) is stored.
 *
 * Struct keys/payloads whose members are declared with `CUCO_PARQUET_FIELDS` (see
 * `cuco/parquet_fields.hpp`) are stored as a REQUIRED Parquet `STRUCT` column with one OPTIONAL
 * leaf column per member (`key.a`, `value.x`, ...): an empty slot has all members null. Each
 * member is stored like a top-level element of its type and gets its own encoding, compression
 * and statistics, and padding between members is never written. Every member leaf carries its own
 * definition levels (one bit per slot), so for members with random values this layout is a bit
 * larger than a single whole-value column; for members of different entropy it is much smaller
 * before compression.
 *
 * The footer key-value metadata (`cuco.*` keys) records the container kind, capacity, size,
 * probing/bucket geometry, element sizes and storages, sentinels (as hex bytes) and the type
 * names of the probing scheme and key equality; see `cuco::io::parquet_file_info`.
 *
 * ## Restoring
 * - exact: when the target container has the same kind, capacity, geometry, sentinels and
 *   probing scheme type, the slot array is rebuilt directly in GPU memory from the decoded
 *   columns, without hashing anything. Because the hash function's state (e.g. its seed) cannot
 *   be inspected, a sample of the restored keys is looked up afterwards (see `verify_mode`).
 * - reinsert: otherwise (e.g. a different capacity), the container is cleared and the live
 *   elements are bulk-inserted batch by batch, which is how a persisted container is resized.
 */

namespace cuco::io {

/**
 * @brief Reads the footer of a file written by `write_parquet`, without decoding any data.
 *
 * @throw std::runtime_error If the file cannot be read or was not written by `write_parquet`
 *
 * @param path Input file path
 * @return The decoded metadata
 */
parquet_file_info read_parquet_info(std::string const& path);

/**
 * @brief Persists a container (its whole slot array) as a Parquet file.
 *
 * The slot array is encoded `options.chunk_rows` slots at a time, so the temporary device
 * memory is bounded independently of the capacity.
 *
 * @note This function synchronizes `stream`. No concurrent modification of `container` is
 * allowed while it runs.
 *
 * @throw std::invalid_argument If a `user_metadata` key starts with `cuco.`
 * @throw std::runtime_error If libcudf fails to encode or write the file
 *
 * @tparam Container `cuco::static_set`, `cuco::static_multiset`, `cuco::static_map` or
 * `cuco::static_multimap`
 *
 * @param container Container to persist
 * @param path Output file path (overwritten)
 * @param options Compression, encodings and chunking options
 * @param stream CUDA stream used for this operation
 */
/**
 * @brief Makes libcudf allocate the device memory it needs to encode/decode Parquet from `pool`,
 * e.g. the device's default pool (`cudaDeviceGetDefaultMemPool`) that `cuco::cuda_allocator` and
 * the persistence layer's own temporaries use.
 *
 * Temporaries then become stream ordered and are reused across batches, and the combined peak of
 * all device allocations can be read with `cudaMemPoolGetAttribute(pool,
 * cudaMemPoolAttrUsedMemHigh, ...)`. Without a call, libcudf uses its default device resource.
 *
 * @note Process wide (libcudf's current device resource), applies to the current device only.
 *
 * @param pool CUDA memory pool, or `nullptr` to restore libcudf's default device resource
 */
inline void set_memory_pool(cudaMemPool_t pool) { detail::set_libcudf_memory_pool(pool); }

template <typename Container>
void write_parquet(Container const& container,
                   std::string const& path,
                   parquet_write_options const& options = {},
                   cuda::stream_ref stream              = cuda::stream_ref{cudaStream_t{nullptr}});

/**
 * @brief Replaces the contents of `container` with the elements persisted in `path`.
 *
 * With `restore_mode::automatic`, the slot array is restored exactly (no hashing) when the file
 * layout matches `container` (same kind, capacity, cg/bucket size, sentinels and probing scheme /
 * key equality types) and the post-restore verification passes; otherwise the container is
 * cleared and every live element is bulk-inserted, e.g. to load into a container of a different
 * capacity.
 *
 * @note This function synchronizes `stream`.
 *
 * @throw std::invalid_argument If the key/payload types are incompatible with the file, if
 * `restore_mode::exact` is requested but the layouts differ, or if the container is too small
 * @throw std::runtime_error If reading fails, if an exact restore fails verification in
 * `restore_mode::exact` (the container is left empty), or if the file contains a key equal to a
 * sentinel of `container`
 *
 * @tparam Container `cuco::static_set`, `cuco::static_multiset`, `cuco::static_map` or
 * `cuco::static_multimap`
 *
 * @param path Input file path
 * @param container Container to load into
 * @param options Restore options
 * @param stream CUDA stream used for this operation
 *
 * @return The restore strategy that was actually used (`exact` or `reinsert`)
 */
template <typename Container>
restore_mode read_parquet_into(std::string const& path,
                               Container& container,
                               parquet_read_options const& options = {},
                               cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

/**
 * @brief Creates a container from a file written by `write_parquet`.
 *
 * The container is constructed with the sentinels stored in the file and default-constructed
 * key equality, probing scheme and allocator. Its capacity is `options.capacity` if non-zero,
 * else `size / options.desired_load_factor` if that is positive, else the capacity stored in the
 * file, in which case the slot array is restored exactly. For stateful hashers (e.g. a custom
 * seed) or allocators, construct the container yourself, e.g. from `read_parquet_info`, and call
 * `read_parquet_into`.
 *
 * @note This function synchronizes `stream`.
 *
 * @tparam Container `cuco::static_set`, `cuco::static_multiset`, `cuco::static_map` or
 * `cuco::static_multimap`
 *
 * @param path Input file path
 * @param options Restore options
 * @param stream CUDA stream used for this operation
 *
 * @return The restored container
 */
template <typename Container>
Container read_parquet(std::string const& path,
                       parquet_read_options const& options = {},
                       cuda::stream_ref stream = cuda::stream_ref{cudaStream_t{nullptr}});

}  // namespace cuco::io

#include <cuco/detail/parquet/parquet.inl>
