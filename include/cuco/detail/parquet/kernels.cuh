/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuco/detail/bitwise_compare.cuh>
#include <cuco/detail/parquet/codec.cuh>
#include <cuco/detail/utility/cuda.cuh>

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

namespace cuco::io::detail {

inline constexpr int encode_block_size = 256;  ///< Block size of the persistence kernels

/// Key of a slot
template <bool HasPayload, typename Slot>
__device__ constexpr auto slot_key(Slot const& slot) noexcept
{
  if constexpr (HasPayload) {
    return slot.first;
  } else {
    return slot;
  }
}

/**
 * @brief First encoding pass over `n` slots.
 *
 * Writes the validity bitmask (a slot is valid iff its key is not the empty key, so erased slots
 * are kept), the fixed-width key/payload leaf columns, and accumulates the number of valid rows.
 * BYTE_ARRAY leaves are handled by `encode_binary` once the row ranks are known.
 *
 * Rows are processed one warp (32 rows, i.e. one mask word) at a time.
 */
template <bool HasPayload, typename Slot, typename Key, typename KeyEncoder, typename ValueEncoder>
CUCO_KERNEL __launch_bounds__(encode_block_size) void encode_fixed(
  Slot const* __restrict__ slots,
  cuda::std::int64_t n,
  Key empty_key,
  KeyEncoder key_encoder,
  ValueEncoder value_encoder,
  cuda::std::uint32_t* __restrict__ mask,
  unsigned long long* __restrict__ num_valid)
{
  constexpr auto warp_size = 32;
  auto const lane          = static_cast<int>(threadIdx.x % warp_size);
  auto const warp = static_cast<cuda::std::int64_t>(blockIdx.x) * (blockDim.x / warp_size) +
                    threadIdx.x / warp_size;
  auto const num_warps = static_cast<cuda::std::int64_t>(gridDim.x) * (blockDim.x / warp_size);

  unsigned long long count = 0;
  for (auto base = warp * warp_size; base < n; base += num_warps * warp_size) {
    auto const row = base + lane;
    bool valid     = false;
    if (row < n) {
      auto const slot = slots[row];
      auto const key  = slot_key<HasPayload>(slot);
      valid           = not cuco::detail::bitwise_compare(key, empty_key);
      key_encoder.write_fixed(row, key);
      if constexpr (HasPayload) { value_encoder.write_fixed(row, slot.second); }
    }
    auto const word = __ballot_sync(0xffffffffu, valid);
    if (lane == 0) {
      mask[base / warp_size] = word;
      count += __popc(word);
    }
  }
  if (lane == 0 and count > 0) { atomicAdd(num_valid, count); }
}

/**
 * @brief Second encoding pass: writes the BYTE_ARRAY leaf columns.
 *
 * `word_rank[w]` is the number of valid rows before mask word `w`. A valid row of rank `r`
 * stores a leaf of type `M` at `[r * sizeof(M), (r + 1) * sizeof(M))`, null rows are empty.
 */
template <bool HasPayload, typename Slot, typename KeyEncoder, typename ValueEncoder>
CUCO_KERNEL __launch_bounds__(encode_block_size) void encode_binary(
  Slot const* __restrict__ slots,
  cuda::std::int64_t n,
  cuda::std::uint32_t const* __restrict__ mask,
  cuda::std::int32_t const* __restrict__ word_rank,
  cuda::std::int32_t num_valid,
  KeyEncoder key_encoder,
  ValueEncoder value_encoder)
{
  auto const stride = static_cast<cuda::std::int64_t>(gridDim.x) * blockDim.x;
  for (auto row = static_cast<cuda::std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < n;
       row += stride) {
    auto const word  = mask[row / 32];
    auto const bit   = static_cast<unsigned>(row % 32);
    auto const valid = ((word >> bit) & 1u) != 0;
    auto const rank  = word_rank[row / 32] + __popc(word & ((1u << bit) - 1u));
    auto const slot  = slots[row];
    if constexpr (KeyEncoder::has_binary) {
      key_encoder.write_binary(row, rank, valid, slot_key<HasPayload>(slot), n, num_valid);
    }
    if constexpr (HasPayload) {
      if constexpr (ValueEncoder::has_binary) {
        value_encoder.write_binary(row, rank, valid, slot.second, n, num_valid);
      }
    }
  }
}

/**
 * @brief Exact restore: writes the non-null rows of a batch into `n` consecutive slots, no
 * hashing involved.
 *
 * Null rows are skipped: the container is cleared beforehand, so empty slots keep the exact bytes
 * cuco's own initialization wrote. Every other row (including erased slots) is copied verbatim.
 */
template <bool HasPayload, typename Slot, typename KeyDecoder, typename ValueDecoder>
CUCO_KERNEL __launch_bounds__(encode_block_size) void decode_slots(
  Slot* __restrict__ slots,
  cuda::std::int64_t n,
  cuda::std::uint32_t const* __restrict__ mask,
  KeyDecoder key_decoder,
  ValueDecoder value_decoder)
{
  auto const stride = static_cast<cuda::std::int64_t>(gridDim.x) * blockDim.x;
  for (auto row = static_cast<cuda::std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < n;
       row += stride) {
    if (is_valid(mask, row)) {
      if constexpr (HasPayload) {
        slots[row] = Slot{key_decoder(row), value_decoder(row)};
      } else {
        slots[row] = key_decoder(row);
      }
    }
  }
}

/// Decodes the container element (key or key/payload pair) stored in a row
template <bool HasPayload, typename Value, typename KeyDecoder, typename ValueDecoder>
struct row_to_element {
  KeyDecoder key_decoder;
  ValueDecoder value_decoder;

  __host__ __device__ Value operator()(cuda::std::int64_t row) const noexcept
  {
    if constexpr (HasPayload) {
      return Value{key_decoder(row), value_decoder(row)};
    } else {
      return key_decoder(row);
    }
  }
};

/// Decodes the key stored in a row
template <typename KeyDecoder>
struct row_to_key {
  KeyDecoder key_decoder;

  __host__ __device__ typename KeyDecoder::value_type operator()(
    cuda::std::int64_t row) const noexcept
  {
    return key_decoder(row);
  }
};

/**
 * @brief Whether a row holds a live element, i.e. it is not null and not an erased slot.
 *
 * Rows whose key collides with one of the target container's sentinels are skipped and flagged.
 */
template <typename Key, typename KeyDecoder>
struct row_is_live {
  cuda::std::uint32_t const* mask;
  KeyDecoder key_decoder;
  Key file_erased_key;
  bool file_has_erased_key;
  Key target_empty_key;
  Key target_erased_key;
  int* sentinel_collision;

  __host__ __device__ bool operator()(cuda::std::int64_t row) const noexcept
  {
    if (not is_valid(mask, row)) { return false; }
    auto const key = key_decoder(row);
    if (file_has_erased_key and cuco::detail::bitwise_compare(key, file_erased_key)) {
      return false;
    }
    if (cuco::detail::bitwise_compare(key, target_empty_key) or
        cuco::detail::bitwise_compare(key, target_erased_key)) {
      *sentinel_collision = 1;
      return false;
    }
    return true;
  }
};

/// Whether a slot's key is not the empty key (live or erased)
template <bool HasPayload, typename Key>
struct slot_is_non_empty {
  Key empty_key;

  template <typename Slot>
  __device__ cuda::std::int64_t operator()(Slot const& slot) const noexcept
  {
    return cuco::detail::bitwise_compare(slot_key<HasPayload>(slot), empty_key) ? 0 : 1;
  }
};

/// Popcount of a mask word
struct popcount_op {
  __device__ cuda::std::int32_t operator()(cuda::std::uint32_t word) const noexcept
  {
    return __popc(word);
  }
};

/// Whether `out[i]` is false (a lookup that missed)
struct is_false {
  __device__ cuda::std::int64_t operator()(bool found) const noexcept { return found ? 0 : 1; }
};

}  // namespace cuco::io::detail
