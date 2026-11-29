/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <test_utils.hpp>

#include <cuco/detail/__config>
#include <cuco/detail/utility/cuda.hpp>
#include <cuco/static_set.cuh>

#include <cuda/atomic>
#include <cuda/functional>
#include <cuda/iterator>
#include <thrust/device_vector.h>

#include <cooperative_groups.h>

#include <catch2/catch_template_test_macros.hpp>

#include <cstddef>
#include <new>

using counter_type = cuda::atomic<std::size_t, cuda::thread_scope_system>;

// Approves odd keys if `approve_odd` is set. Counts the calls on empty slots, which must never
// happen.
template <typename Key>
struct odd_key_is_stale {
  bool approve_odd;
  Key empty_key;
  counter_type* sentinel_calls;

  __device__ bool operator()(Key const& slot) const noexcept
  {
    if (slot == empty_key) { sentinel_calls->fetch_add(1, cuda::memory_order_relaxed); }
    return approve_odd and slot % 2 != 0;
  }
};

template <class Ref, class InputIt, class CanOverwrite>
CUCO_KERNEL void insert_overwrite(
  Ref ref, InputIt first, std::size_t n, CanOverwrite can_overwrite, counter_type* num_inserted)
{
  constexpr auto cg_size = Ref::cg_size;
  auto const loop_stride = cuco::detail::grid_stride() / cg_size;
  auto idx               = cuco::detail::global_thread_id() / cg_size;

  while (idx < n) {
    if constexpr (cg_size == 1) {
      if (ref.insert(*(first + idx), can_overwrite)) {
        num_inserted->fetch_add(1, cuda::memory_order_relaxed);
      }
    } else {
      auto const tile =
        cuco::test::cg::tiled_partition<cg_size>(cuco::test::cg::this_thread_block());
      if (ref.insert(tile, *(first + idx), can_overwrite) and tile.thread_rank() == 0) {
        num_inserted->fetch_add(1, cuda::memory_order_relaxed);
      }
    }
    idx += loop_stride;
  }
}

TEMPLATE_TEST_CASE_SIG(
  "static_set insert with slot overwrite",
  "",
  ((typename Key, cuco::test::probe_sequence Probe, int CGSize), Key, Probe, CGSize),
  (int32_t, cuco::test::probe_sequence::double_hashing, 1),
  (int32_t, cuco::test::probe_sequence::double_hashing, 2),
  (int64_t, cuco::test::probe_sequence::linear_probing, 1),
  (int64_t, cuco::test::probe_sequence::linear_probing, 2))
{
  using probe = std::conditional_t<Probe == cuco::test::probe_sequence::linear_probing,
                                   cuco::linear_probing<CGSize, cuco::default_hash_function<Key>>,
                                   cuco::double_hashing<CGSize, cuco::default_hash_function<Key>>>;

  constexpr Key empty_key{-1};

  auto set = cuco::static_set{
    std::size_t{10'000}, cuco::empty_key<Key>{empty_key}, {}, probe{}, {}, cuco::storage<2>{}};

  auto const capacity  = static_cast<std::size_t>(set.capacity());
  auto const num_stale = capacity / 2;  // number of odd keys in [0, capacity)
  auto const num_fresh = capacity - num_stale;

  counter_type* counters;
  CUCO_CUDA_TRY(cudaMallocHost(&counters, 2 * sizeof(counter_type)));
  auto* const num_inserted   = new (counters) counter_type{0};
  auto* const sentinel_calls = new (counters + 1) counter_type{0};

  auto const insert = [&](auto first, std::size_t n, bool approve_odd) {
    num_inserted->store(0);
    insert_overwrite<<<cuco::detail::grid_size(n, CGSize), cuco::detail::default_block_size()>>>(
      set.ref(cuco::insert),
      first,
      n,
      odd_key_is_stale<Key>{approve_odd, empty_key, sentinel_calls},
      num_inserted);
    CUCO_CUDA_TRY(cudaDeviceSynchronize());
    return num_inserted->load();
  };

  auto const old_keys = cuda::counting_iterator<Key>(0);
  auto const odd_keys = cuda::make_transform_iterator(
    cuda::counting_iterator<Key>(0),
    cuda::proclaim_return_type<Key>([] __device__(Key i) { return 2 * i + 1; }));
  auto const even_keys = cuda::make_transform_iterator(
    cuda::counting_iterator<Key>(0),
    cuda::proclaim_return_type<Key>([] __device__(Key i) { return 2 * i; }));
  // Even keys beyond the initial range, i.e., never stale
  auto const new_keys = cuda::make_transform_iterator(
    cuda::counting_iterator<Key>(static_cast<Key>(capacity)),
    cuda::proclaim_return_type<Key>([] __device__(Key i) { return 2 * i; }));

  // Fill every slot. The predicate approves no slot, so this is a plain insertion.
  REQUIRE(insert(old_keys, capacity, false) == capacity);
  REQUIRE(set.size() == capacity);

  REQUIRE(insert(new_keys, num_stale, true) == num_stale);
  REQUIRE(set.size() == capacity);

  thrust::device_vector<bool> found(capacity);
  set.contains(odd_keys, odd_keys + num_stale, found.begin());
  REQUIRE(cuco::test::none_of(found.begin(), found.begin() + num_stale, cuda::std::identity{}));
  set.contains(even_keys, even_keys + num_fresh, found.begin());
  REQUIRE(cuco::test::all_of(found.begin(), found.begin() + num_fresh, cuda::std::identity{}));
  set.contains(new_keys, new_keys + num_stale, found.begin());
  REQUIRE(cuco::test::all_of(found.begin(), found.begin() + num_stale, cuda::std::identity{}));

  // No stale slot is left, so a further insertion fails
  REQUIRE(insert(new_keys + num_stale, 1, true) == 0);

  REQUIRE(sentinel_calls->load() == 0);

  CUCO_CUDA_TRY(cudaFreeHost(counters));
}
