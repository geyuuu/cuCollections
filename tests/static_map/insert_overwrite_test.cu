/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <test_utils.hpp>

#include <cuco/detail/__config>
#include <cuco/detail/utility/cuda.hpp>
#include <cuco/static_map.cuh>

#include <cuda/atomic>
#include <cuda/functional>
#include <cuda/iterator>
#include <thrust/device_vector.h>

#include <cooperative_groups.h>

#include <catch2/catch_template_test_macros.hpp>

#include <cstddef>
#include <new>

using counter_type = cuda::atomic<std::size_t, cuda::thread_scope_system>;

// Approves slots with an odd payload if `approve_odd` is set. Counts the calls on empty or erased
// slots, which must never happen.
template <typename Key>
struct odd_payload_is_stale {
  bool approve_odd;
  Key empty_key;
  Key erased_key;
  counter_type* sentinel_calls;

  template <typename Slot>
  __device__ bool operator()(Slot const& slot) const noexcept
  {
    if (slot.first == empty_key or slot.first == erased_key) {
      sentinel_calls->fetch_add(1, cuda::memory_order_relaxed);
    }
    return approve_odd and slot.second % 2 != 0;
  }
};

template <typename Key, typename Value>
struct payload_is_multiple_of_key {
  Value factor;

  __device__ bool operator()(Value v, Key k) const noexcept
  {
    return v == static_cast<Value>(factor * k);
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

// Exercises the brace-initializer overloads
template <class Ref, class Key, class CanOverwrite>
CUCO_KERNEL void insert_overwrite_braced(Ref ref,
                                         Key key,
                                         CanOverwrite can_overwrite,
                                         counter_type* num_inserted)
{
  constexpr auto cg_size = Ref::cg_size;
  if constexpr (cg_size == 1) {
    if (ref.insert({key, key * 2}, can_overwrite)) {
      num_inserted->fetch_add(1, cuda::memory_order_relaxed);
    }
  } else {
    auto const tile = cuco::test::cg::tiled_partition<cg_size>(cuco::test::cg::this_thread_block());
    if (ref.insert(tile, {key, key * 2}, can_overwrite) and tile.thread_rank() == 0) {
      num_inserted->fetch_add(1, cuda::memory_order_relaxed);
    }
  }
}

TEMPLATE_TEST_CASE_SIG(
  "static_map insert with slot overwrite",
  "",
  ((typename Key, typename Value, cuco::test::probe_sequence Probe, int CGSize),
   Key,
   Value,
   Probe,
   CGSize),
  (int32_t, int32_t, cuco::test::probe_sequence::double_hashing, 1),
  (int32_t, int32_t, cuco::test::probe_sequence::double_hashing, 2),
  (int32_t, int32_t, cuco::test::probe_sequence::linear_probing, 1),
  (int32_t, int32_t, cuco::test::probe_sequence::linear_probing, 2)
#if defined(CUCO_HAS_128BIT_ATOMICS)
    ,
  (int64_t, int64_t, cuco::test::probe_sequence::double_hashing, 1),
  (int64_t, int64_t, cuco::test::probe_sequence::linear_probing, 2)
#endif
)
{
  using probe = std::conditional_t<
    Probe == cuco::test::probe_sequence::linear_probing,
    cuco::linear_probing<CGSize, cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>,
    cuco::double_hashing<CGSize,
                         cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>,
                         cuda::hash<Key, cuda::hash_algorithm::murmurhash3_32>>>;

  constexpr Key empty_key{-1};
  constexpr Key erased_key{-2};

  auto map = cuco::static_map<Key,
                              Value,
                              cuco::extent<std::size_t>,
                              cuda::thread_scope_device,
                              cuda::std::equal_to<Key>,
                              probe,
                              cuco::cuda_allocator<cuda::std::byte>,
                              cuco::storage<2>>{std::size_t{10'000},
                                                cuco::empty_key<Key>{empty_key},
                                                cuco::empty_value<Value>{-1},
                                                cuco::erased_key<Key>{erased_key}};

  auto const capacity  = static_cast<std::size_t>(map.capacity());
  auto const num_stale = capacity / 2;  // number of odd keys in [0, capacity)
  auto const num_fresh = capacity - num_stale;

  counter_type* counters;
  CUCO_CUDA_TRY(cudaMallocHost(&counters, 2 * sizeof(counter_type)));
  auto* const num_inserted   = new (counters) counter_type{0};
  auto* const sentinel_calls = new (counters + 1) counter_type{0};

  auto const pred = [&](bool approve_odd) {
    return odd_payload_is_stale<Key>{approve_odd, empty_key, erased_key, sentinel_calls};
  };
  auto const insert = [&](auto first, std::size_t n, bool approve_odd) {
    num_inserted->store(0);
    insert_overwrite<<<cuco::detail::grid_size(n, CGSize), cuco::detail::default_block_size()>>>(
      map.ref(cuco::insert), first, n, pred(approve_odd), num_inserted);
    CUCO_CUDA_TRY(cudaDeviceSynchronize());
    return num_inserted->load();
  };

  auto const odd_keys = cuda::make_transform_iterator(
    cuda::counting_iterator<Key>(0),
    cuda::proclaim_return_type<Key>([] __device__(Key i) { return 2 * i + 1; }));
  auto const even_keys = cuda::make_transform_iterator(
    cuda::counting_iterator<Key>(0),
    cuda::proclaim_return_type<Key>([] __device__(Key i) { return 2 * i; }));
  auto const new_keys = cuda::counting_iterator<Key>(static_cast<Key>(capacity));

  // (k, k): entries with an odd key carry an odd, i.e., stale payload
  auto const old_pairs = cuda::make_transform_iterator(
    cuda::counting_iterator<Key>(0),
    cuda::proclaim_return_type<cuco::pair<Key, Value>>(
      [] __device__(Key k) { return cuco::pair<Key, Value>{k, static_cast<Value>(k)}; }));
  // (k, 2k): always fresh
  auto const to_fresh_pair = cuda::proclaim_return_type<cuco::pair<Key, Value>>(
    [] __device__(Key k) { return cuco::pair<Key, Value>{k, static_cast<Value>(2 * k)}; });
  auto const fresh_odd_pairs = cuda::make_transform_iterator(odd_keys, to_fresh_pair);
  auto const new_pairs       = cuda::make_transform_iterator(new_keys, to_fresh_pair);

  auto const values_match = [&](auto keys_first, std::size_t n, Value factor) {
    thrust::device_vector<Value> found(n);
    map.find(keys_first, keys_first + n, found.begin());
    return cuco::test::equal(
      found.begin(), found.end(), keys_first, payload_is_multiple_of_key<Key, Value>{factor});
  };

  // Fill every slot. The predicate approves no slot, so this is a plain insertion.
  REQUIRE(insert(old_pairs, capacity, false) == capacity);
  REQUIRE(map.size() == capacity);

  SECTION("Stale entries are replaced by entries with the same key")
  {
    // An approved slot holding the same key is not a duplicate
    REQUIRE(insert(fresh_odd_pairs, num_stale, true) == num_stale);
    REQUIRE(map.size() == capacity);
    REQUIRE(values_match(odd_keys, num_stale, 2));
    REQUIRE(values_match(even_keys, num_fresh, 1));

    // Fresh entries are duplicates
    REQUIRE(insert(fresh_odd_pairs, num_stale, true) == 0);
  }

  SECTION("Stale entries are replaced by entries with new keys")
  {
    REQUIRE(insert(new_pairs, num_stale, true) == num_stale);
    REQUIRE(map.size() == capacity);
    REQUIRE(map.count(odd_keys, odd_keys + num_stale) == 0);
    REQUIRE(values_match(even_keys, num_fresh, 1));
    REQUIRE(values_match(new_keys, num_stale, 2));

    // No stale slot is left, so a further insertion fails
    num_inserted->store(0);
    insert_overwrite_braced<<<1, CGSize>>>(
      map.ref(cuco::insert), static_cast<Key>(capacity + num_stale), pred(true), num_inserted);
    CUCO_CUDA_TRY(cudaDeviceSynchronize());
    REQUIRE(num_inserted->load() == 0);
    REQUIRE(map.size() == capacity);
  }

  SECTION("Erased slots are reused without calling the predicate on them")
  {
    map.erase(odd_keys, odd_keys + num_stale);
    REQUIRE(map.size() == num_fresh);

    REQUIRE(insert(new_pairs, num_stale, true) == num_stale);
    REQUIRE(map.size() == capacity);
    REQUIRE(values_match(even_keys, num_fresh, 1));
    REQUIRE(values_match(new_keys, num_stale, 2));
  }

  SECTION("The brace-initializer overloads overwrite approved slots")
  {
    num_inserted->store(0);
    insert_overwrite_braced<<<1, CGSize>>>(map.ref(cuco::insert), Key{1}, pred(true), num_inserted);
    CUCO_CUDA_TRY(cudaDeviceSynchronize());
    REQUIRE(num_inserted->load() == 1);
    REQUIRE(values_match(odd_keys, 1, 2));
  }

  REQUIRE(sentinel_calls->load() == 0);

  CUCO_CUDA_TRY(cudaFreeHost(counters));
}
