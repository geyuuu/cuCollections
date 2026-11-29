/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <test_utils.hpp>

#include <cuco/detail/__config>
#include <cuco/detail/utility/cuda.hpp>
#include <cuco/static_multimap.cuh>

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

// Sets the payload of every entry with the given keys to twice the key, i.e., makes it fresh
template <class Ref, class InputIt>
CUCO_KERNEL void refresh_payloads(Ref ref, InputIt first, std::size_t n)
{
  constexpr auto cg_size = Ref::cg_size;
  auto const loop_stride = cuco::detail::grid_stride() / cg_size;
  auto idx               = cuco::detail::global_thread_id() / cg_size;

  auto const refresh = [] __device__(auto it) {
    using mapped_type = cuda::std::remove_cvref_t<decltype(it->second)>;
    it->second        = static_cast<mapped_type>(2 * it->first);
  };

  while (idx < n) {
    if constexpr (cg_size == 1) {
      ref.for_each_mutable(*(first + idx), refresh);
    } else {
      auto const tile =
        cuco::test::cg::tiled_partition<cg_size>(cuco::test::cg::this_thread_block());
      ref.for_each_mutable(tile, *(first + idx), refresh);
    }
    idx += loop_stride;
  }
}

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
  "static_multimap insert with slot overwrite",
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
  using probe = std::conditional_t<Probe == cuco::test::probe_sequence::linear_probing,
                                   cuco::linear_probing<CGSize, cuco::default_hash_function<Key>>,
                                   cuco::double_hashing<CGSize, cuco::default_hash_function<Key>>>;

  constexpr Key empty_key{-1};
  constexpr Key erased_key{-2};

  auto map = cuco::static_multimap{std::size_t{10'000},
                                   cuco::empty_key<Key>{empty_key},
                                   cuco::empty_value<Value>{-1},
                                   cuco::erased_key<Key>{erased_key},
                                   {},
                                   probe{},
                                   {},
                                   cuco::storage<2>{}};

  auto const capacity  = static_cast<std::size_t>(map.capacity());
  auto const num_stale = capacity / 2;  // number of odd keys in [0, capacity)
  auto const num_fresh = capacity - num_stale;

  counter_type* counters;
  CUCO_CUDA_TRY(cudaMallocHost(&counters, 2 * sizeof(counter_type)));
  auto* const num_inserted   = new (counters) counter_type{0};
  auto* const sentinel_calls = new (counters + 1) counter_type{0};

  auto const insert = [&](auto first, std::size_t n, bool approve_odd) {
    num_inserted->store(0);
    insert_overwrite<<<cuco::detail::grid_size(n, CGSize), cuco::detail::default_block_size()>>>(
      map.ref(cuco::insert),
      first,
      n,
      odd_payload_is_stale<Key>{approve_odd, empty_key, erased_key, sentinel_calls},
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
  auto const new_keys = cuda::counting_iterator<Key>(static_cast<Key>(capacity));

  // (k, k): entries with an odd key carry an odd, i.e., stale payload
  auto const old_pairs = cuda::make_transform_iterator(
    old_keys, cuda::proclaim_return_type<cuco::pair<Key, Value>>([] __device__(Key k) {
      return cuco::pair<Key, Value>{k, static_cast<Value>(k)};
    }));
  // (k, 2k): always fresh
  auto const new_pairs = cuda::make_transform_iterator(
    new_keys, cuda::proclaim_return_type<cuco::pair<Key, Value>>([] __device__(Key k) {
      return cuco::pair<Key, Value>{k, static_cast<Value>(2 * k)};
    }));

  // Fill every slot. The predicate approves no slot, so this is a plain insertion.
  REQUIRE(insert(old_pairs, capacity, false) == capacity);
  REQUIRE(map.size() == capacity);

  SECTION("Inserting into a full table reuses exactly the stale slots")
  {
    REQUIRE(insert(new_pairs, num_stale, true) == num_stale);
    REQUIRE(map.size() == capacity);

    REQUIRE(map.count(odd_keys, odd_keys + num_stale) == 0);
    REQUIRE(map.count(even_keys, even_keys + num_fresh) == num_fresh);
    REQUIRE(map.count(new_keys, new_keys + num_stale) == num_stale);

    thrust::device_vector<Value> found(num_stale);
    map.find(new_keys, new_keys + num_stale, found.begin());
    REQUIRE(cuco::test::equal(found.begin(),
                              found.end(),
                              new_keys,
                              cuda::proclaim_return_type<bool>([] __device__(Value v, Key k) {
                                return v == static_cast<Value>(2 * k);
                              })));

    // No stale slot is left, so a further insertion fails and leaves fresh entries untouched
    auto const extra_key = new_keys + num_stale;
    REQUIRE(insert(new_pairs + num_stale, 1, true) == 0);
    REQUIRE(map.count(extra_key, extra_key + 1) == 0);
    REQUIRE(map.count(even_keys, even_keys + num_fresh) == num_fresh);
  }

  SECTION("Inserting without approved slots fails on a full table")
  {
    REQUIRE(insert(new_pairs, num_stale, false) == 0);
    REQUIRE(map.count(odd_keys, odd_keys + num_stale) == num_stale);
  }

  SECTION("Erased slots are reused without calling the predicate on them")
  {
    map.erase(odd_keys, odd_keys + num_stale);
    REQUIRE(map.size() == num_fresh);

    REQUIRE(insert(new_pairs, num_stale, true) == num_stale);
    REQUIRE(map.size() == capacity);
    REQUIRE(map.count(odd_keys, odd_keys + num_stale) == 0);
    REQUIRE(map.count(even_keys, even_keys + num_fresh) == num_fresh);
    REQUIRE(map.count(new_keys, new_keys + num_stale) == num_stale);

    // Entries written into reused slots can be erased again
    map.erase(new_keys, new_keys + num_stale);
    REQUIRE(map.size() == num_fresh);
  }

  SECTION("Payloads refreshed in place by for_each_mutable are not overwritten")
  {
    // Refresh the first half of the stale entries, which leaves `num_stale - num_refreshed` of
    // them stale
    auto const num_refreshed = num_stale / 2;
    refresh_payloads<<<cuco::detail::grid_size(num_refreshed, CGSize),
                       cuco::detail::default_block_size()>>>(
      map.ref(cuco::for_each_mutable), odd_keys, num_refreshed);
    CUCO_CUDA_TRY(cudaDeviceSynchronize());

    // On a full table, every insertion succeeds until the remaining stale slots are used up
    REQUIRE(insert(new_pairs, num_stale, true) == num_stale - num_refreshed);
    REQUIRE(map.size() == capacity);

    auto const stale_keys = odd_keys + num_refreshed;
    REQUIRE(map.count(odd_keys, odd_keys + num_refreshed) == num_refreshed);
    REQUIRE(map.count(stale_keys, stale_keys + (num_stale - num_refreshed)) == 0);
    REQUIRE(map.count(even_keys, even_keys + num_fresh) == num_fresh);
    REQUIRE(map.count(new_keys, new_keys + num_stale) == num_stale - num_refreshed);
  }

  REQUIRE(sentinel_calls->load() == 0);

  CUCO_CUDA_TRY(cudaFreeHost(counters));
}
