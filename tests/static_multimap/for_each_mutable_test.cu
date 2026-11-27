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

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <catch2/catch_template_test_macros.hpp>

#include <cstddef>

// Atomically increments the payload of the slot pointed to by `it`. A CAS loop is used so that the
// same code works for every tested payload type, including 128-bit integers.
template <class Iterator>
__device__ void atomic_increment_payload(Iterator it)
{
  using mapped_type = cuda::std::remove_cvref_t<decltype(it->second)>;
  cuda::atomic_ref<mapped_type, cuda::thread_scope_device> payload_ref{it->second};
  auto expected = payload_ref.load(cuda::memory_order_relaxed);
  while (not payload_ref.compare_exchange_weak(expected,
                                               static_cast<mapped_type>(expected + 1),
                                               cuda::memory_order_relaxed,
                                               cuda::memory_order_relaxed)) {}
}

// Every thread (or tile) probes key `idx % num_unique_keys`, so each unique key is probed
// `n / num_unique_keys` times concurrently.
template <class Ref, class AtomicErrorCounter>
CUCO_KERNEL void for_each_mutable_scalar(Ref ref,
                                         std::size_t n,
                                         std::size_t num_unique_keys,
                                         std::size_t multiplicity,
                                         AtomicErrorCounter* error_counter)
{
  static_assert(Ref::cg_size == 1, "Scalar test must have cg_size==1");
  using key_type         = typename Ref::key_type;
  auto const loop_stride = cuco::detail::grid_stride();
  auto idx               = cuco::detail::global_thread_id();

  while (idx < n) {
    auto const key      = static_cast<key_type>(idx % num_unique_keys);
    std::size_t matches = 0;
    ref.for_each_mutable(key, [&] __device__(auto it) {
      if (ref.key_eq()(key, it->first)) { ++matches; }
      atomic_increment_payload(it);
    });
    if (matches != multiplicity) { error_counter->fetch_add(1, cuda::memory_order_relaxed); }
    idx += loop_stride;
  }
}

template <bool Synced, class Ref, class AtomicErrorCounter>
CUCO_KERNEL void for_each_mutable_cooperative(Ref ref,
                                              std::size_t n,
                                              std::size_t num_unique_keys,
                                              std::size_t multiplicity,
                                              AtomicErrorCounter* error_counter)
{
  using key_type         = typename Ref::key_type;
  auto const loop_stride = cuco::detail::grid_stride() / Ref::cg_size;
  auto idx               = cuco::detail::global_thread_id() / Ref::cg_size;

  while (idx < n) {
    auto const tile =
      cooperative_groups::tiled_partition<Ref::cg_size, cooperative_groups::thread_block>(
        cooperative_groups::this_thread_block());
    auto const key             = static_cast<key_type>(idx % num_unique_keys);
    std::size_t thread_matches = 0;
    auto callback              = [&] __device__(auto it) {
      if (ref.key_eq()(key, it->first)) { ++thread_matches; }
      atomic_increment_payload(it);
    };
    if constexpr (Synced) {
      ref.for_each_mutable(tile, key, callback, [] __device__(auto group) { group.sync(); });
    } else {
      ref.for_each_mutable(tile, key, callback);
    }
    auto const tile_matches =
      cooperative_groups::reduce(tile, thread_matches, cooperative_groups::plus<std::size_t>());
    if (tile_matches != multiplicity and tile.thread_rank() == 0) {
      error_counter->fetch_add(1, cuda::memory_order_relaxed);
    }
    idx += loop_stride;
  }
}

// Checks that every payload `v` of key `k` satisfies `v - increment == i` for some insertion index
// `i` with `i % num_unique_keys == k`, i.e., every element was updated exactly `increment` times.
template <class Ref, class InputIt, class AtomicErrorCounter>
CUCO_KERNEL void check_payloads(Ref ref,
                                InputIt first,
                                std::size_t num_unique_keys,
                                std::size_t num_keys,
                                std::size_t multiplicity,
                                std::size_t increment,
                                AtomicErrorCounter* error_counter)
{
  using key_type         = typename Ref::key_type;
  auto const loop_stride = cuco::detail::grid_stride() / Ref::cg_size;
  auto idx               = cuco::detail::global_thread_id() / Ref::cg_size;

  while (idx < num_unique_keys) {
    auto const tile =
      cooperative_groups::tiled_partition<Ref::cg_size, cooperative_groups::thread_block>(
        cooperative_groups::this_thread_block());
    auto const& key            = *(first + idx);
    std::size_t thread_matches = 0;
    ref.for_each(tile, key, [&] __device__(auto const slot) {
      auto const [slot_key, slot_value] = slot;
      auto const original               = slot_value - static_cast<key_type>(increment);
      if (ref.key_eq()(key, slot_key) and original >= 0 and
          original < static_cast<key_type>(num_keys) and
          original % static_cast<key_type>(num_unique_keys) == key) {
        ++thread_matches;
      }
    });
    auto const tile_matches =
      cooperative_groups::reduce(tile, thread_matches, cooperative_groups::plus<std::size_t>());
    if (tile_matches != multiplicity and tile.thread_rank() == 0) {
      error_counter->fetch_add(1, cuda::memory_order_relaxed);
    }
    idx += loop_stride;
  }
}

TEMPLATE_TEST_CASE_SIG(
  "static_multimap for_each_mutable tests",
  "",
  ((typename Key, cuco::test::probe_sequence Probe, int CGSize), Key, Probe, CGSize),
  (int32_t, cuco::test::probe_sequence::double_hashing, 1),
  (int32_t, cuco::test::probe_sequence::double_hashing, 2),
  (int64_t, cuco::test::probe_sequence::double_hashing, 1),
  (int64_t, cuco::test::probe_sequence::double_hashing, 2),
  (int32_t, cuco::test::probe_sequence::linear_probing, 1),
  (int32_t, cuco::test::probe_sequence::linear_probing, 2),
  (int64_t, cuco::test::probe_sequence::linear_probing, 1),
  (int64_t, cuco::test::probe_sequence::linear_probing, 2)
#if defined(CUCO_HAS_128BIT_ATOMICS)
    ,
  (__int128_t, cuco::test::probe_sequence::double_hashing, 1),
  (__int128_t, cuco::test::probe_sequence::double_hashing, 2),
  (__int128_t, cuco::test::probe_sequence::linear_probing, 1),
  (__int128_t, cuco::test::probe_sequence::linear_probing, 2)
#endif
)
{
  constexpr std::size_t num_unique_keys{400};
  constexpr std::size_t key_multiplicity{5};
  constexpr std::size_t num_keys{num_unique_keys * key_multiplicity};
  // Number of concurrent probes per unique key in each mutation pass
  constexpr std::size_t probes_per_key{3};
  constexpr std::size_t num_probes{num_unique_keys * probes_per_key};

  using probe = std::conditional_t<Probe == cuco::test::probe_sequence::linear_probing,
                                   cuco::linear_probing<CGSize, cuco::default_hash_function<Key>>,
                                   cuco::double_hashing<CGSize, cuco::default_hash_function<Key>>>;

  auto map = cuco::static_multimap{num_keys,
                                   cuco::empty_key<Key>{-1},
                                   cuco::empty_value<Key>{-1},
                                   {},
                                   probe{},
                                   {},
                                   cuco::storage<2>{}};

  // Inserts {i % num_unique_keys, i} so that every element has a distinct payload
  auto const pairs_begin = cuda::make_transform_iterator(
    cuda::counting_iterator<std::size_t>(0),
    cuda::proclaim_return_type<cuco::pair<Key, Key>>([] __device__(std::size_t i) {
      return cuco::pair<Key, Key>{static_cast<Key>(i % num_unique_keys), static_cast<Key>(i)};
    }));

  map.insert(pairs_begin, pairs_begin + num_keys);

  using error_counter_type = cuda::atomic<std::size_t, cuda::thread_scope_system>;
  error_counter_type* error_counter;
  CUCO_CUDA_TRY(cudaMallocHost(&error_counter, sizeof(error_counter_type)));
  new (error_counter) error_counter_type{0};

  auto const block_size        = cuco::detail::default_block_size();
  auto const probe_grid_size   = cuco::detail::grid_size(num_probes, CGSize);
  auto const check_grid_size   = cuco::detail::grid_size(num_unique_keys, CGSize);
  auto const unique_keys_begin = cuda::counting_iterator<Key>(0);
  std::size_t increment        = 0;

  auto const check = [&]() {
    check_payloads<<<check_grid_size, block_size>>>(map.ref(cuco::for_each),
                                                    unique_keys_begin,
                                                    num_unique_keys,
                                                    num_keys,
                                                    key_multiplicity,
                                                    increment,
                                                    error_counter);
    CUCO_CUDA_TRY(cudaDeviceSynchronize());
    REQUIRE(error_counter->load() == 0);
  };

  SECTION("Scalar for_each_mutable updates every match in place")
  {
    if constexpr (CGSize == 1) {
      for_each_mutable_scalar<<<probe_grid_size, block_size>>>(map.ref(cuco::for_each_mutable),
                                                               num_probes,
                                                               num_unique_keys,
                                                               key_multiplicity,
                                                               error_counter);
      CUCO_CUDA_TRY(cudaDeviceSynchronize());
      REQUIRE(error_counter->load() == 0);
      increment += probes_per_key;
      check();
    }
  }

  SECTION("CG for_each_mutable updates every match in place")
  {
    for_each_mutable_cooperative<false>
      <<<probe_grid_size, block_size>>>(map.ref(cuco::for_each_mutable),
                                        num_probes,
                                        num_unique_keys,
                                        key_multiplicity,
                                        error_counter);
    CUCO_CUDA_TRY(cudaDeviceSynchronize());
    REQUIRE(error_counter->load() == 0);
    increment += probes_per_key;
    check();
  }

  SECTION("Synchronized CG for_each_mutable updates every match in place")
  {
    for_each_mutable_cooperative<true>
      <<<probe_grid_size, block_size>>>(map.ref(cuco::for_each_mutable),
                                        num_probes,
                                        num_unique_keys,
                                        key_multiplicity,
                                        error_counter);
    CUCO_CUDA_TRY(cudaDeviceSynchronize());
    REQUIRE(error_counter->load() == 0);
    increment += probes_per_key;
    check();
  }

  CUCO_CUDA_TRY(cudaFreeHost(error_counter));
}
