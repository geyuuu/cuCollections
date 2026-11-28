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
#include <cooperative_groups/reduce.h>

#include <catch2/catch_template_test_macros.hpp>

#include <cstddef>

using size_type = std::size_t;

// Every thread erases key `idx % num_erase_keys`, i.e., each key is erased by
// `n / num_erase_keys` threads concurrently.
template <class Ref, class AtomicCounter>
CUCO_KERNEL void erase_scalar(Ref ref,
                              size_type n,
                              size_type num_erase_keys,
                              AtomicCounter* num_erased)
{
  static_assert(Ref::cg_size == 1, "Scalar test must have cg_size==1");
  using key_type         = typename Ref::key_type;
  auto const loop_stride = cuco::detail::grid_stride();
  auto idx               = cuco::detail::global_thread_id();

  while (idx < n) {
    auto const key = static_cast<key_type>(idx % num_erase_keys);
    num_erased->fetch_add(ref.erase(key), cuda::memory_order_relaxed);
    idx += loop_stride;
  }
}

template <class Ref, class AtomicCounter>
CUCO_KERNEL void erase_cooperative(Ref ref,
                                   size_type n,
                                   size_type num_erase_keys,
                                   AtomicCounter* num_erased)
{
  using key_type         = typename Ref::key_type;
  auto const loop_stride = cuco::detail::grid_stride() / Ref::cg_size;
  auto idx               = cuco::detail::global_thread_id() / Ref::cg_size;

  while (idx < n) {
    auto const tile =
      cooperative_groups::tiled_partition<Ref::cg_size, cooperative_groups::thread_block>(
        cooperative_groups::this_thread_block());
    auto const key = static_cast<key_type>(idx % num_erase_keys);
    // Every thread returns the number of elements it erased
    auto const thread_erased = static_cast<size_type>(ref.erase(tile, key));
    auto const tile_erased =
      cooperative_groups::reduce(tile, thread_erased, cooperative_groups::plus<size_type>());
    if (tile.thread_rank() == 0) { num_erased->fetch_add(tile_erased, cuda::memory_order_relaxed); }
    idx += loop_stride;
  }
}

TEMPLATE_TEST_CASE_SIG(
  "static_multimap erase tests",
  "",
  ((typename Key, typename Value, cuco::test::probe_sequence Probe, int CGSize),
   Key,
   Value,
   Probe,
   CGSize),
  (int32_t, int32_t, cuco::test::probe_sequence::double_hashing, 1),
  (int32_t, int32_t, cuco::test::probe_sequence::double_hashing, 2),
  (int64_t, int64_t, cuco::test::probe_sequence::double_hashing, 1),
  (int64_t, int64_t, cuco::test::probe_sequence::double_hashing, 2),
  (int32_t, int64_t, cuco::test::probe_sequence::linear_probing, 1),
  (int32_t, int64_t, cuco::test::probe_sequence::linear_probing, 2),
  (int64_t, int32_t, cuco::test::probe_sequence::linear_probing, 1),
  (int64_t, int32_t, cuco::test::probe_sequence::linear_probing, 2)
#if defined(CUCO_HAS_128BIT_ATOMICS)
    ,
  (__int128_t, __int128_t, cuco::test::probe_sequence::double_hashing, 1),
  (__int128_t, __int128_t, cuco::test::probe_sequence::linear_probing, 2),
  (__int128_t, int64_t, cuco::test::probe_sequence::double_hashing, 2)
#endif
)
{
  constexpr size_type num_unique_keys{10'000};
  constexpr size_type multiplicity{4};
  constexpr size_type num_pairs{num_unique_keys * multiplicity};
  // The first half of the unique keys gets erased
  constexpr size_type num_erase_keys{num_unique_keys / 2};
  constexpr size_type num_erased_pairs{num_erase_keys * multiplicity};

  using probe = std::conditional_t<Probe == cuco::test::probe_sequence::linear_probing,
                                   cuco::linear_probing<CGSize, cuco::default_hash_function<Key>>,
                                   cuco::double_hashing<CGSize, cuco::default_hash_function<Key>>>;

  auto map = cuco::static_multimap<Key,
                                   Value,
                                   cuco::extent<size_type>,
                                   cuda::thread_scope_device,
                                   cuda::std::equal_to<Key>,
                                   probe,
                                   cuco::cuda_allocator<cuda::std::byte>,
                                   cuco::storage<2>>{num_pairs * 2,
                                                     cuco::empty_key<Key>{-1},
                                                     cuco::empty_value<Value>{-1},
                                                     cuco::erased_key<Key>{-2}};

  // {i % num_unique_keys, i}: every unique key has `multiplicity` distinct values
  auto const pairs_begin = cuda::make_transform_iterator(
    cuda::counting_iterator<size_type>(0),
    cuda::proclaim_return_type<cuco::pair<Key, Value>>([] __device__(size_type i) {
      return cuco::pair<Key, Value>{static_cast<Key>(i % num_unique_keys), static_cast<Value>(i)};
    }));
  // Same as `pairs_begin` but restricted to the erased keys
  auto const erased_pairs_begin = cuda::make_transform_iterator(
    cuda::counting_iterator<size_type>(0),
    cuda::proclaim_return_type<cuco::pair<Key, Value>>([] __device__(size_type i) {
      auto const key = i % num_erase_keys;
      return cuco::pair<Key, Value>{
        static_cast<Key>(key), static_cast<Value>((i / num_erase_keys) * num_unique_keys + key)};
    }));

  auto const keys_begin = cuda::counting_iterator<Key>(0);
  thrust::device_vector<bool> d_contained(num_unique_keys);

  auto const check_first_half_erased = [&]() {
    REQUIRE(map.size() == num_pairs - num_erased_pairs);
    REQUIRE(map.count(keys_begin, keys_begin + num_unique_keys) == num_pairs - num_erased_pairs);
    map.contains(keys_begin, keys_begin + num_unique_keys, d_contained.begin());
    REQUIRE(cuco::test::none_of(
      d_contained.begin(), d_contained.begin() + num_erase_keys, cuda::std::identity{}));
    REQUIRE(cuco::test::all_of(
      d_contained.begin() + num_erase_keys, d_contained.end(), cuda::std::identity{}));
  };

  map.insert(pairs_begin, pairs_begin + num_pairs);
  REQUIRE(map.size() == num_pairs);

  SECTION("Host bulk erase removes all matches of every key")
  {
    // Every key to erase appears twice in the input
    auto const duplicate_keys_begin = cuda::make_transform_iterator(
      cuda::counting_iterator<size_type>(0), cuda::proclaim_return_type<Key>([] __device__(auto i) {
        return static_cast<Key>(i % num_erase_keys);
      }));
    map.erase(duplicate_keys_begin, duplicate_keys_begin + 2 * num_erase_keys);
    check_first_half_erased();

    // Erasing keys that are no longer (or never were) present has no effect
    map.erase(keys_begin, keys_begin + num_erase_keys);
    map.erase(keys_begin + num_unique_keys, keys_begin + 2 * num_unique_keys);
    check_first_half_erased();

    // Erased slots can be reused by subsequent insertions
    map.insert(erased_pairs_begin, erased_pairs_begin + num_erased_pairs);
    REQUIRE(map.size() == num_pairs);
    REQUIRE(map.count(keys_begin, keys_begin + num_unique_keys) == num_pairs);

    map.erase(keys_begin, keys_begin + num_unique_keys);
    REQUIRE(map.size() == 0);
    REQUIRE(map.count(keys_begin, keys_begin + num_unique_keys) == 0);
  }

  using counter_type = cuda::atomic<size_type, cuda::thread_scope_system>;
  counter_type* num_erased;
  CUCO_CUDA_TRY(cudaMallocHost(&num_erased, sizeof(counter_type)));
  new (num_erased) counter_type{0};

  // Two threads (or tiles) erase every key concurrently
  constexpr size_type num_erase_calls{num_erase_keys * 2};
  auto const block_size = cuco::detail::default_block_size();
  auto const grid_size  = cuco::detail::grid_size(num_erase_calls, CGSize);

  SECTION("Scalar device erase removes every match exactly once")
  {
    if constexpr (CGSize == 1) {
      erase_scalar<<<grid_size, block_size>>>(
        map.ref(cuco::erase), num_erase_calls, num_erase_keys, num_erased);
      CUCO_CUDA_TRY(cudaDeviceSynchronize());
      REQUIRE(num_erased->load() == num_erased_pairs);
      check_first_half_erased();
    }
  }

  SECTION("CG device erase removes every match exactly once")
  {
    erase_cooperative<<<grid_size, block_size>>>(
      map.ref(cuco::erase), num_erase_calls, num_erase_keys, num_erased);
    CUCO_CUDA_TRY(cudaDeviceSynchronize());
    REQUIRE(num_erased->load() == num_erased_pairs);
    check_first_half_erased();

    // Erased slots can be reused by subsequent insertions
    map.insert(erased_pairs_begin, erased_pairs_begin + num_erased_pairs);
    REQUIRE(map.size() == num_pairs);
    REQUIRE(map.count(keys_begin, keys_begin + num_unique_keys) == num_pairs);
  }

  CUCO_CUDA_TRY(cudaFreeHost(num_erased));
}
