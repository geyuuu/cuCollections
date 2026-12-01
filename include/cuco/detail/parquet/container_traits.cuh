/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuco/parquet_types.hpp>
#include <cuco/static_map.cuh>
#include <cuco/static_multimap.cuh>
#include <cuco/static_multiset.cuh>
#include <cuco/static_set.cuh>
#include <cuco/types.cuh>

#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>

namespace cuco::io::detail {

/**
 * @brief Describes how a cuco open-addressing container is persisted and re-created.
 *
 * Specialized for `static_set`, `static_multiset`, `static_map` and `static_multimap`.
 */
template <typename Container>
struct container_traits {
  static constexpr bool supported = false;
};

/// Shared implementation of the key-only containers
template <template <class, class, cuda::thread_scope, class, class, class, class> class Tmpl,
          class Key,
          class Extent,
          cuda::thread_scope Scope,
          class KeyEqual,
          class ProbingScheme,
          class Allocator,
          class Storage>
struct key_only_traits {
  using container_type = Tmpl<Key, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>;
  using key_type       = Key;
  using mapped_type    = void;

  static constexpr bool supported   = true;
  static constexpr bool has_payload = false;

  /// Creates an empty container configured from the file metadata
  static container_type make(std::size_t capacity,
                             parquet_file_info const& info,
                             cuda::stream_ref stream)
  {
    auto const ext = Extent(static_cast<typename Extent::value_type>(capacity));
    auto const ek  = cuco::empty_key<Key>{info.empty_key_sentinel<Key>()};
    if (info.has_erased_key()) {
      return container_type{ext,
                            ek,
                            cuco::erased_key<Key>{info.erased_key_sentinel<Key>()},
                            KeyEqual{},
                            ProbingScheme{},
                            cuda_thread_scope<Scope>{},
                            Storage{},
                            Allocator{},
                            stream};
    }
    return container_type{ext,
                          ek,
                          KeyEqual{},
                          ProbingScheme{},
                          cuda_thread_scope<Scope>{},
                          Storage{},
                          Allocator{},
                          stream};
  }
};

/// Shared implementation of the key/payload containers
template <template <class, class, class, cuda::thread_scope, class, class, class, class> class Tmpl,
          class Key,
          class T,
          class Extent,
          cuda::thread_scope Scope,
          class KeyEqual,
          class ProbingScheme,
          class Allocator,
          class Storage>
struct key_value_traits {
  using container_type = Tmpl<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>;
  using key_type       = Key;
  using mapped_type    = T;

  static constexpr bool supported   = true;
  static constexpr bool has_payload = true;

  /// Creates an empty container configured from the file metadata
  static container_type make(std::size_t capacity,
                             parquet_file_info const& info,
                             cuda::stream_ref stream)
  {
    auto const ext = Extent(static_cast<typename Extent::value_type>(capacity));
    auto const ek  = cuco::empty_key<Key>{info.empty_key_sentinel<Key>()};
    auto const ev  = cuco::empty_value<T>{info.empty_value_sentinel<T>()};
    if (info.has_erased_key()) {
      return container_type{ext,
                            ek,
                            ev,
                            cuco::erased_key<Key>{info.erased_key_sentinel<Key>()},
                            KeyEqual{},
                            ProbingScheme{},
                            cuda_thread_scope<Scope>{},
                            Storage{},
                            Allocator{},
                            stream};
    }
    return container_type{ext,
                          ek,
                          ev,
                          KeyEqual{},
                          ProbingScheme{},
                          cuda_thread_scope<Scope>{},
                          Storage{},
                          Allocator{},
                          stream};
  }
};

template <class Key,
          class Extent,
          cuda::thread_scope Scope,
          class KeyEqual,
          class ProbingScheme,
          class Allocator,
          class Storage>
struct container_traits<
  cuco::static_set<Key, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>>
  : key_only_traits<cuco::static_set,
                    Key,
                    Extent,
                    Scope,
                    KeyEqual,
                    ProbingScheme,
                    Allocator,
                    Storage> {
  static constexpr char const* name = "static_set";  ///< Container kind
};

template <class Key,
          class Extent,
          cuda::thread_scope Scope,
          class KeyEqual,
          class ProbingScheme,
          class Allocator,
          class Storage>
struct container_traits<
  cuco::static_multiset<Key, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>>
  : key_only_traits<cuco::static_multiset,
                    Key,
                    Extent,
                    Scope,
                    KeyEqual,
                    ProbingScheme,
                    Allocator,
                    Storage> {
  static constexpr char const* name = "static_multiset";  ///< Container kind
};

template <class Key,
          class T,
          class Extent,
          cuda::thread_scope Scope,
          class KeyEqual,
          class ProbingScheme,
          class Allocator,
          class Storage>
struct container_traits<
  cuco::static_map<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>>
  : key_value_traits<cuco::static_map,
                     Key,
                     T,
                     Extent,
                     Scope,
                     KeyEqual,
                     ProbingScheme,
                     Allocator,
                     Storage> {
  static constexpr char const* name = "static_map";  ///< Container kind
};

template <class Key,
          class T,
          class Extent,
          cuda::thread_scope Scope,
          class KeyEqual,
          class ProbingScheme,
          class Allocator,
          class Storage>
struct container_traits<
  cuco::static_multimap<Key, T, Extent, Scope, KeyEqual, ProbingScheme, Allocator, Storage>>
  : key_value_traits<cuco::static_multimap,
                     Key,
                     T,
                     Extent,
                     Scope,
                     KeyEqual,
                     ProbingScheme,
                     Allocator,
                     Storage> {
  static constexpr char const* name = "static_multimap";  ///< Container kind
};

}  // namespace cuco::io::detail
