/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file large_scale_stress.cu
 * @brief Large scale (GB) correctness and peak memory check of the Parquet persistence.
 *
 * Usage: PARQUET_STRESS <map64|set_huge|pixel> <num_entries> [file_dir] [batch_rows] [chunk_rows]
 *
 * For every scenario the container is built, checksummed and written; then it is freed and
 * restored (1) exactly and (2) by reinsertion into a container sized for an 80% load factor
 * (and (3) again with smaller read batches). Every restore is checked against the slot checksum
 * (exact restore only), by looking up every live key and checking its payload, and by checking
 * that erased keys are absent. Peak device memory is measured with the high watermark of the
 * device's default memory pool, which cuco, the persistence layer and libcudf (through
 * `cuco::io::set_memory_pool`) all allocate from. Never holds two full containers at once.
 */

#include "parquet_test_utils.hpp"

#include <cuco/parquet.cuh>
#include <cuco/parquet_fields.hpp>
#include <cuco/static_map.cuh>
#include <cuco/static_set.cuh>

#include <cuda/iterator>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/transform_reduce.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>

namespace stress {

struct pixel {
  pixel() = default;
  __host__ __device__ constexpr pixel(cuco::test::rgb24 c,
                                      std::uint8_t a,
                                      std::uint16_t d,
                                      std::uint16_t e)
    : color{c}, alpha{a}, depth{d}, extra{e}
  {
  }
  __host__ __device__ friend bool operator==(pixel const& l, pixel const& r)
  {
    return l.color == r.color and l.alpha == r.alpha and l.depth == r.depth and l.extra == r.extra;
  }
  __host__ __device__ friend bool operator!=(pixel const& l, pixel const& r) { return not(l == r); }
  cuco::test::rgb24 color;
  std::uint8_t alpha;
  std::uint16_t depth;
  std::uint16_t extra;
};

__host__ __device__ inline std::uint64_t mix(std::uint64_t x)
{
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

/// Up to 16 bytes of an object as two words (padding is never part of the hashed types)
template <typename T>
__host__ __device__ void words_of(T const& v, std::uint64_t (&w)[2])
{
  static_assert(sizeof(T) <= 16);
  w[0] = w[1] = 0;
  memcpy(w, &v, sizeof(T));
}

/// Element generators: unique keys, never equal to the all-ones / all-ones-but-one sentinels
struct gen_map64 {
  using key_type    = std::int64_t;
  using mapped_type = std::int64_t;
  __host__ __device__ key_type key(std::int64_t i) const
  {
    return static_cast<std::int64_t>((static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ull) >> 1);
  }
  __host__ __device__ mapped_type value(std::int64_t i) const
  {
    return static_cast<std::int64_t>(
      ((static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ull) >> 20) & 0xfffff);
  }
};
struct gen_pixel {
  using key_type    = std::uint64_t;
  using mapped_type = pixel;
  __host__ __device__ key_type key(std::int64_t i) const
  {
    return (static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ull) >> 1;
  }
  __host__ __device__ mapped_type value(std::int64_t i) const
  {
    auto const h = static_cast<std::uint64_t>(i) * 0xD6E8FEB86659FD93ull;
    return pixel{cuco::test::make_element<cuco::test::rgb24>(i & 0xffffff),
                 static_cast<std::uint8_t>(i * 3),
                 static_cast<std::uint16_t>(i * 5),
                 static_cast<std::uint16_t>(h >> 48)};
  }
};

template <typename Gen, bool HasPayload>
struct element_op {
  Gen gen;
  __host__ __device__ auto operator()(std::int64_t i) const
  {
    if constexpr (HasPayload) {
      return cuco::pair<typename Gen::key_type, typename Gen::mapped_type>{gen.key(i),
                                                                           gen.value(i)};
    } else {
      return gen.key(i);
    }
  }
};
template <typename Gen>
struct key_op {
  Gen gen;
  __host__ __device__ typename Gen::key_type operator()(std::int64_t i) const { return gen.key(i); }
};

/// Order dependent checksum of every slot (key and payload bits)
template <bool HasPayload, typename Slot>
struct slot_hash {
  Slot const* slots;
  __host__ __device__ std::uint64_t operator()(std::int64_t i) const
  {
    std::uint64_t k[2];
    std::uint64_t v[2] = {0, 0};
    if constexpr (HasPayload) {
      words_of(slots[i].first, k);
      words_of(slots[i].second, v);
    } else {
      words_of(slots[i], k);
    }
    return mix(static_cast<std::uint64_t>(i) ^ mix(k[0] ^ mix(k[1] ^ mix(v[0] ^ mix(v[1])))));
  }
};

template <bool HasPayload, typename Container>
std::uint64_t checksum(Container const& c)
{
  using slot_type = typename Container::value_type;
  return thrust::transform_reduce(
    thrust::device,
    cuda::counting_iterator<std::int64_t>{0},
    cuda::counting_iterator<std::int64_t>{static_cast<std::int64_t>(c.capacity())},
    slot_hash<HasPayload, slot_type>{c.data()},
    std::uint64_t{0},
    cuda::std::plus<std::uint64_t>{});
}

/// out[i] != gen.value(first + i)
template <typename Gen>
struct payload_mismatch {
  Gen gen;
  typename Gen::mapped_type const* out;
  std::int64_t first;
  __host__ __device__ bool operator()(std::int64_t i) const
  {
    std::uint64_t a[2], b[2];
    words_of(out[i], a);
    words_of(gen.value(first + i), b);
    return a[0] != b[0] or a[1] != b[1];
  }
};
struct is_false_op {
  bool const* out;
  __host__ __device__ bool operator()(std::int64_t i) const { return not out[i]; }
};
struct is_true_op {
  bool const* out;
  __host__ __device__ bool operator()(std::int64_t i) const { return out[i]; }
};

/// Device memory accounting through the default memory pool
class memory_meter {
 public:
  memory_meter()
  {
    CUCO_CUDA_TRY(cudaDeviceGetDefaultMemPool(&pool_, 0));
    cuco::io::set_memory_pool(pool_);
  }
  std::uint64_t used() const { return attr(cudaMemPoolAttrUsedMemCurrent); }
  std::uint64_t peak() const { return attr(cudaMemPoolAttrUsedMemHigh); }
  void reset()
  {
    CUCO_CUDA_TRY(cudaDeviceSynchronize());
    std::uint64_t zero = 0;
    CUCO_CUDA_TRY(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrUsedMemHigh, &zero));
    std::ofstream{"/proc/self/clear_refs"} << "5";  // resets VmHWM
  }
  static std::uint64_t host_peak()
  {
    std::ifstream status{"/proc/self/status"};
    std::string line;
    while (std::getline(status, line)) {
      if (line.rfind("VmHWM:", 0) == 0) { return std::stoull(line.substr(6)) * 1024; }
    }
    return 0;
  }

 private:
  std::uint64_t attr(cudaMemPoolAttr a) const
  {
    std::uint64_t v = 0;
    CUCO_CUDA_TRY(cudaMemPoolGetAttribute(pool_, a, &v));
    return v;
  }
  cudaMemPool_t pool_{};
};

double gb(std::uint64_t bytes) { return static_cast<double>(bytes) / 1e9; }

int failures = 0;
void check(bool ok, std::string const& what)
{
  std::printf("    [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
  if (not ok) { ++failures; }
}

/// Runs `f`, reports its time and the device / host peaks
template <typename F>
void phase(memory_meter& meter, char const* name, std::uint64_t container_bytes, F&& f)
{
  meter.reset();
  auto const base  = meter.used();
  auto const start = std::chrono::steady_clock::now();
  f();
  CUCO_CUDA_TRY(cudaDeviceSynchronize());
  auto const sec  = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  auto const peak = meter.peak();
  std::printf(
    "  %-34s %7.2f s | device peak %6.2f GB (before %6.2f GB, container %6.2f GB, "
    "temporaries %5.2f GB) | host RSS peak %5.2f GB\n",
    name,
    sec,
    gb(peak),
    gb(base),
    gb(container_bytes),
    gb(peak - std::min(peak, base + container_bytes)),
    gb(memory_meter::host_peak()));
}

/// Checks that every live key maps to its payload / is contained, and erased keys are absent
template <bool HasPayload, typename Gen, typename Container>
void verify_contents(Container const& c, Gen gen, std::int64_t num_erased, std::int64_t n)
{
  constexpr std::int64_t chunk = std::int64_t{1} << 26;
  using mapped_type            = typename Gen::mapped_type;
  bool* found{};
  mapped_type* out{};
  CUCO_CUDA_TRY(cudaMalloc(&found, chunk));
  if constexpr (HasPayload) { CUCO_CUDA_TRY(cudaMalloc(&out, chunk * sizeof(mapped_type))); }

  std::int64_t missing = 0, wrong = 0, resurrected = 0;
  auto const keys =
    cuda::make_transform_iterator(cuda::counting_iterator<std::int64_t>{0}, key_op<Gen>{gen});
  for (std::int64_t first = 0; first < n; first += chunk) {
    auto const m = std::min(chunk, n - first);
    c.contains(keys + first, keys + first + m, found);
    auto const rows = cuda::counting_iterator<std::int64_t>{0};
    if (first + m <= num_erased) {
      resurrected += thrust::count_if(thrust::device, rows, rows + m, is_true_op{found});
      continue;
    }
    // [first, first + m) may straddle the erased prefix
    auto const live_begin = std::max<std::int64_t>(0, num_erased - first);
    resurrected += thrust::count_if(thrust::device, rows, rows + live_begin, is_true_op{found});
    missing += thrust::count_if(thrust::device, rows + live_begin, rows + m, is_false_op{found});
    if constexpr (HasPayload) {
      c.find(keys + first, keys + first + m, out);
      wrong += thrust::count_if(
        thrust::device, rows + live_begin, rows + m, payload_mismatch<Gen>{gen, out, first});
    }
  }
  CUCO_CUDA_TRY(cudaFree(found));
  if constexpr (HasPayload) { CUCO_CUDA_TRY(cudaFree(out)); }
  check(
    missing == 0,
    std::to_string(n - num_erased) + " live keys found (" + std::to_string(missing) + " missing)");
  if constexpr (HasPayload) {
    check(wrong == 0, "payloads match (" + std::to_string(wrong) + " wrong)");
  }
  check(
    resurrected == 0,
    std::to_string(num_erased) + " erased keys absent (" + std::to_string(resurrected) + " found)");
}

template <bool HasPayload, typename Container, typename Gen>
void run(std::string const& name,
         std::int64_t n,
         std::string const& dir,
         std::size_t small_batch_rows,
         std::size_t chunk_rows,
         Gen gen)
{
  using key_type  = typename Container::key_type;
  using slot_type = typename Container::value_type;
  auto const path = (std::filesystem::path{dir} / ("cuco_stress_" + name + ".parquet")).string();
  auto const n_er = n / 100;  // erase 1%: tombstones must survive the exact restore
  auto const live = n - n_er;
  memory_meter meter;

  std::uint64_t original_checksum = 0;
  std::size_t capacity            = 0;
  {
    auto const make = [&] {
      if constexpr (HasPayload) {
        using T = typename Container::mapped_type;
        return Container{static_cast<std::size_t>(n * 2),
                         cuco::empty_key<key_type>{cuco::test::all_ones<key_type>()},
                         cuco::empty_value<T>{cuco::test::all_ones<T>()},
                         cuco::erased_key<key_type>{cuco::test::all_ones_but_one<key_type>()}};
      } else {
        return Container{static_cast<std::size_t>(n * 2),
                         cuco::empty_key<key_type>{cuco::test::all_ones<key_type>()},
                         cuco::erased_key<key_type>{cuco::test::all_ones_but_one<key_type>()}};
      }
    };
    auto container      = make();
    capacity            = container.capacity();
    auto const elements = cuda::make_transform_iterator(cuda::counting_iterator<std::int64_t>{0},
                                                        element_op<Gen, HasPayload>{gen});
    auto const keys =
      cuda::make_transform_iterator(cuda::counting_iterator<std::int64_t>{0}, key_op<Gen>{gen});
    container.insert(elements, elements + n);
    container.erase(keys, keys + n_er);
    original_checksum = checksum<HasPayload>(container);

    std::printf(
      "== %s: %lld entries (%lld erased), capacity %zu slots (%s 2^31), slot array %.2f GB\n",
      name.c_str(),
      static_cast<long long>(n),
      static_cast<long long>(n_er),
      capacity,
      capacity > (std::size_t{1} << 31) ? ">" : "<",
      gb(capacity * sizeof(slot_type)));
    check(static_cast<std::int64_t>(container.size()) == live, "built size");

    cuco::io::parquet_write_options write_options;
    write_options.chunk_rows = chunk_rows;
    auto const label         = "write (zstd, chunk_rows=" + std::to_string(chunk_rows) + ")";
    phase(
      meter, label.c_str(), 0, [&] { cuco::io::write_parquet(container, path, write_options); });
  }  // original container freed

  auto const info = cuco::io::read_parquet_info(path);
  std::printf("  file %.2f GB, %zu row groups\n",
              gb(std::filesystem::file_size(path)),
              info.row_group_num_rows.size());
  check(info.capacity == capacity and info.size == static_cast<std::size_t>(live) and
          info.num_erased == static_cast<std::size_t>(n_er),
        "footer capacity / size / num_erased");

  auto const slot_bytes = capacity * sizeof(slot_type);
  {
    cuco::io::parquet_read_options options;
    options.mode   = cuco::io::restore_mode::exact;
    options.verify = cuco::io::verify_mode::sample;
    std::optional<Container> restored;
    phase(meter, "exact restore (default batches)", slot_bytes, [&] {
      restored.emplace(cuco::io::read_parquet<Container>(path, options));
    });
    check(checksum<HasPayload>(*restored) == original_checksum,
          "bit-identical slot array (checksum over all slots)");
    check(static_cast<std::int64_t>(restored->size()) == live, "restored size");
    verify_contents<HasPayload>(*restored, gen, n_er, n);
  }

  {
    cuco::io::parquet_read_options options;
    options.desired_load_factor = 0.8;
    std::optional<Container> resized;
    auto const target_bytes =
      static_cast<std::size_t>(static_cast<double>(live) / 0.8) * sizeof(slot_type);
    phase(meter, "reinsert, 80% load (default batches)", target_bytes, [&] {
      resized.emplace(cuco::io::read_parquet<Container>(path, options));
    });
    check(resized->capacity() < capacity,
          "smaller capacity (" + std::to_string(resized->capacity()) + ")");
    check(static_cast<std::int64_t>(resized->size()) == live, "reinserted size");
    verify_contents<HasPayload>(*resized, gen, n_er, n);
  }

  {
    cuco::io::parquet_read_options options;
    options.desired_load_factor = 0.8;
    options.batch_rows          = small_batch_rows;
    std::optional<Container> resized;
    auto const target_bytes =
      static_cast<std::size_t>(static_cast<double>(live) / 0.8) * sizeof(slot_type);
    auto const label = "reinsert, batch_rows=" + std::to_string(small_batch_rows);
    phase(meter, label.c_str(), target_bytes, [&] {
      resized.emplace(cuco::io::read_parquet<Container>(path, options));
    });
    check(static_cast<std::int64_t>(resized->size()) == live, "reinserted size");
  }
  std::filesystem::remove(path);
}

}  // namespace stress

CUCO_PARQUET_FIELDS(stress::pixel, color, alpha, depth, extra)

int main(int argc, char** argv)
{
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 3) {
    std::fprintf(
      stderr,
      "usage: %s <map64|set_huge|pixel> <num_entries> [file_dir] [batch_rows] [chunk_rows]\n",
      argv[0]);
    return 2;
  }
  std::string const scenario = argv[1];
  auto const n               = std::stoll(argv[2]);
  std::string const dir      = argc > 3 ? argv[3] : std::filesystem::temp_directory_path().string();
  std::size_t const batch    = argc > 4 ? std::stoull(argv[4]) : (std::size_t{1} << 22);
  std::size_t const chunk    = argc > 5 ? std::stoull(argv[5]) : (std::size_t{1} << 24);

  if (scenario == "map64") {
    stress::run<true, cuco::static_map<std::int64_t, std::int64_t>>(
      scenario, n, dir, batch, chunk, stress::gen_map64{});
  } else if (scenario == "set_huge") {
    stress::run<false, cuco::static_set<std::int64_t>>(
      scenario, n, dir, batch, chunk, stress::gen_map64{});
  } else if (scenario == "pixel") {
    stress::run<true, cuco::static_map<std::uint64_t, stress::pixel>>(
      scenario, n, dir, batch, chunk, stress::gen_pixel{});
  } else {
    std::fprintf(stderr, "unknown scenario '%s'\n", scenario.c_str());
    return 2;
  }
  std::printf("%s\n", stress::failures == 0 ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED");
  return stress::failures == 0 ? 0 : 1;
}
