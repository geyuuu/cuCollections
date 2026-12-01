# Parquet persistence for cuco open-addressing containers

[中文版](parquet_persistence.zh-CN.md)

`<cuco/parquet.cuh>` saves `cuco::static_set`, `cuco::static_multiset`, `cuco::static_map` and
`cuco::static_multimap` as Parquet files, using libcudf for encoding, compression and I/O. A saved
container can be restored in two ways:

- **exact restore**: the slot array is rebuilt directly in GPU memory from the decoded columns,
  without hashing or inserting anything;
- **reinsert**: the stored elements are bulk-inserted into a container of any other capacity,
  e.g. to grow or shrink a table.

Highlights:

- one Parquet row per slot; empty slots are Parquet nulls (about one bit each), tombstones of
  erased keys are kept so that probe sequences survive an exact restore;
- footer metadata (`cuco.*` keys) records everything needed to recreate the container: kind,
  capacity, size, probing geometry, element layout, sentinels and type names;
- types without a Parquet equivalent (e.g. 24-, 48- or 96-bit structs) are stored as
  `BYTE_ARRAY` of exactly `sizeof(T)` bytes, so no padding is ever written;
- optionally, every member of a struct key/payload is stored as its own column;
- all libcudf codecs (`none`, `snappy`, `zstd`, `lz4`, `gzip`), `zstd` by default;
- bounded memory: data is written in chunks and read in batches of row groups, so temporaries do
  not grow with the table (tested with 19 GB containers and more than 2^31 slots);
- files are ordinary Parquet files, readable by pyarrow, Spark, DuckDB, etc.

## Contents

1. [Building](#1-building)
2. [Quick start](#2-quick-start)
3. [API](#3-api)
4. [File format](#4-file-format)
5. [Restoring](#5-restoring)
6. [Struct keys and payloads](#6-struct-keys-and-payloads)
7. [Memory, performance and compression](#7-memory-performance-and-compression)
8. [Design notes](#8-design-notes)
9. [Testing](#9-testing)
10. [Limitations and known issues](#10-limitations-and-known-issues)
11. [Source layout](#11-source-layout)

## 1. Building

The feature is optional and off by default. It needs libcudf (tested with libcudf 26.10.2, CUDA
13.0, GB10 / sm_121).

```bash
# conda / source installs of libcudf: put the prefix on CMAKE_PREFIX_PATH
cmake -S . -B build -DCUCO_BUILD_PARQUET=ON -DCMAKE_PREFIX_PATH=/path/to/libcudf/prefix

# pip wheels (pip install libcudf-cu13): point at the site-packages directory
cmake -S . -B build -DCUCO_BUILD_PARQUET=ON \
  -DCUCO_PARQUET_SITE_PACKAGES=/path/to/venv/lib/python3.12/site-packages

cmake --build build --target PARQUET_TEST STATIC_MAP_PARQUET_PERSISTENCE_EXAMPLE -j
./build/tests/PARQUET_TEST
```

Link your code against `cuco::parquet`:

```cmake
target_link_libraries(my_app PRIVATE cuco::cuco cuco::parquet)
```

`<cuco/parquet.cuh>` does not include any libcudf header; it compiles without libcudf, and only
linking needs `cuco::parquet` (`libcuco_parquet.so`).

Why a separate library: libcudf ships its own CCCL (3.5 for libcudf 26.10) while cuco uses a newer
one (3.7), and libcudf's CMake package adds compile definitions (`CUB_DISABLE_NAMESPACE_MAGIC`,
`CCCL_DISABLE_PDL`, ...) to the global `CCCL::CCCL` target. The backend in `src/parquet/` is
therefore configured as an isolated CMake project (an `ExternalProject` of the top-level build),
compiled against libcudf only, with hidden symbol visibility. It exposes a type-erased interface
made of standard library types and raw device pointers. The backend can also be built and installed
on its own (`cmake -S src/parquet ...`, `cmake --install`), which installs a `cuco_parquet` CMake
package with target `cuco::parquet`.

pip wheels rely on Python to preload librmm, libkvikio, libnvcomp and librapids_logger. With
`CUCO_PARQUET_SITE_PACKAGES`, the backend links them directly and records their RPATHs, so plain
C++ executables work without `LD_LIBRARY_PATH`.

## 2. Quick start

```cpp
#include <cuco/parquet.cuh>
#include <cuco/static_map.cuh>

using map_type = cuco::static_map<std::int32_t, std::int32_t>;

map_type map{1'000'000, cuco::empty_key{-1}, cuco::empty_value{-1}};
// ... insert ...

// Save
cuco::io::parquet_write_options write_options;  // zstd by default
cuco::io::write_parquet(map, "map.parquet", write_options);

// Inspect the footer without reading data
auto const info = cuco::io::read_parquet_info("map.parquet");
// info.container == "static_map", info.capacity, info.size, info.key_storage, ...

// Restore exactly (same capacity): no insertion
auto restored = cuco::io::read_parquet<map_type>("map.parquet");

// Restore into another capacity: bulk reinsertion
cuco::io::parquet_read_options options;
options.desired_load_factor = 0.8;  // or options.capacity = ...
auto resized = cuco::io::read_parquet<map_type>("map.parquet", options);

// Restore into a container you construct yourself (custom hasher seed, allocator, ...)
map_type target{info.capacity,
                cuco::empty_key{info.empty_key_sentinel<std::int32_t>()},
                cuco::empty_value{info.empty_value_sentinel<std::int32_t>()}};
auto const mode = cuco::io::read_parquet_into("map.parquet", target);  // exact or reinsert
```

A complete program is in `examples/static_map/parquet_persistence_example.cu`.

## 3. API

All functions live in namespace `cuco::io` and synchronize the given stream.

| Function | Description |
|---|---|
| `void write_parquet(container, path, options = {}, stream = {})` | Saves the whole slot array. Overwrites `path`; a failed write removes the partial file |
| `restore_mode read_parquet_into(path, container, options = {}, stream = {})` | Replaces the contents of `container`; returns the strategy actually used (`exact` or `reinsert`) |
| `Container read_parquet<Container>(path, options = {}, stream = {})` | Creates a container from the file (sentinels from the footer, default-constructed key equality, probing scheme and allocator) |
| `parquet_file_info read_parquet_info(path)` | Reads the footer only |
| `void set_memory_pool(cudaMemPool_t pool)` | Makes libcudf allocate from `pool` (see [§7](#7-memory-performance-and-compression)) |

`Container` is any `static_set`, `static_multiset`, `static_map` or `static_multimap`
specialization.

### `parquet_write_options`

| Field | Default | Meaning |
|---|---|---|
| `compression` | `zstd` | `none`, `snappy`, `zstd`, `lz4`, `gzip` |
| `key_encoding`, `value_encoding` | `automatic` | `automatic`, `plain`, `dictionary`, `delta_binary_packed`, `delta_length_byte_array`, `delta_byte_array`, `byte_stream_split` |
| `statistics` | `none` | `none`, `rowgroup`, `page`, `column` |
| `chunk_rows` | 2^24 | slots encoded per libcudf write (bounds write temporaries) |
| `row_group_size_rows`, `row_group_size_bytes` | 0 (libcudf default) | row group limits; a read batch is at least one row group |
| `write_v2_headers` | `false` | V2 data page headers |
| `user_metadata` | empty | extra footer key-values (keys must not start with `cuco.`) |

`automatic` encoding: `DELTA_LENGTH_BYTE_ARRAY` for `BYTE_ARRAY` columns,
`DELTA_BINARY_PACKED` for 16-bit integers, libcudf's default otherwise. For struct columns the
encoding applies to every member.

### `parquet_read_options`

| Field | Default | Meaning |
|---|---|---|
| `mode` | `automatic` | `automatic`: exact if possible, otherwise reinsert. `exact`: throw if impossible. `reinsert`: always reinsert |
| `verify` | `sample` | check after an exact restore: `none`, `sample` (live keys in the first 64Ki slots), `full` (re-reads and looks up every key) |
| `batch_rows` | 2^24 | rows decoded at once, rounded to whole row groups (bounds read temporaries) |
| `capacity` | 0 | `read_parquet` only: capacity of the new container (0: as stored) |
| `desired_load_factor` | 0 | `read_parquet` only: if > 0 and `capacity == 0`, capacity = `size / desired_load_factor` |

### `parquet_file_info`

Decoded footer: `container`, `format_version`, `capacity`, `size`, `num_erased`, `cg_size`,
`bucket_size`, `has_payload`, `key_size`, `key_storage`, `mapped_size`, `mapped_storage`,
`key_fields`, `mapped_fields`, `key_type`, `mapped_type`, `key_equal`, `probing_scheme`, raw
sentinel bytes, `num_rows`, `row_group_num_rows`, all key-value `metadata`, and
`column_uncompressed_bytes` (per leaf column). Helpers `empty_key_sentinel<T>()`,
`erased_key_sentinel<T>()`, `empty_value_sentinel<T>()` and `has_erased_key()` decode the
sentinels.

## 4. File format

A container of capacity `C` becomes a Parquet table of exactly `C` rows: row `i` is slot `i` of
the slot array (buckets are flattened).

| Column | Content |
|---|---|
| `key` | slot key; **null** for empty slots; erased slots keep the erased-key sentinel |
| `value` | maps only: slot payload, null for empty slots |

### Element type mapping

| C++ type | Parquet column |
|---|---|
| `bool` | `BOOLEAN` |
| 8/16/32/64-bit integers | `INT32`/`INT64` with the matching `INT(bits, signed)` annotation |
| `float`, `double` | `FLOAT`, `DOUBLE` |
| other 4- or 8-byte types | `INT32`/`INT64` annotated unsigned, holding the bit pattern |
| any other size (3, 5, 6, 7, 9 ... 16 bytes) | `BYTE_ARRAY` of exactly `sizeof(T)` bytes, no logical type |
| struct declared with `CUCO_PARQUET_FIELDS` | `STRUCT` group with one leaf per member ([§6](#6-struct-keys-and-payloads)) |

No padding is stored: neither the padding a wider native type would need (a 24-bit struct is not
widened to `INT32`) nor the padding of `cuco::pair` slots. `BYTE_ARRAY` columns default to
`DELTA_LENGTH_BYTE_ARRAY`, which stores the (identical) lengths in a few bits per block instead of
the 4-byte prefix `PLAIN` would add to every value. Measured: a 24-bit key column of 100,000
elements in 200,084 slots takes 329,706 bytes uncompressed (3 bytes per element plus definition
levels).

### Footer metadata

| Key | Example |
|---|---|
| `cuco.format` | `cuco.open_addressing.dense_slots` |
| `cuco.format_version` | `1` |
| `cuco.container` | `static_map` |
| `cuco.capacity`, `cuco.size`, `cuco.num_erased` | `200084`, `90000`, `10000` |
| `cuco.cg_size`, `cuco.bucket_size` | `4`, `1` |
| `cuco.key_size`, `cuco.key_storage`, `cuco.key_type` | `3`, `binary`, `rgb24` |
| `cuco.mapped_size`, `cuco.mapped_storage`, `cuco.mapped_type` | maps only |
| `cuco.key_fields`, `cuco.mapped_fields` | struct columns only: `x:uint32:4:0;y:uint32:4:4` (name:storage:size:offset) |
| `cuco.empty_key_sentinel`, `cuco.erased_key_sentinel`, `cuco.empty_value_sentinel` | raw bytes in hex, e.g. `ffffff` |
| `cuco.key_equal`, `cuco.probing_scheme` | demangled type names |

User key-values from `parquet_write_options::user_metadata` are stored alongside.

## 5. Restoring

### Exact restore

Used when the target container has the same kind, capacity, cg size, bucket size, key and payload
layout, sentinels (empty key, erased key, empty payload) and probing scheme / key equality type
names. The container is cleared, then a kernel writes every non-null row of each decoded batch into
its slot; empty slots keep the bytes of cuco's own initialization. No hashing is involved and the
result is bit-identical to the saved slot array, tombstones included.

The state of a hash function (e.g. its seed) cannot be inspected generically, so after an exact
restore a sample of the restored keys is looked up (`verify_mode::sample`, default). If any is
missing, `automatic` mode clears the container and falls back to reinsert, while `exact` mode
clears it and throws `std::runtime_error`. With a custom seed, construct the container yourself
(e.g. from `read_parquet_info`) and use `read_parquet_into`.

### Reinsert

Used for any other capacity (or `restore_mode::reinsert`). The container is cleared, then each
batch is bulk-inserted with `insert_if`, decoding rows on the fly and skipping nulls and
tombstones. Neither the whole file nor the old container needs to be in memory. A file can be
loaded into a container with different sentinels; a stored key equal to one of the target's
sentinels raises `std::runtime_error`.

### Compatibility rules

In all modes the element layout must match: key and payload size and storage, and for struct
columns the member storages, sizes and offsets (member names are not compared). Otherwise
`std::invalid_argument` is thrown. A container whose capacity is smaller than the stored size is
rejected.

### Data path

Restoring is not zero copy. For each batch, libcudf reads the byte ranges of its row groups
(through KvikIO), decompresses them on the GPU (nvcomp) and decodes them into columns; one more
kernel writes the slots. Parquet is columnar, compressed and encoded while the slot array is an
interleaved, aligned array, so a decode step is unavoidable. KvikIO uses GPUDirect Storage when
available; on the GB10 test machine `gdscheck` reports GDS unsupported and KvikIO falls back to
POSIX reads through pinned bounce buffers.

## 6. Struct keys and payloads

By default a struct is stored as a single column (bit pattern for 4/8-byte structs, `BYTE_ARRAY`
otherwise). Declaring its members stores each member as its own column:

```cpp
#include <cuco/parquet_fields.hpp>

struct pixel {
  rgb24 color;          // 3-byte struct -> BYTE_ARRAY(3)
  std::uint8_t alpha;   // INT32 annotated uint8
  std::uint16_t depth;  // INT32 annotated uint16
  std::uint16_t extra;
};
CUCO_PARQUET_FIELDS(pixel, color, alpha, depth, extra)  // at global namespace scope

// equivalent explicit specialization
template <>
struct cuco::io::parquet_fields<pixel> {
  using members = cuco::io::members<&pixel::color, &pixel::alpha, &pixel::depth, &pixel::extra>;
  static constexpr char const* names = "color, alpha, depth, extra";
};
```

Resulting schema (as reported by pyarrow):

```
value: struct<color: binary, alpha: uint8, depth: uint16, extra: uint16> not null
  value.color  BYTE_ARRAY  DELTA_LENGTH_BYTE_ARRAY
  value.alpha  INT32(u8)   PLAIN_DICTIONARY
  value.depth  INT32(u16)  DELTA_BINARY_PACKED
```

- The struct column is REQUIRED and its members are OPTIONAL: an empty slot reads as
  `{color: null, alpha: null, ...}`, and every member leaf has a maximum definition level of 1
  (one bit per slot).
- Members are stored like top-level elements of their type; padding between members is never
  written. Nested structs are not expanded further.
- Requirements, checked at compile time: 1 to 16 members, trivially copyable, non-array,
  at most 16 bytes each, and every member listed when the struct has no padding.
- The member layout is recorded in `cuco.key_fields` / `cuco.mapped_fields` and checked on load.
  Loading a single-column file into a type with declared members, or the reverse, throws.

Size trade-off, measured on 1M `pixel` payloads in 2M slots:

| Members | Single column, uncompressed | Per member, uncompressed | Single column, zstd | Per member, zstd |
|---|---|---|---|---|
| random | 8.26 MB | 9.44 MB | 11.48 MB | 12.50 MB |
| realistic (constant alpha, small depth range) | 8.26 MB | **4.77 MB** | 7.56 MB | 7.63 MB |

Each member carries its own definition levels, so with random members the per-member layout is a
bit larger. When members differ in entropy it is much smaller before compression; with zstd both
are about equal. The main benefit is that other tools see the individual fields.

## 7. Memory, performance and compression

### Peak memory

Peak device memory = the container + bounded temporaries, independent of the table size:

- writing: the encoding buffers of `chunk_rows` slots plus libcudf's encoding temporaries;
- reading: one batch of `batch_rows` rows (rounded to row groups) plus libcudf's decoding
  temporaries;
- reinsert does not need the old container.

Measured on GB10 (see [§9](#9-testing)):

| Scenario | Phase | Time | Device peak | Temporaries |
|---|---|---|---|---|
| `static_map<int64,int64>`, 500M entries, 16 GB slots, file 5.75 GB | write | 14.8 s | 17.02 GB | 1.02 GB |
| | exact restore | 7.0 s | 16.54 GB | 0.54 GB |
| | reinsert (80% load) | 3.7 s | 10.44 GB | 0.54 GB |
| | reinsert, `batch_rows = 4Mi` | 4.7 s | 10.06 GB | 0.16 GB |
| `static_set<int64>`, 1.2B keys, 2.4B slots (> 2^31), 19.2 GB, file 9.85 GB | write | 21.2 s | 19.83 GB | 0.63 GB |
| | exact restore | 10.5 s | 19.49 GB | 0.29 GB |
| | reinsert (80% load) | 14.7 s | 12.17 GB | 0.29 GB |
| `static_map<uint64, pixel>` (per member), 400M entries, 12.8 GB, file 7.01 GB | write | 16.0 s | 14.20 GB | 1.40 GB |
| | exact restore | 8.8 s | 13.50 GB | 0.70 GB |
| | reinsert (80% load) | 4.8 s | 8.62 GB | 0.70 GB |

Write temporaries versus `chunk_rows` (100M-entry map): 16Mi → 1.02 GB (3.1 s), 4Mi → 0.43 GB
(3.6 s), 1Mi → 0.28 GB (7.3 s). Host RSS stayed at 0.4 to 0.5 GB in every phase.

### `set_memory_pool`

```cpp
cudaMemPool_t pool;
cudaDeviceGetDefaultMemPool(&pool, 0);
cuco::io::set_memory_pool(pool);  // libcudf now allocates from the pool cuco uses
```

cuco's default allocator and the persistence temporaries use `cudaMallocAsync` on the device's
default pool. Routing libcudf there too makes its temporaries stream ordered and reused across
batches, and lets you read the combined peak with
`cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, ...)`. The setting is process wide
(libcudf's current device resource) and applies to the current device.

### Compression

20M entries of `static_map<int64,int64>` (640 MB slot array), file in the page cache:

| Data | Codec | File | Ratio | Write | Exact restore |
|---|---|---|---|---|---|
| random keys, 20-bit payloads | none | 330 MB | 1.00x | 288 ms | 255 ms |
| | snappy | 269 MB | 1.23x | 347 ms | 219 ms |
| | lz4 | 260 MB | 1.27x | 436 ms | 229 ms |
| | zstd | 230 MB | 1.44x | 624 ms | 215 ms |
| sequential ids, small counters | none | 188 MB | 1.00x | 288 ms | 156 ms |
| | zstd | 97 MB | 1.93x | 466 ms | 153 ms |

Decompression runs on the GPU and does not slow restores down; the cost of compression is on the
write side. Recommendation: `zstd` (default) for persistence; `snappy`/`lz4` for frequent
latency-sensitive checkpoints; `none` for the fastest writes to fast local storage. Uncompressed
files are already 30 to 50% of the GPU slot array because empty slots are nulls and no padding is
stored.

## 8. Design notes

### Why one row per slot (dense layout)

Row `i` is slot `i`, so an exact restore needs no slot index column: each decoded row is written
straight to its slot in a single pass, and the reinsert path simply skips nulls and tombstones.

### Why nulls instead of sentinels for empty slots

Same `static_map<int64,int64>` (4M entries), same backend, empty slots written as nulls versus
stored sentinel values:

| Load factor | Codec | Nulls | Sentinels | Sentinels / nulls |
|---|---|---|---|---|
| 0.50 | none | 66.1 MB | 128.0 MB | 1.94x |
| 0.50 | zstd | 46.0 MB | 53.1 MB | 1.15x |
| 0.80 | none | 65.1 MB | 80.0 MB | 1.23x |
| 0.80 | zstd | 45.1 MB | 48.5 MB | 1.08x |
| 0.95 | none | 64.4 MB | 67.4 MB | 1.05x |
| 0.95 | zstd | 44.4 MB | 45.4 MB | 1.02x |

- A null costs one definition-level bit; a stored sentinel costs the full element width.
- Sentinels interleaved with real values hurt `DELTA_BINARY_PACKED`, dictionary and
  `DELTA_LENGTH_BYTE_ARRAY` encodings; nulls keep only real values in the data pages.
- The file does not depend on the sentinel value (it is stored once in the footer), so it can be
  reinserted into a container with other sentinels, and an exact restore leaves cuco's own empty
  slot bytes in place.
- Other Parquet readers see empty slots as nulls, and statistics are not polluted by sentinels.
- Tombstones are stored with their erased-key value: they are not "absent", probe sequences need
  them.

### Correctness safeguards

- Footer row count must equal the stored capacity; BYTE_ARRAY lengths are checked while decoding.
- Exact restores are verified by lookups (see [§5](#5-restoring)).
- A failed write removes the partial file.

## 9. Testing

Unit tests (`build/tests/PARQUET_TEST`, Catch2, 26 test cases):

- `tests/parquet/static_set_test.cu`: sets of `int32`, `uint64`, `float`, 128-bit structs with
  tombstones; all codecs; exact restore, reinsert into larger/smaller containers, forced reinsert;
  chunk and row-group boundaries with several batch sizes; hash seed mismatch detection;
  `static_multiset`; incompatible files and error handling;
- `tests/parquet/static_map_test.cu`: maps with 24-, 48- and 96-bit keys/payloads; reinsert into
  containers with other sentinels; on-disk size of BYTE_ARRAY and 16-bit columns;
- `tests/parquet/static_multimap_test.cu`: multimaps with duplicate keys, exact and reinsert;
- `tests/parquet/struct_fields_test.cu`: per-member columns for struct keys and payloads, layout
  mismatches, per-member storage size.

Large scale tool (`build/tests/PARQUET_STRESS`, not part of ctest):

```bash
./build/tests/PARQUET_STRESS <map64|set_huge|pixel> <num_entries> [file_dir] [batch_rows] [chunk_rows]
```

It builds a container with 1% erased keys, checksums every slot, writes it, frees it, then
restores it exactly (checksum must match bit for bit) and by reinsertion at 80% load (and with
smaller batches), checking every live key and payload and that erased keys stay absent. It reports
time, device peak (default pool high watermark) and host RSS peak per phase. The runs in
[§7](#7-memory-performance-and-compression) (`map64 500000000`, `set_huge 1200000000`,
`pixel 400000000`) passed every check.

## 10. Limitations and known issues

- **Padded cuco slots (pre-existing cuco issue, independent of persistence).** For slots of at most
  8 bytes that contain padding, e.g. `static_map<uint32_t, rgb24>` (7 bytes padded to 8), cuco's
  packed CAS covers uninitialized padding bytes and `insert` can livelock. Use slot types without
  padding, e.g. `static_map<rgb24, uint8_t>`, `static_map<key48, uint16_t>`,
  `static_map<uint32_t, vec96>`.
- **48-bit keys need a custom hasher.** CCCL's `cuda::hash` (xxhash_32) cannot bit-cast 6-byte
  keys (its byte holder is padded to 8 bytes).
- **BYTE_STREAM_SPLIT on 8/16-bit integers.** libcudf 26.10 writes it but cannot read it back
  (pyarrow can); `write_parquet` rejects that combination.
- **Type names in the footer** include the libcu++ ABI namespace (e.g. `cuda::__4::hash`). If it
  changes, `automatic` mode falls back to reinsert and `exact` mode throws.
- Exact restore requires default-constructible components when using `read_parquet<Container>`;
  for stateful hashers or allocators use `read_parquet_into`.
- Struct members: at most 16, no arrays, nested structs are stored as a single leaf.
- The top-level `INSTALL_CUCO` rules do not install the backend; install it with
  `cmake --install build/parquet`.

## 11. Source layout

| Path | Content |
|---|---|
| `include/cuco/parquet.cuh` | public API |
| `include/cuco/parquet_types.hpp` | options, enums, `parquet_file_info` (host only) |
| `include/cuco/parquet_fields.hpp` | `parquet_fields`, `members`, `CUCO_PARQUET_FIELDS` |
| `include/cuco/detail/parquet/parquet.inl` | write / read / verify implementation |
| `include/cuco/detail/parquet/codec.cuh` | type mapping, member layouts, device encoders/decoders |
| `include/cuco/detail/parquet/kernels.cuh` | encode / exact-restore kernels and functors |
| `include/cuco/detail/parquet/container_traits.cuh` | per-container construction traits |
| `include/cuco/detail/parquet/metadata.hpp` | footer keys, hex, type names |
| `include/cuco/detail/parquet/backend.hpp` | type-erased backend interface |
| `src/parquet/backend.cpp`, `src/parquet/CMakeLists.txt` | libcudf backend (`libcuco_parquet.so`) |
| `cmake/parquet.cmake` | `CUCO_BUILD_PARQUET` integration |
| `tests/parquet/` | unit tests and the large scale tool |
| `examples/static_map/parquet_persistence_example.cu` | example |
