# cuco 开放寻址容器的 Parquet 持久化

[English](parquet_persistence.md)

`<cuco/parquet.cuh>` 可以把 `cuco::static_set`、`cuco::static_multiset`、`cuco::static_map` 和
`cuco::static_multimap` 保存成 Parquet 文件，编码、压缩和读写都由 libcudf 完成。保存下来的容器有两种
恢复方式：

- **原样复原（exact）**：用解码后的列直接在 GPU 内存里重建槽位数组，不做哈希，也不重新 insert；
- **重新插入（reinsert）**：把文件里的元素批量插入一个任意容量的新容器，用来扩容或缩容。

主要特性：

- 每个槽位对应一行。空槽存成 Parquet null（约 1 bit）；已删除槽位（墓碑）会保留，保证原样复原后探测
  序列不变；
- 文件尾部的元数据（`cuco.*` 键）记录了重建容器所需的全部信息：容器类型、容量、size、探测几何、
  元素布局、哨兵值和类型名；
- Parquet 没有对应类型的元素（如 24、48、96 位结构体）存成正好 `sizeof(T)` 字节的 `BYTE_ARRAY`，
  不写任何 padding；
- 可选：结构体 key / payload 的每个成员单独存成一列；
- 支持 libcudf 的全部压缩算法（`none`、`snappy`、`zstd`、`lz4`、`gzip`），默认 `zstd`；
- 内存有上界：按块写入、按 row group 分批读取，临时内存不随表的大小增长（已用 19 GB 的容器和超过
  2^31 个槽位测试）；
- 生成的是普通 Parquet 文件，pyarrow、Spark、DuckDB 等工具都能读。

## 目录

1. [构建](#1-构建)
2. [快速上手](#2-快速上手)
3. [API](#3-api)
4. [文件格式](#4-文件格式)
5. [恢复](#5-恢复)
6. [结构体 key 和 payload](#6-结构体-key-和-payload)
7. [内存、性能与压缩](#7-内存性能与压缩)
8. [设计说明](#8-设计说明)
9. [测试](#9-测试)
10. [限制与已知问题](#10-限制与已知问题)
11. [源码结构](#11-源码结构)

## 1. 构建

这个功能是可选的，默认关闭，需要 libcudf（测试环境：libcudf 26.10.2、CUDA 13.0、GB10 / sm_121）。

```bash
# conda 或源码安装的 libcudf：把安装前缀加入 CMAKE_PREFIX_PATH
cmake -S . -B build -DCUCO_BUILD_PARQUET=ON -DCMAKE_PREFIX_PATH=/path/to/libcudf/prefix

# pip wheel（pip install libcudf-cu13）：指向 site-packages 目录
cmake -S . -B build -DCUCO_BUILD_PARQUET=ON \
  -DCUCO_PARQUET_SITE_PACKAGES=/path/to/venv/lib/python3.12/site-packages

cmake --build build --target PARQUET_TEST STATIC_MAP_PARQUET_PERSISTENCE_EXAMPLE -j
./build/tests/PARQUET_TEST
```

你的代码需要链接 `cuco::parquet`：

```cmake
target_link_libraries(my_app PRIVATE cuco::cuco cuco::parquet)
```

`<cuco/parquet.cuh>` 不包含任何 libcudf 头文件，没有 libcudf 也能编译，只有链接时需要
`cuco::parquet`（`libcuco_parquet.so`）。

为什么要单独编一个库：libcudf 自带一份 CCCL（libcudf 26.10 是 3.5），而 cuco 用的是更新的 3.7；
而且 libcudf 的 CMake 包会给全局的 `CCCL::CCCL` 目标加编译宏（`CUB_DISABLE_NAMESPACE_MAGIC`、
`CCCL_DISABLE_PDL` 等）。所以 `src/parquet/` 里的后端作为一个独立的 CMake 项目来配置（是顶层构建的
`ExternalProject`），只用 libcudf 编译，符号默认隐藏，对外只暴露由标准库类型和裸设备指针组成的类型
擦除接口。后端也可以单独构建和安装（`cmake -S src/parquet ...`、`cmake --install`），会装上
`cuco_parquet` CMake 包，目标名是 `cuco::parquet`。

pip wheel 依赖 Python 预先加载 librmm、libkvikio、libnvcomp 和 librapids_logger。设置了
`CUCO_PARQUET_SITE_PACKAGES` 时，后端会直接链接这些库并记录它们的 RPATH，普通 C++ 程序不需要设置
`LD_LIBRARY_PATH` 就能运行。

## 2. 快速上手

```cpp
#include <cuco/parquet.cuh>
#include <cuco/static_map.cuh>

using map_type = cuco::static_map<std::int32_t, std::int32_t>;

map_type map{1'000'000, cuco::empty_key{-1}, cuco::empty_value{-1}};
// ... insert ...

// 保存
cuco::io::parquet_write_options write_options;  // 默认 zstd
cuco::io::write_parquet(map, "map.parquet", write_options);

// 只读文件尾部的元数据，不读数据
auto const info = cuco::io::read_parquet_info("map.parquet");
// info.container == "static_map"，info.capacity、info.size、info.key_storage 等

// 原样复原（容量不变）：不需要 insert
auto restored = cuco::io::read_parquet<map_type>("map.parquet");

// 换一个容量：批量重新插入
cuco::io::parquet_read_options options;
options.desired_load_factor = 0.8;  // 或者设置 options.capacity
auto resized = cuco::io::read_parquet<map_type>("map.parquet", options);

// 读进自己构造的容器（自定义哈希 seed、分配器等）
map_type target{info.capacity,
                cuco::empty_key{info.empty_key_sentinel<std::int32_t>()},
                cuco::empty_value{info.empty_value_sentinel<std::int32_t>()}};
auto const mode = cuco::io::read_parquet_into("map.parquet", target);  // exact 或 reinsert
```

完整程序见 `examples/static_map/parquet_persistence_example.cu`。

## 3. API

所有函数都在 `cuco::io` 命名空间里，都会同步传入的 stream。

| 函数 | 说明 |
|---|---|
| `void write_parquet(container, path, options = {}, stream = {})` | 保存整个槽位数组。会覆盖 `path`；写入失败时删除写了一半的文件 |
| `restore_mode read_parquet_into(path, container, options = {}, stream = {})` | 用文件内容替换 `container` 的内容，返回实际使用的方式（`exact` 或 `reinsert`） |
| `Container read_parquet<Container>(path, options = {}, stream = {})` | 根据文件创建容器（哨兵值取自元数据，key 比较器、探测方案、分配器用默认构造） |
| `parquet_file_info read_parquet_info(path)` | 只读文件尾部 |
| `void set_memory_pool(cudaMemPool_t pool)` | 让 libcudf 从 `pool` 分配内存（见[第 7 节](#7-内存性能与压缩)） |

`Container` 可以是 `static_set`、`static_multiset`、`static_map` 或 `static_multimap` 的任意实例化。

### `parquet_write_options`

| 字段 | 默认值 | 含义 |
|---|---|---|
| `compression` | `zstd` | `none`、`snappy`、`zstd`、`lz4`、`gzip` |
| `key_encoding`、`value_encoding` | `automatic` | `automatic`、`plain`、`dictionary`、`delta_binary_packed`、`delta_length_byte_array`、`delta_byte_array`、`byte_stream_split` |
| `statistics` | `none` | `none`、`rowgroup`、`page`、`column` |
| `chunk_rows` | 2^24 | 每次交给 libcudf 编码的槽位数（决定写入时临时内存的上限） |
| `row_group_size_rows`、`row_group_size_bytes` | 0（libcudf 默认） | row group 上限；读取时一批至少是一个 row group |
| `write_v2_headers` | `false` | 使用 V2 数据页头 |
| `user_metadata` | 空 | 额外写入文件尾部的键值对（键不能以 `cuco.` 开头） |

`automatic` 编码的规则：`BYTE_ARRAY` 列用 `DELTA_LENGTH_BYTE_ARRAY`，16 位整数用
`DELTA_BINARY_PACKED`，其余用 libcudf 的默认编码。结构体列的编码设置作用于每个成员。

### `parquet_read_options`

| 字段 | 默认值 | 含义 |
|---|---|---|
| `mode` | `automatic` | `automatic`：能原样复原就原样复原，否则重新插入；`exact`：做不到就抛异常；`reinsert`：总是重新插入 |
| `verify` | `sample` | 原样复原后的校验：`none`；`sample`（查找前 64Ki 个槽位中的存活 key）；`full`（重新读取并查找所有 key） |
| `batch_rows` | 2^24 | 一次解码的行数，按整个 row group 取整（决定读取时临时内存的上限） |
| `capacity` | 0 | 仅 `read_parquet`：新容器的容量（0 表示用文件里的容量） |
| `desired_load_factor` | 0 | 仅 `read_parquet`：大于 0 且 `capacity == 0` 时，容量取 `size / desired_load_factor` |

### `parquet_file_info`

解码后的文件尾部信息，包括：`container`、`format_version`、`capacity`、`size`、`num_erased`、
`cg_size`、`bucket_size`、`has_payload`、`key_size`、`key_storage`、`mapped_size`、
`mapped_storage`、`key_fields`、`mapped_fields`、`key_type`、`mapped_type`、`key_equal`、
`probing_scheme`、哨兵值的原始字节、`num_rows`、`row_group_num_rows`、全部键值对 `metadata`，以及
每个叶子列的未压缩字节数 `column_uncompressed_bytes`。辅助函数 `empty_key_sentinel<T>()`、
`erased_key_sentinel<T>()`、`empty_value_sentinel<T>()` 和 `has_erased_key()` 用来解码哨兵值。

## 4. 文件格式

容量为 `C` 的容器存成正好 `C` 行的 Parquet 表：第 `i` 行就是槽位数组的第 `i` 个槽位（bucket 被展平）。

| 列 | 内容 |
|---|---|
| `key` | 槽位的 key；空槽为 **null**；已删除槽位存 erased-key 哨兵值 |
| `value` | 仅 map：槽位的 payload，空槽为 null |

### 元素类型映射

| C++ 类型 | Parquet 列 |
|---|---|
| `bool` | `BOOLEAN` |
| 8/16/32/64 位整数 | `INT32`/`INT64`，带对应的 `INT(位数, 有无符号)` 注解 |
| `float`、`double` | `FLOAT`、`DOUBLE` |
| 其他 4 或 8 字节的类型 | 无符号 `INT32`/`INT64`，存位模式 |
| 其他任意大小（3、5、6、7、9 到 16 字节） | 正好 `sizeof(T)` 字节的 `BYTE_ARRAY`，无逻辑类型 |
| 用 `CUCO_PARQUET_FIELDS` 声明了成员的结构体 | `STRUCT` 组，每个成员一个叶子列（见[第 6 节](#6-结构体-key-和-payload)） |

文件里不存任何 padding：既不会把 24 位结构体补成 `INT32`，也不会存 `cuco::pair` 槽位的对齐填充。
`BYTE_ARRAY` 列默认用 `DELTA_LENGTH_BYTE_ARRAY` 编码，把所有值相同的长度压到每块几个 bit，而
`PLAIN` 编码会给每个值加 4 字节长度前缀。实测：200,084 个槽位中有 100,000 个元素的 24 位 key 列，
未压缩占 329,706 字节（每个元素 3 字节，加上定义级别）。

### 文件尾部元数据

| 键 | 示例 |
|---|---|
| `cuco.format` | `cuco.open_addressing.dense_slots` |
| `cuco.format_version` | `1` |
| `cuco.container` | `static_map` |
| `cuco.capacity`、`cuco.size`、`cuco.num_erased` | `200084`、`90000`、`10000` |
| `cuco.cg_size`、`cuco.bucket_size` | `4`、`1` |
| `cuco.key_size`、`cuco.key_storage`、`cuco.key_type` | `3`、`binary`、`rgb24` |
| `cuco.mapped_size`、`cuco.mapped_storage`、`cuco.mapped_type` | 仅 map |
| `cuco.key_fields`、`cuco.mapped_fields` | 仅结构体列：`x:uint32:4:0;y:uint32:4:4`（名称:存储方式:大小:偏移） |
| `cuco.empty_key_sentinel`、`cuco.erased_key_sentinel`、`cuco.empty_value_sentinel` | 十六进制原始字节，如 `ffffff` |
| `cuco.key_equal`、`cuco.probing_scheme` | 解析后的可读类型名 |

`parquet_write_options::user_metadata` 里的用户键值对也会一起写入。

## 5. 恢复

### 原样复原

在目标容器的以下各项都与文件一致时使用：容器类型、容量、cg 大小、bucket 大小、key 和 payload 的布局、
哨兵值（empty key、erased key、empty payload），以及探测方案和 key 比较器的类型名。先清空容器，再用
一个 kernel 把每批解码结果中的非空行写进对应槽位；空槽保留 cuco 自己初始化时写的字节。整个过程不做
哈希，结果和保存时的槽位数组逐位相同，墓碑也包括在内。

哈希函数的状态（比如 seed）无法通用地检查，所以原样复原后会抽样查找一部分 key（默认
`verify_mode::sample`）。只要有 key 查不到：`automatic` 模式会清空容器、改用重新插入；`exact` 模式会
清空容器并抛 `std::runtime_error`。如果用了自定义 seed，请自己构造容器（比如根据
`read_parquet_info`），再调用 `read_parquet_into`。

### 重新插入

容量不同（或指定了 `restore_mode::reinsert`）时使用。先清空容器，然后对每一批调用 `insert_if` 批量
插入：行数据在插入时现场解码，跳过 null 和墓碑。不需要把整个文件读进内存，也不需要旧容器存在。文件
可以读进哨兵值不同的容器；如果文件里的某个 key 恰好等于目标容器的哨兵值，会抛 `std::runtime_error`。

### 兼容性规则

无论哪种模式，元素布局都必须一致：key 和 payload 的大小与存储方式；结构体列还要求各成员的存储方式、
大小和偏移一致（不比较成员名）。不一致时抛 `std::invalid_argument`。容器容量小于文件里的元素数时也会
被拒绝。

### 数据路径

恢复不是零拷贝。每一批的处理是：libcudf 通过 KvikIO 读取该批 row group 的字节范围，在 GPU 上用 nvcomp
解压，再解码成列；最后再用一个 kernel 写进槽位。Parquet 是压缩、编码过的列式数据，而槽位数组是
key/value 交错、带对齐的数组，所以解码这一步省不掉。KvikIO 在 GPUDirect Storage 可用时会用 GDS；在
测试用的 GB10 上 `gdscheck` 显示不支持 GDS，KvikIO 退回到经由锁页主机缓冲区的 POSIX 读取。

## 6. 结构体 key 和 payload

默认情况下结构体存成一列（4/8 字节的结构体存位模式，其余存 `BYTE_ARRAY`）。声明成员后，每个成员各存
一列：

```cpp
#include <cuco/parquet_fields.hpp>

struct pixel {
  rgb24 color;          // 3 字节结构体 -> BYTE_ARRAY(3)
  std::uint8_t alpha;   // 带 uint8 注解的 INT32
  std::uint16_t depth;  // 带 uint16 注解的 INT32
  std::uint16_t extra;
};
CUCO_PARQUET_FIELDS(pixel, color, alpha, depth, extra)  // 必须写在全局命名空间

// 等价的显式特化写法
template <>
struct cuco::io::parquet_fields<pixel> {
  using members = cuco::io::members<&pixel::color, &pixel::alpha, &pixel::depth, &pixel::extra>;
  static constexpr char const* names = "color, alpha, depth, extra";
};
```

生成的 schema（pyarrow 显示）：

```
value: struct<color: binary, alpha: uint8, depth: uint16, extra: uint16> not null
  value.color  BYTE_ARRAY  DELTA_LENGTH_BYTE_ARRAY
  value.alpha  INT32(u8)   PLAIN_DICTIONARY
  value.depth  INT32(u16)  DELTA_BINARY_PACKED
```

- 结构体列是 REQUIRED，成员是 OPTIONAL：空槽读出来是 `{color: null, alpha: null, ...}`，每个成员
  叶子列的最大定义级别是 1（每槽 1 bit）。
- 每个成员按其类型和顶层元素一样存储；成员之间的 padding 不会写入。嵌套结构体不会继续展开。
- 编译期检查的要求：1 到 16 个成员；成员必须可平凡复制、不能是数组、每个最多 16 字节；结构体没有
  padding 时，必须列出全部成员。
- 成员布局记录在 `cuco.key_fields` / `cuco.mapped_fields` 里，读取时会校验。把单列存储的文件读进声明了
  成员的类型（或者反过来）会抛异常。

空间上的取舍（实测，200 万个槽位中有 100 万个 `pixel` payload）：

| 成员数据 | 单列，未压缩 | 按成员，未压缩 | 单列，zstd | 按成员，zstd |
|---|---|---|---|---|
| 随机值 | 8.26 MB | 9.44 MB | 11.48 MB | 12.50 MB |
| 贴近实际（alpha 恒定、depth 范围小） | 8.26 MB | **4.77 MB** | 7.56 MB | 7.63 MB |

每个成员都有自己的定义级别，所以成员是随机值时，按成员存会稍大一些；各成员信息量差别大时，不压缩的
情况下按成员存小得多；用 zstd 时两者差不多。按成员存的主要好处是其他工具能看到各个字段。

## 7. 内存、性能与压缩

### 内存峰值

设备内存峰值 = 容器本身 + 有上界的临时内存，与表的大小无关：

- 写入：`chunk_rows` 个槽位的编码缓冲区，加上 libcudf 编码用的临时内存；
- 读取：一批 `batch_rows` 行（按 row group 取整），加上 libcudf 解码用的临时内存；
- 重新插入不需要旧容器。

GB10 上的实测结果（测试方法见[第 9 节](#9-测试)）：

| 场景 | 阶段 | 耗时 | 设备内存峰值 | 临时内存 |
|---|---|---|---|---|
| `static_map<int64,int64>`，5 亿条，槽位 16 GB，文件 5.75 GB | 写入 | 14.8 s | 17.02 GB | 1.02 GB |
| | 原样复原 | 7.0 s | 16.54 GB | 0.54 GB |
| | 重新插入（负载率 80%） | 3.7 s | 10.44 GB | 0.54 GB |
| | 重新插入，`batch_rows = 4Mi` | 4.7 s | 10.06 GB | 0.16 GB |
| `static_set<int64>`，12 亿个 key，24 亿槽位（> 2^31），19.2 GB，文件 9.85 GB | 写入 | 21.2 s | 19.83 GB | 0.63 GB |
| | 原样复原 | 10.5 s | 19.49 GB | 0.29 GB |
| | 重新插入（负载率 80%） | 14.7 s | 12.17 GB | 0.29 GB |
| `static_map<uint64, pixel>`（按成员存），4 亿条，12.8 GB，文件 7.01 GB | 写入 | 16.0 s | 14.20 GB | 1.40 GB |
| | 原样复原 | 8.8 s | 13.50 GB | 0.70 GB |
| | 重新插入（负载率 80%） | 4.8 s | 8.62 GB | 0.70 GB |

写入临时内存与 `chunk_rows` 的关系（1 亿条的 map）：16Mi → 1.02 GB（3.1 s），4Mi → 0.43 GB
（3.6 s），1Mi → 0.28 GB（7.3 s）。各阶段的主机 RSS 都保持在 0.4 到 0.5 GB。

### `set_memory_pool`

```cpp
cudaMemPool_t pool;
cudaDeviceGetDefaultMemPool(&pool, 0);
cuco::io::set_memory_pool(pool);  // libcudf 改为从 cuco 使用的内存池分配
```

cuco 的默认分配器和持久化层的临时缓冲区都用 `cudaMallocAsync` 从设备的默认内存池分配。让 libcudf 也
用这个池，它的临时内存就变成按 stream 顺序分配、并在批次之间复用；还可以通过
`cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, ...)` 读到所有分配合计的峰值。这个设置
是进程级的（修改 libcudf 的当前设备资源），只对当前设备生效。

### 压缩

2000 万条 `static_map<int64,int64>`（槽位数组 640 MB），文件在页缓存中：

| 数据 | 压缩 | 文件 | 压缩比 | 写入 | 原样复原 |
|---|---|---|---|---|---|
| 随机 key、20 位 payload | none | 330 MB | 1.00x | 288 ms | 255 ms |
| | snappy | 269 MB | 1.23x | 347 ms | 219 ms |
| | lz4 | 260 MB | 1.27x | 436 ms | 229 ms |
| | zstd | 230 MB | 1.44x | 624 ms | 215 ms |
| 顺序 id、小计数值 | none | 188 MB | 1.00x | 288 ms | 156 ms |
| | zstd | 97 MB | 1.93x | 466 ms | 153 ms |

解压在 GPU 上进行，不会拖慢复原；压缩的代价只在写入端。建议：持久化用 `zstd`（默认）；频繁做检查点、
对写入延迟敏感时用 `snappy` 或 `lz4`；写到高速本地盘且只追求最快写入时用 `none`。因为空槽是 null、
也不存 padding，即使不压缩，文件也只有 GPU 槽位数组的 30% 到 50%。

## 8. 设计说明

### 为什么每个槽位一行（稠密布局）

第 `i` 行就是第 `i` 个槽位，所以原样复原不需要额外的槽位下标列：每个解码出的行一遍直接写进对应槽位；
重新插入时只需跳过 null 和墓碑。

### 为什么空槽用 null 而不是哨兵值

同一个 `static_map<int64,int64>`（400 万条）、同一个后端，空槽分别写成 null 和写成哨兵值：

| 负载率 | 压缩 | null | 哨兵值 | 哨兵值 / null |
|---|---|---|---|---|
| 0.50 | none | 66.1 MB | 128.0 MB | 1.94x |
| 0.50 | zstd | 46.0 MB | 53.1 MB | 1.15x |
| 0.80 | none | 65.1 MB | 80.0 MB | 1.23x |
| 0.80 | zstd | 45.1 MB | 48.5 MB | 1.08x |
| 0.95 | none | 64.4 MB | 67.4 MB | 1.05x |
| 0.95 | zstd | 44.4 MB | 45.4 MB | 1.02x |

- 一个 null 只占 1 bit 的定义级别，一个哨兵值要占满整个元素宽度。
- 哨兵值穿插在真实值中间，会拖累 `DELTA_BINARY_PACKED`、字典和 `DELTA_LENGTH_BYTE_ARRAY` 编码；用 null
  时数据页里只有真实值。
- 文件内容不依赖哨兵值（哨兵值只在文件尾部记录一次），所以可以重新插入到哨兵值不同的容器里；原样复原
  时空槽保留 cuco 自己写的字节。
- 其他 Parquet 读取工具会把空槽看成 null，统计信息也不会被哨兵值污染。
- 墓碑存的是 erased-key 的值：它不代表"没有数据"，探测序列需要它。

### 正确性保障

- 文件尾部的行数必须等于记录的容量；解码时检查 BYTE_ARRAY 的长度。
- 原样复原后通过查找来校验（见[第 5 节](#5-恢复)）。
- 写入失败时删除写了一半的文件。

## 9. 测试

单元测试（`build/tests/PARQUET_TEST`，Catch2，26 个测试用例）：

- `tests/parquet/static_set_test.cu`：带墓碑的 `int32`、`uint64`、`float`、128 位结构体 set；所有
  压缩算法；原样复原、重新插入到更大或更小的容器、强制重新插入；多种批大小下的块边界和 row group 边界；
  哈希 seed 不一致的检测；`static_multiset`；不兼容文件和错误处理；
- `tests/parquet/static_map_test.cu`：key 或 payload 为 24、48、96 位的 map；重新插入到哨兵值不同的
  容器；BYTE_ARRAY 列和 16 位列的实际存储大小；
- `tests/parquet/static_multimap_test.cu`：有重复 key 的 multimap，原样复原和重新插入；
- `tests/parquet/struct_fields_test.cu`：结构体 key 和 payload 按成员存列、布局不一致的检测、按成员存储
  的大小。

大规模测试工具（`build/tests/PARQUET_STRESS`，不在 ctest 中）：

```bash
./build/tests/PARQUET_STRESS <map64|set_huge|pixel> <num_entries> [file_dir] [batch_rows] [chunk_rows]
```

它会构建一个删除了 1% key 的容器，对所有槽位计算校验和，写入文件后释放容器；然后分别原样复原（校验和
必须逐位一致）、以 80% 负载率重新插入（以及用更小的批再插入一次），检查每个存活 key 和 payload，并确认
已删除的 key 仍然不存在。每个阶段都会报告耗时、设备内存峰值（默认内存池的最高水位）和主机 RSS 峰值。
[第 7 节](#7-内存性能与压缩)中的三组运行（`map64 500000000`、`set_huge 1200000000`、
`pixel 400000000`）全部检查通过。

## 10. 限制与已知问题

- **cuco 带 padding 的槽位（cuco 本身已有的问题，与持久化无关）。** 槽位不超过 8 字节且含 padding 时，
  比如 `static_map<uint32_t, rgb24>`（7 字节补到 8），cuco 的整槽 CAS 会把未初始化的 padding 字节也
  比较进去，`insert` 可能一直卡住。请使用没有 padding 的槽位类型，例如 `static_map<rgb24, uint8_t>`、
  `static_map<key48, uint16_t>`、`static_map<uint32_t, vec96>`。
- **48 位 key 需要自定义哈希函数。** CCCL 的 `cuda::hash`（xxhash_32）无法 bit_cast 6 字节的 key
  （它内部的字节容器补齐到 8 字节）。
- **8/16 位整数用 BYTE_STREAM_SPLIT 编码。** libcudf 26.10 能写但读不回来（pyarrow 可以读），所以
  `write_parquet` 会拒绝这种组合。
- **文件尾部的类型名**包含 libcu++ 的 ABI 命名空间（如 `cuda::__4::hash`）。如果它变了，`automatic`
  模式会退回重新插入，`exact` 模式会抛异常。
- 用 `read_parquet<Container>` 原样复原时，各组件必须可以默认构造；有状态的哈希函数或分配器请用
  `read_parquet_into`。
- 结构体成员：最多 16 个，不支持数组，嵌套结构体作为单个叶子列存储。
- 顶层的 `INSTALL_CUCO` 安装规则不包含后端，后端需要用 `cmake --install build/parquet` 安装。

## 11. 源码结构

| 路径 | 内容 |
|---|---|
| `include/cuco/parquet.cuh` | 公开 API |
| `include/cuco/parquet_types.hpp` | 选项、枚举、`parquet_file_info`（仅主机端） |
| `include/cuco/parquet_fields.hpp` | `parquet_fields`、`members`、`CUCO_PARQUET_FIELDS` |
| `include/cuco/detail/parquet/parquet.inl` | 写入、读取、校验的实现 |
| `include/cuco/detail/parquet/codec.cuh` | 类型映射、成员布局、设备端编解码器 |
| `include/cuco/detail/parquet/kernels.cuh` | 编码和原样复原的 kernel 及仿函数 |
| `include/cuco/detail/parquet/container_traits.cuh` | 各容器的构造 traits |
| `include/cuco/detail/parquet/metadata.hpp` | 文件尾部键名、十六进制编解码、类型名 |
| `include/cuco/detail/parquet/backend.hpp` | 类型擦除的后端接口 |
| `src/parquet/backend.cpp`、`src/parquet/CMakeLists.txt` | libcudf 后端（`libcuco_parquet.so`） |
| `cmake/parquet.cmake` | `CUCO_BUILD_PARQUET` 集成 |
| `tests/parquet/` | 单元测试和大规模测试工具 |
| `examples/static_map/parquet_persistence_example.cu` | 示例 |
