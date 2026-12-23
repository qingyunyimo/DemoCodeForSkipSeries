# DemoCodeForSkipSeries (SkipComputing & SkipDisk Demo)

本仓库为以下两篇论文核心思想的开源 Demo 实现：

- **SkipComputing**: Ziwen Song, Bin Wang, and Xiaochun Yang. *Accelerating High-Dimensional ANN Search via Skipping Redundant Distance Computations*. Proceedings of the ACM on Management of Data (PACMMOD), Vol. 3, No. 6, pp. 1–29, Dec. 2025. [[DOI](https://doi.org/10.1145/3769753)]
- **SkipDisk**: Ziwen Song, Bin Wang, Xiaochun Yang, and Junhua Zhang. *Low-Latency Out-of-Core ANN Search in High-Dimensional Space*. arXiv:2605.05787, May 2026. [[arXiv](https://arxiv.org/abs/2605.05787)]

> **说明**：由于作者原始研究代码库仍包含多项正在推进的新工作，本仓库优先公开两篇论文中具有代表性的 **PCA 导航与跳过冗余距离计算 / 磁盘 I/O** 核心检索路径（磁盘版 `disk`、内存版 `memory` 以及 PCA+PQ 内存版 `pq-memory`），方便学术界与工业界研究者直接复现核心流程，并在此基础上进一步扩展论文中的更多优化组件。

---

## 保留的搜索方法

`DiskANN/` 用于构建 Vamana 图索引、PCA 导航数据与 PQ 数据；`SkipDisk/` 负责加载索引并执行搜索。

| 模式 | 图遍历距离 | 候选重排数据来源 | SSD 查询 I/O |
|---|---|---|---|
| `disk` | 内存中的 PCA 导航向量，前缀维距离作为下界 | 从 `*_data_sector.bin` 读取的磁盘向量 | 有 |
| `memory` | 内存中的 PCA 导航向量，前缀维距离作为下界 | `base.bin` 中预加载的原始向量 | 无 |
| `pq-memory` | PCA 子空间上训练的 PQ 码和码本 | `base.bin` 中预加载的原始向量 | 无 |

对应实现：

- `SkipDisk/src/search/skipdisk_pca_search.cpp`
- `SkipDisk/src/search/pca_memory_search.cpp`
- `SkipDisk/src/search/pca_pq_memory_search.cpp`

三个模式共用 `SkipDisk/tests/search_pca_index.cpp` 入口。

## 目录结构

```text
.
├── DiskANN/                     # 图索引、PCA 数据与 PQ 数据构建工具
├── SkipDisk/
│   ├── include/                 # 公共索引和距离接口
│   ├── src/search/              # 三种 PCA 方法及动态索引依赖的基础搜索
│   ├── tests/search_pca_index.cpp
│   └── tests/utils/             # 数据格式和 ground-truth 工具
└── README.md
```

`beam_search.cpp` 和 `pipe_search.cpp` 是动态索引模块依赖的公共基础搜索，不作为 PCA 实验版本暴露在统一 CLI 中。

## 构建

依赖 Ubuntu 22.04+、C++17、OpenMP、BLAS/MKL、tcmalloc（`libgoogle-perftools-dev`）、Boost（`libboost-program-options-dev`）、Python 3、NumPy，以及 `SkipDisk/third_party/liburing`。

首次克隆后先编译内置 `liburing`（或使用系统 `liburing-dev`），再编译 `DiskANN` 与 `SkipDisk`：

```bash
# 1. 编译 liburing
cd SkipDisk/third_party/liburing
./configure && make -j
cd ../../..

# 2. 编译 DiskANN（图索引、PQ 与导航图转换工具）
cmake -S DiskANN -B DiskANN/build -DCMAKE_BUILD_TYPE=Release
cmake --build DiskANN/build -j --target build_disk_index build_pq index_partition

# 3. 编译 SkipDisk（搜索入口与真值工具）
cmake -S SkipDisk -B SkipDisk/build -DCMAKE_BUILD_TYPE=Release
cmake --build SkipDisk/build -j --target search_pca_index compute_groundtruth
```

搜索程序生成在：

```text
SkipDisk/build/tests/search_pca_index
```

## 一体化构建与查询

`tools/pca_diskann_pipeline.py` 是独立的端到端入口，按顺序完成：

1. 校验并读取 DiskANN `float32 .bin` 数据；
2. 分块拟合完整 PCA，并生成 `pcamean.bin`、`3.bin` 和 PCA 基础数据；
3. 用原始向量构建 DiskANN 图；
4. 根据所选模式生成磁盘 PCA 数据、内存 PCA 导航图及 PCA+PQ 索引；
5. 可选生成精确 ground truth；
6. 串行执行 `disk`、`memory`、`pq-memory` 查询。

执行完整流程示例（将 `/path/to/data` 与 `<dataset>` 替换为你的数据集目录与名称）：

```bash
./tools/pca_diskann_pipeline.py all \
  --data-dir /path/to/data \
  --dataset <dataset> \
  --modes disk,memory,pq-memory \
  --navi-dim 512 --pq-chunks 128 \
  -R 64 --build-L 100 \
  -K 10 --beam-width 4 --loader-threads 8 \
  --search-L 50,100,200
```

默认会复用已经完整存在的中间结果，适合大数据任务断点续跑；`--force` 会重新执行各阶段。若项目尚未编译，可加 `--build-projects`。当已有 CMake 缓存来自其他源码目录时，使用新的构建目录：

```bash
./tools/pca_diskann_pipeline.py all \
  --data-dir /data/sift --dataset sift \
  --navi-dim 128 --pq-chunks 32 \
  --build-projects \
  --diskann-build-dir DiskANN/build-pipeline \
  --skipdisk-build-dir SkipDisk/build-pipeline
```

也可单独运行 `build` 或 `search` 阶段。没有 truth 文件时查询仍可运行，但不会输出 recall；加 `--compute-truth` 会调用精确 KNN 工具生成真值。每次成功运行都会写入 `<index_prefix>_pipeline.json`，记录数据、索引和主要参数；可用 `--manifest PATH` 改到其他位置。

## 输入文件

通用文件：

- `QUERY.bin`：查询向量，DiskANN `.bin` 格式 `[uint32 n, uint32 d, float32 data...]`。
- `PCA_DIR/pcamean.bin`：PCA 均值。
- `PCA_DIR/3.bin`：PCA 投影矩阵。
- `PREFIX_data_sector.bin`：磁盘模式的向量数据。
- `PREFIX_navi_graph.index`：未量化 PCA 导航图，供 `disk` 和 `memory` 使用。
- `BASE.bin`：内存模式用于精确重排的原始向量。

`pq-memory` 额外需要：

- `PREFIX_navi_bit_graph.index`：量化 PCA 导航图及邻接表。
- `PREFIX_navi_pq_pivots.bin`：PCA 子空间 PQ 码本。
- `PREFIX_navi_pq_compressed.bin`：PCA 子空间 PQ 编码。

推荐由 `tools/pca_diskann_pipeline.py` 一次性生成；它在底层复用 DiskANN 构建器和 `index_partition` 转换工具。

## 运行

```text
search_pca_index <disk|memory|pq-memory> <index_prefix> <query.bin> <pca_dir> \
  <truth.bin|-> <base.bin|-> <K> <beam_width> <loader_threads> \
  <L1[,L2,...]> [L3 ...]
```

示例：

```bash
# PCA 磁盘版：重排向量从 SSD 读取，base 参数用 -
SkipDisk/build/tests/search_pca_index \
  disk /data/index/diskann_sift /data/sift_query.bin /data/pca \
  /data/sift_groundtruth.bin - 10 32 8 50,100,200

# PCA 内存版：原始向量预加载到内存
SkipDisk/build/tests/search_pca_index \
  memory /data/index/diskann_sift /data/sift_query.bin /data/pca \
  /data/sift_groundtruth.bin /data/sift_base.bin 10 32 8 50,100,200

# PCA 后 PQ 量化版：PQ 用于图遍历，原始内存向量用于精确重排
SkipDisk/build/tests/search_pca_index \
  pq-memory /data/index/diskann_sift /data/sift_query.bin /data/pca \
  /data/sift_groundtruth.bin /data/sift_base.bin 10 32 8 50,100,200
```

不计算 recall 时将 truth 参数设为 `-`。所有 `L` 必须大于或等于 `K`。`loader_threads` 只用于索引加载和查询缓冲区初始化；三种模式的查询循环均为串行；`AvgLat` 使用整个查询循环的 wall-clock 时间除以查询数。

## 数据流

```text
query.bin
   │
   ├── 减 PCA 均值并乘投影矩阵
   │
   ├── disk ────── PCA 下界遍历 ── SSD 读取候选 ── 精确重排
   ├── memory ──── PCA 下界遍历 ── 内存原向量 ──── 精确重排
   └── pq-memory ─ PCA+PQ 遍历 ─── 内存原向量 ──── 精确重排
```

## Citation

如果本仓库代码或论文思路对你的研究有所帮助，欢迎引用以下论文：

```bibtex
@article{song2025skipcomputing,
  author    = {Ziwen Song and Bin Wang and Xiaochun Yang},
  title     = {Accelerating High-Dimensional ANN Search via Skipping Redundant Distance Computations},
  journal   = {Proceedings of the ACM on Management of Data},
  volume    = {3},
  number    = {6},
  pages     = {1--29},
  year      = {2025},
  month     = dec,
  publisher = {ACM},
  doi       = {10.1145/3769753},
  url       = {https://doi.org/10.1145/3769753}
}

@misc{song2026skipdisk,
  author        = {Ziwen Song and Bin Wang and Xiaochun Yang and Junhua Zhang},
  title         = {Low-Latency Out-of-Core ANN Search in High-Dimensional Space},
  year          = {2026},
  eprint        = {2605.05787},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DB},
  url           = {https://arxiv.org/abs/2605.05787}
}
```
