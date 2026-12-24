# DemoCodeForSkipSeries (SkipComputing & SkipDisk Demo)

This repository provides an open-source demo implementation of the core ideas behind the following two papers:

- **SkipComputing**: Ziwen Song, Bin Wang, and Xiaochun Yang. *Accelerating High-Dimensional ANN Search via Skipping Redundant Distance Computations*. *Proceedings of the ACM on Management of Data (PACMMOD)*, Vol. 3, No. 6, pp. 1–29, Dec. 2025. [[DOI](https://doi.org/10.1145/3769753)]
- **SkipDisk**: Ziwen Song, Bin Wang, Xiaochun Yang, and Junhua Zhang. *Low-Latency Out-of-Core ANN Search in High-Dimensional Space*. arXiv:2605.05787, May 2026. [[arXiv](https://arxiv.org/abs/2605.05787)]

> **Note**: Because the authors' full research codebase still involves ongoing and unpublished work, this repository releases a clean, self-contained demo covering the core **PCA-guided navigation and redundant distance / disk I/O skipping** search paths (`disk`, `memory`, and `pq-memory`). It is intended to help researchers and practitioners reproduce the core workflow and build additional components from the papers on top of it.

---

## Included Search Modes

`DiskANN/` is used to build the Vamana graph index, PCA navigation data, and PQ data; `SkipDisk/` loads the index and executes search.

| Mode | Graph Traversal Distance | Candidate Reranking Source | SSD Query I/O |
|---|---|---|---|
| `disk` | In-memory PCA navigation vectors (prefix distance as lower bound) | Disk vectors read from `*_data_sector.bin` | Yes |
| `memory` | In-memory PCA navigation vectors (prefix distance as lower bound) | Original vectors preloaded from `base.bin` | No |
| `pq-memory` | PQ codes and codebooks trained on the PCA subspace | Original vectors preloaded from `base.bin` | No |

Corresponding implementations:

- `SkipDisk/src/search/skipdisk_pca_search.cpp`
- `SkipDisk/src/search/pca_memory_search.cpp`
- `SkipDisk/src/search/pca_pq_memory_search.cpp`

All three modes share the unified CLI entry point `SkipDisk/tests/search_pca_index.cpp`.

## Directory Structure

```text
.
├── DiskANN/                     # Graph index, PCA data, and PQ builders
├── SkipDisk/
│   ├── include/                 # Shared index and distance interfaces
│   ├── src/search/              # The three PCA search modes and base search routines
│   ├── tests/search_pca_index.cpp
│   └── tests/utils/             # Data format and ground-truth utilities
├── tools/
│   └── pca_diskann_pipeline.py  # End-to-end build & search pipeline
└── README.md
```

`beam_search.cpp` and `pipe_search.cpp` are base search routines required by the dynamic index module and are not exposed as PCA experimental modes in the unified CLI.

## Build

Requirements: Ubuntu 22.04+, C++17, OpenMP, BLAS/MKL, tcmalloc (`libgoogle-perftools-dev`), Boost (`libboost-program-options-dev`), Python 3, NumPy, and `SkipDisk/third_party/liburing`.

After cloning the repository, build the bundled `liburing` (or use system `liburing-dev`), then build `DiskANN` and `SkipDisk`:

```bash
# 1. Build liburing
cd SkipDisk/third_party/liburing
./configure && make -j
cd ../../..

# 2. Build DiskANN (graph index, PQ, and navigation graph conversion tools)
cmake -S DiskANN -B DiskANN/build -DCMAKE_BUILD_TYPE=Release
cmake --build DiskANN/build -j --target build_disk_index build_pq index_partition

# 3. Build SkipDisk (search executable and ground-truth utility)
cmake -S SkipDisk -B SkipDisk/build -DCMAKE_BUILD_TYPE=Release
cmake --build SkipDisk/build -j --target search_pca_index compute_groundtruth
```

The search executable is generated at:

```text
SkipDisk/build/tests/search_pca_index
```

## End-to-End Build and Search Pipeline

`tools/pca_diskann_pipeline.py` provides a standalone end-to-end entry point that runs the following stages in order:

1. Validate and read DiskANN `float32 .bin` datasets;
2. Fit full PCA in chunks and generate `pcamean.bin`, `3.bin`, and PCA-transformed base vectors;
3. Build the DiskANN Vamana graph on the original vectors;
4. Generate disk PCA data, in-memory PCA navigation graph, and/or PCA+PQ index according to the selected modes;
5. Optionally compute exact ground truth;
6. Run `disk`, `memory`, and/or `pq-memory` search serially.

Example end-to-end run (replace `/path/to/data` and `<dataset>` with your dataset directory and name):

```bash
./tools/pca_diskann_pipeline.py all \
  --data-dir /path/to/data \
  --dataset <dataset> \
  --modes disk,memory,pq-memory \
  --navi-dim 512 --pq-chunks 128 \
  -R 64 --build-L 100 \
  -K 10 --beam-width 4 --loader-threads 8 \
  --search-L 50,100,200 \
  --pca-mode simd-trunc --online-pca
```

By default, completed intermediate artifacts are reused automatically to support resuming large runs; pass `--force` to rebuild all stages. If the C++ projects have not been compiled yet, pass `--build-projects`. When an existing CMake cache comes from a different source directory, specify fresh build directories:

```bash
./tools/pca_diskann_pipeline.py all \
  --data-dir /data/sift --dataset sift \
  --navi-dim 128 --pq-chunks 32 \
  --build-projects \
  --diskann-build-dir DiskANN/build-pipeline \
  --skipdisk-build-dir SkipDisk/build-pipeline
```

You can also run only the `build` or `search` stage. Search can run without a ground-truth file (recall will be omitted); pass `--compute-truth` to generate exact K-NN ground truth automatically. Each successful run writes a manifest to `<index_prefix>_pipeline.json` (override with `--manifest PATH`).

## Input Files

Common files:

- `QUERY.bin`: Query vectors in DiskANN `.bin` format (`[uint32 n, uint32 d, float32 data...]`).
- `PCA_DIR/pcamean.bin`: PCA mean vector.
- `PCA_DIR/3.bin`: PCA projection matrix.
- `PREFIX_data_sector.bin`: Sector-aligned PCA vector data and index metadata.
- `PREFIX_navi_graph.index`: Unquantized PCA navigation graph used by `disk` and `memory` modes.
- `BASE.bin`: Original base vectors preloaded in memory for exact reranking in memory modes.

Additional files required by `pq-memory`:

- `PREFIX_navi_bit_graph.index`: Quantized PCA navigation graph and adjacency lists.
- `PREFIX_navi_pq_pivots.bin`: PQ codebooks trained on the PCA navigation subspace.
- `PREFIX_navi_pq_compressed.bin`: PQ codes on the PCA navigation subspace.

Using `tools/pca_diskann_pipeline.py` is recommended to generate all files automatically via the DiskANN builders and `index_partition`.

## Running Search Directly

```text
search_pca_index [--pca-mode <scheme>] [--online-pca] \
  <disk|memory|pq-memory> <index_prefix> <query.bin> <pca_dir> \
  <truth.bin|-> <base.bin|-> <K> <beam_width> <loader_threads> \
  <L1[,L2,...]> [L3 ...]
```

### Query PCA Projection Options (`--pca-mode` / `--online-pca`)

In `memory` and `pq-memory` modes, graph traversal uses only the first `navi_dim` projected dimensions while exact reranking uses the original raw vectors, so query projection can be truncated to $D \times d_{\text{navi}}$ without any accuracy loss (`disk` mode automatically retains all $D$ dimensions because SSD vectors are stored in rotated PCA space).

| `--pca-mode` | Precision & Backend | Projected Dims (`memory`/`pq-memory`) | Fused Bias ($-\mu P$) | Notes |
|---|---|---|---|---|
| `eigen-full` | Eigen FP64 | Full $D$ | No | Original baseline |
| `eigen-trunc` | Eigen FP64 | $d_{\text{navi}}$ | No | Truncated baseline |
| `blas-full` | CBLAS/MKL FP32 | Full $D$ | Yes | Full FP32 BLAS (use `MKL_NUM_THREADS=1` for single-thread serving) |
| `blas-trunc` | CBLAS/MKL FP32 | $d_{\text{navi}}$ | Yes | Truncated FP32 BLAS |
| `simd-trunc` *(default)* | AVX-512 FP32 (128-col strip FMA) | $d_{\text{navi}}$ | Yes | Lossless, fastest exact single-query projection |
| `bf16-trunc` | AVX-512 BF16 weights + FP32 FMA | $d_{\text{navi}}$ | Yes | Half projection-matrix cache footprint |

- **`--online-pca`**: When passed, runs per-query `project_one()` inside the timed search loop so `QPS` and `AvgLat(us)` measure true end-to-end online latency (PCA projection + graph traversal + exact reranking). Without `--online-pca`, queries are pre-projected in batch before the `L` sweep (both `batch_proj_us/q` and `online_proj_us/q` are always reported in the `[PCA]` summary line).
- Both `--pca-mode` and `--online-pca` are also supported by `tools/pca_diskann_pipeline.py`.

Examples:

```bash
# Disk PCA mode: rerank candidates read from SSD (pass - for base.bin)
SkipDisk/build/tests/search_pca_index \
  disk /data/index/diskann_sift /data/sift_query.bin /data/pca \
  /data/sift_groundtruth.bin - 10 32 8 50,100,200

# In-memory PCA mode with AVX-512 truncated projection included in end-to-end latency
SkipDisk/build/tests/search_pca_index \
  --pca-mode simd-trunc --online-pca \
  memory /data/index/diskann_sift /data/sift_query.bin /data/pca \
  /data/sift_groundtruth.bin /data/sift_base.bin 10 32 8 50,100,200

# In-memory PCA+PQ mode comparing BF16 truncated projection
SkipDisk/build/tests/search_pca_index \
  --pca-mode bf16-trunc --online-pca \
  pq-memory /data/index/diskann_sift /data/sift_query.bin /data/pca \
  /data/sift_groundtruth.bin /data/sift_base.bin 10 32 8 50,100,200
```

Set `<truth.bin|->` to `-` to skip recall evaluation. Every `L` must satisfy `L >= K`. `loader_threads` is used only for index loading and query buffer initialization; the query loop itself runs serially in all three modes, and `AvgLat(us)` reports wall-clock time over the query loop divided by the number of queries.

## Data Flow

```text
query.bin
   │
   ├── Subtract PCA mean & multiply by projection matrix
   │
   ├── disk ────── PCA lower-bound traversal ── Read candidates from SSD ── Exact reranking
   ├── memory ──── PCA lower-bound traversal ── In-memory base vectors ─── Exact reranking
   └── pq-memory ─ PCA+PQ traversal ─────────── In-memory base vectors ─── Exact reranking
```

## Citation

If you find this repository or our papers helpful in your research, please consider citing:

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
