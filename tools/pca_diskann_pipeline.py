#!/usr/bin/env python3
"""Build and search the retained SkipDisk PCA index variants end to end.

The input vector format is DiskANN's binary matrix format:
    uint32 rows, uint32 dimensions, followed by row-major float32 values.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


ALL_MODES = ("disk", "memory", "pq-memory")


class PipelineError(RuntimeError):
    pass


@dataclass(frozen=True)
class MatrixInfo:
    path: Path
    rows: int
    dims: int


@dataclass(frozen=True)
class Paths:
    repo: Path
    data_dir: Path
    output_dir: Path
    diskann_build_dir: Path
    skipdisk_build_dir: Path
    dataset: str
    index_stem: str

    @property
    def index_root(self) -> Path:
        return self.output_dir / self.index_stem

    @property
    def index_prefix(self) -> Path:
        return self.output_dir / f"{self.index_stem}_{self.dataset}"

    @property
    def transformed_base(self) -> Path:
        # index_partition currently requires this exact name.
        return self.output_dir / f"3{self.dataset}_base.bin"

    @property
    def pca_projection(self) -> Path:
        return self.output_dir / "3.bin"

    @property
    def pca_mean(self) -> Path:
        return self.output_dir / "pcamean.bin"

    @property
    def graph(self) -> Path:
        return Path(f"{self.index_prefix}_disk.index")

    @property
    def data_sector(self) -> Path:
        return Path(f"{self.index_prefix}_data_sector.bin")

    @property
    def navi_graph(self) -> Path:
        return Path(f"{self.index_prefix}_navi_graph.index")

    @property
    def navi_bit_graph(self) -> Path:
        return Path(f"{self.index_prefix}_navi_bit_graph.index")

    @property
    def navi_data(self) -> Path:
        return Path(f"{self.index_root}_{{navi_dim}}d_data.bin")

    @property
    def pq_pivots(self) -> Path:
        return Path(f"{self.index_prefix}_navi_pq_pivots.bin")

    @property
    def pq_compressed(self) -> Path:
        return Path(f"{self.index_prefix}_navi_pq_compressed.bin")

    @property
    def manifest(self) -> Path:
        return Path(f"{self.index_prefix}_pipeline.json")


def log(message: str) -> None:
    print(f"[pipeline] {message}", flush=True)


def run(command: Sequence[object], *, env: dict[str, str] | None = None) -> None:
    argv = [str(item) for item in command]
    log(f"run: {shlex.join(argv)}")
    subprocess.run(argv, check=True, env=env)


def matrix_info(path: Path, label: str) -> MatrixInfo:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise PipelineError(f"{label} does not exist: {path}")
    size = path.stat().st_size
    if size < 8:
        raise PipelineError(f"{label} is too small to be a DiskANN .bin file: {path}")
    with path.open("rb") as reader:
        rows, dims = struct.unpack("<II", reader.read(8))
    if rows == 0 or dims == 0:
        raise PipelineError(f"{label} has an invalid shape {rows}x{dims}: {path}")
    expected = 8 + rows * dims * np.dtype("<f4").itemsize
    if size != expected:
        raise PipelineError(
            f"{label} size mismatch: header says {rows}x{dims} float32 "
            f"({expected} bytes), file has {size} bytes: {path}"
        )
    return MatrixInfo(path, rows, dims)


def matrix_view(info: MatrixInfo, mode: str = "r") -> np.memmap:
    return np.memmap(
        info.path,
        dtype="<f4",
        mode=mode,
        offset=8,
        shape=(info.rows, info.dims),
        order="C",
    )


def write_matrix(path: Path, values: np.ndarray) -> None:
    values = np.asarray(values, dtype="<f4", order="C")
    if values.ndim != 2:
        raise PipelineError(f"cannot write a non-matrix value to {path}")
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with tmp.open("wb") as writer:
            writer.write(struct.pack("<II", values.shape[0], values.shape[1]))
            values.tofile(writer)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def require_outputs(outputs: Iterable[Path], stage: str) -> None:
    missing = [str(path) for path in outputs if not path.is_file()]
    if missing:
        raise PipelineError(f"{stage} did not create expected file(s): {', '.join(missing)}")


def skip_or_rebuild(outputs: Sequence[Path], stage: str, force: bool) -> bool:
    existing = [path for path in outputs if path.exists()]
    if force:
        return False
    if len(existing) == len(outputs):
        log(f"skip {stage}: output already exists")
        return True
    if existing:
        names = ", ".join(str(path) for path in existing)
        raise PipelineError(
            f"{stage} has partial output ({names}); remove it or rerun with --force"
        )
    return False


def fit_full_pca(
    base: MatrixInfo,
    sample_limit: int,
    chunk_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    sample_count = min(base.rows, sample_limit)
    if sample_count < base.dims:
        raise PipelineError(
            f"PCA needs at least dimension-count samples: got {sample_count} rows "
            f"for {base.dims} dimensions"
        )

    rng = np.random.default_rng(seed)
    if sample_count == base.rows:
        sample_ids = np.arange(base.rows, dtype=np.int64)
    else:
        # Sorting turns random memmap reads into mostly sequential reads.
        sample_ids = np.sort(rng.choice(base.rows, sample_count, replace=False))

    data = matrix_view(base)
    total = np.zeros(base.dims, dtype=np.float64)
    for start in range(0, sample_count, chunk_rows):
        block = np.asarray(data[sample_ids[start : start + chunk_rows]], dtype=np.float32)
        total += block.sum(axis=0, dtype=np.float64)
    mean = total / sample_count

    covariance = np.zeros((base.dims, base.dims), dtype=np.float64)
    mean32 = mean.astype(np.float32)
    for start in range(0, sample_count, chunk_rows):
        block = np.asarray(data[sample_ids[start : start + chunk_rows]], dtype=np.float32)
        centered = block - mean32
        covariance += (centered.T @ centered).astype(np.float64)
    covariance /= max(sample_count - 1, 1)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    projection = eigenvectors[:, order].astype(np.float32)
    # Resolve eigenvector sign ambiguity for reproducible output.
    maxima = np.argmax(np.abs(projection), axis=0)
    signs = np.sign(projection[maxima, np.arange(base.dims)])
    signs[signs == 0] = 1
    projection *= signs
    return mean32, projection, sample_count


def build_pca(
    paths: Paths,
    base: MatrixInfo,
    sample_limit: int,
    chunk_rows: int,
    seed: int,
    force: bool,
) -> None:
    outputs = [paths.pca_mean, paths.pca_projection, paths.transformed_base]
    if skip_or_rebuild(outputs, "PCA transform", force):
        mean = matrix_info(paths.pca_mean, "PCA mean")
        projection = matrix_info(paths.pca_projection, "PCA projection")
        transformed = matrix_info(paths.transformed_base, "PCA base")
        if (mean.rows, mean.dims) != (1, base.dims):
            raise PipelineError(f"PCA mean shape must be 1x{base.dims}")
        if (projection.rows, projection.dims) != (base.dims, base.dims):
            raise PipelineError(f"PCA projection shape must be {base.dims}x{base.dims}")
        if (transformed.rows, transformed.dims) != (base.rows, base.dims):
            raise PipelineError(
                f"PCA base shape must be {base.rows}x{base.dims}, got "
                f"{transformed.rows}x{transformed.dims}"
            )
        return

    log(f"fit full PCA from {min(base.rows, sample_limit)} sampled row(s)")
    started = time.monotonic()
    mean, projection, sample_count = fit_full_pca(base, sample_limit, chunk_rows, seed)
    write_matrix(paths.pca_mean, mean.reshape(1, -1))
    write_matrix(paths.pca_projection, projection)

    tmp = paths.transformed_base.with_name(
        f".{paths.transformed_base.name}.tmp-{os.getpid()}"
    )
    try:
        with tmp.open("wb") as writer:
            writer.write(struct.pack("<II", base.rows, base.dims))
            writer.truncate(8 + base.rows * base.dims * 4)
        transformed = np.memmap(
            tmp,
            dtype="<f4",
            mode="r+",
            offset=8,
            shape=(base.rows, base.dims),
            order="C",
        )
        source = matrix_view(base)
        for start in range(0, base.rows, chunk_rows):
            stop = min(start + chunk_rows, base.rows)
            block = np.asarray(source[start:stop], dtype=np.float32)
            transformed[start:stop] = (block - mean) @ projection
            if start == 0 or stop == base.rows or stop % (chunk_rows * 20) == 0:
                log(f"PCA transform: {stop}/{base.rows} rows")
        transformed.flush()
        del transformed
        os.replace(tmp, paths.transformed_base)
    finally:
        if tmp.exists():
            tmp.unlink()
    log(f"PCA finished in {time.monotonic() - started:.2f}s ({sample_count} samples)")


def executable_paths(paths: Paths) -> dict[str, Path]:
    return {
        "build_disk": paths.diskann_build_dir / "apps/build_disk_index",
        "build_pq": paths.diskann_build_dir / "apps/build_pq",
        "partition": paths.diskann_build_dir / "apps/utils/index_partition",
        "groundtruth": paths.skipdisk_build_dir / "tests/utils/compute_groundtruth",
        "search": paths.skipdisk_build_dir / "tests/search_pca_index",
    }


def ensure_executables(paths: Paths, build_projects: bool, jobs: int) -> dict[str, Path]:
    binaries = executable_paths(paths)
    if build_projects:
        run(["cmake", "-S", paths.repo / "DiskANN", "-B", paths.diskann_build_dir, "-DCMAKE_BUILD_TYPE=Release"])
        run([
            "cmake", "--build", paths.diskann_build_dir, "-j", jobs, "--target",
            "build_disk_index", "build_pq", "index_partition",
        ])
        run(["cmake", "-S", paths.repo / "SkipDisk", "-B", paths.skipdisk_build_dir, "-DCMAKE_BUILD_TYPE=Release"])
        run([
            "cmake", "--build", paths.skipdisk_build_dir, "-j", jobs, "--target",
            "search_pca_index", "compute_groundtruth",
        ])
    missing = [path for path in binaries.values() if not os.access(path, os.X_OK)]
    if missing:
        raise PipelineError(
            "required executable(s) missing; build the projects or pass --build-projects: "
            + ", ".join(str(path) for path in missing)
        )
    return binaries


def diskann_build_command(args: argparse.Namespace, binary: Path, data: Path, prefix: Path) -> list[object]:
    return [
        binary,
        "--data_type", "float",
        "--dist_fn", "l2",
        "--data_path", data,
        "--index_path_prefix", prefix,
        "-R", args.degree,
        "-L", args.build_l,
        "-B", args.search_memory_gb,
        "-M", args.build_memory_gb,
        "-T", args.build_threads,
    ]


def build_indexes(
    args: argparse.Namespace,
    paths: Paths,
    base: MatrixInfo,
    binaries: dict[str, Path],
    modes: Sequence[str],
) -> None:
    build_pca(paths, base, args.pca_samples, args.pca_chunk_rows, args.seed, args.force)

    if not skip_or_rebuild([paths.graph], "DiskANN graph", args.force):
        run(diskann_build_command(args, binaries["build_disk"], base.path, paths.index_prefix))
        require_outputs([paths.graph], "DiskANN graph build")

    # Both disk and memory modes read index metadata from *_data_sector.bin in load_pca_index().
    if any(mode in modes for mode in ("disk", "memory")) and not skip_or_rebuild(
        [paths.data_sector], "disk PCA data", args.force
    ):
        run([
            binaries["partition"], "2", paths.dataset, paths.index_root,
            f"{paths.output_dir}{os.sep}", args.navi_dim,
        ])
        require_outputs([paths.data_sector], "disk PCA data conversion")

    # Both non-PQ PCA variants use the same in-memory navigation graph.
    if any(mode in modes for mode in ("disk", "memory")) and not skip_or_rebuild(
        [paths.navi_graph], "PCA navigation graph", args.force
    ):
        run([
            binaries["partition"], "4", paths.dataset, paths.index_root,
            f"{paths.output_dir}{os.sep}", args.navi_dim,
        ])
        require_outputs([paths.navi_graph], "PCA navigation graph conversion")

    if "pq-memory" in modes:
        navi_data = Path(str(paths.navi_data).format(navi_dim=args.navi_dim))
        if not skip_or_rebuild([navi_data], "PCA navigation subspace", args.force):
            run([
                binaries["partition"], "1", paths.dataset, paths.index_root,
                f"{paths.output_dir}{os.sep}", args.navi_dim,
            ])
            require_outputs([navi_data], "PCA navigation subspace split")

        pq_outputs = [paths.pq_pivots, paths.pq_compressed]
        if not skip_or_rebuild(pq_outputs, "PCA PQ index", args.force):
            command = diskann_build_command(
                args, binaries["build_pq"], navi_data, Path(f"{paths.index_prefix}_navi")
            )
            command.extend(["--PQ_chunks", args.pq_chunks])
            run(command)
            require_outputs(pq_outputs, "PCA PQ build")

        if not skip_or_rebuild([paths.navi_bit_graph], "quantized navigation graph", args.force):
            run([
                binaries["partition"], "3", paths.dataset, paths.index_root,
                f"{paths.output_dir}{os.sep}", args.navi_dim,
            ])
            require_outputs([paths.navi_bit_graph], "quantized navigation graph conversion")


def resolve_truth(
    args: argparse.Namespace,
    paths: Paths,
    base: MatrixInfo,
    query: MatrixInfo,
    binaries: dict[str, Path],
) -> Path | None:
    if args.truth:
        truth = args.truth.expanduser().resolve()
    else:
        candidate = paths.data_dir / f"{paths.dataset}_groundtruth.bin"
        truth = candidate if candidate.is_file() else None

    if args.compute_truth:
        truth = truth or (paths.output_dir / f"{paths.dataset}_groundtruth.bin")
        if args.force or not truth.is_file():
            run([binaries["groundtruth"], "float", base.path, query.path, args.k, truth])
        require_outputs([truth], "ground-truth computation")
    elif truth is not None and not truth.is_file():
        raise PipelineError(f"truth file does not exist: {truth}")
    return truth


def search(
    args: argparse.Namespace,
    paths: Paths,
    base: MatrixInfo,
    query: MatrixInfo,
    truth: Path | None,
    binaries: dict[str, Path],
    modes: Sequence[str],
) -> None:
    truth_arg: object = truth if truth is not None else "-"
    l_values = ",".join(str(value) for value in args.search_l)
    for mode in modes:
        required = [paths.pca_mean, paths.pca_projection]
        if mode == "disk":
            required.extend([paths.data_sector, paths.navi_graph])
            base_arg: object = "-"
        elif mode == "memory":
            required.extend([paths.data_sector, paths.navi_graph])
            base_arg = base.path
        else:
            required.extend([paths.navi_bit_graph, paths.pq_pivots, paths.pq_compressed])
            base_arg = base.path
        require_outputs(required, f"{mode} search prerequisite check")
        log(f"search mode={mode} pca_mode={args.pca_mode} online_pca={args.online_pca} (query loop is serial)")
        cmd: list[object] = [binaries["search"], "--pca-mode", args.pca_mode]
        if args.online_pca:
            cmd.append("--online-pca")
        cmd.extend([
            mode, paths.index_prefix, query.path,
            paths.output_dir, truth_arg, base_arg, args.k, args.beam_width,
            args.loader_threads, l_values,
        ])
        run(cmd)


def parse_modes(value: str) -> list[str]:
    modes: list[str] = []
    for item in value.split(","):
        mode = item.strip()
        if mode not in ALL_MODES:
            raise argparse.ArgumentTypeError(
                f"unknown mode {mode!r}; choose from {','.join(ALL_MODES)}"
            )
        if mode not in modes:
            modes.append(mode)
    if not modes:
        raise argparse.ArgumentTypeError("at least one mode is required")
    return modes


def parse_l_values(value: str) -> list[int]:
    try:
        result = [int(item) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("search L must be comma-separated integers") from error
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("search L values must be positive")
    return result


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Read float32 .bin data, build DiskANN/PCA indexes, and run serial SkipDisk searches."
    )
    result.add_argument("stage", choices=("all", "build", "search"), nargs="?", default="all")
    result.add_argument("--data-dir", type=Path, required=True, help="directory containing DATASET_base.bin/query.bin")
    result.add_argument("--dataset", required=True, help="dataset name used in input and index filenames")
    result.add_argument("--base", type=Path, help="override DATASET_base.bin")
    result.add_argument("--query", type=Path, help="override DATASET_query.bin")
    result.add_argument("--truth", type=Path, help="optional ground-truth file")
    result.add_argument("--output-dir", type=Path, help="index/PCA output directory (default: data-dir)")
    result.add_argument("--manifest", type=Path, help="override pipeline JSON output path")
    result.add_argument("--diskann-build-dir", type=Path, help="DiskANN CMake build directory")
    result.add_argument("--skipdisk-build-dir", type=Path, help="SkipDisk CMake build directory")
    result.add_argument("--index-stem", default="diskann", help="index filename stem (default: diskann)")
    result.add_argument("--modes", type=parse_modes, default=list(ALL_MODES), help="comma-separated disk,memory,pq-memory")
    result.add_argument("--navi-dim", type=positive_int, default=512, help="PCA dimensions used for graph traversal")
    result.add_argument("--pq-chunks", type=positive_int, default=128)
    result.add_argument("--pca-samples", type=positive_int, default=2_000_000)
    result.add_argument("--pca-chunk-rows", type=positive_int, default=4096)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("-R", "--degree", type=positive_int, default=64)
    result.add_argument("--build-L", dest="build_l", type=positive_int, default=100)
    result.add_argument("--search-memory-gb", type=float, default=3.0)
    result.add_argument("--build-memory-gb", type=float, default=100.0)
    result.add_argument("--build-threads", type=positive_int, default=16)
    result.add_argument("-K", "--k", type=positive_int, default=10)
    result.add_argument("--beam-width", type=positive_int, default=4)
    result.add_argument("--loader-threads", type=positive_int, default=4)
    result.add_argument("--search-L", dest="search_l", type=parse_l_values, default=[50, 100, 200])
    result.add_argument(
        "--pca-mode",
        choices=("eigen-full", "eigen-trunc", "blas-full", "blas-trunc", "simd-trunc", "bf16-trunc"),
        default="simd-trunc",
        help="query PCA projection implementation (default: simd-trunc)",
    )
    result.add_argument(
        "--online-pca",
        action="store_true",
        help="run query PCA projection inside the timed search loop for end-to-end latency",
    )
    result.add_argument("--compute-truth", action="store_true", help="compute exact K-NN truth before search")
    result.add_argument("--force", action="store_true", help="rebuild outputs even if they exist")
    result.add_argument("--build-projects", action="store_true", help="configure and compile both CMake projects before running")
    result.add_argument("--jobs", type=positive_int, default=max(1, os.cpu_count() or 1))
    return result


def validate_args(args: argparse.Namespace, base: MatrixInfo, query: MatrixInfo | None) -> None:
    if "/" in args.dataset or args.dataset in (".", ".."):
        raise PipelineError("dataset must be a filename-safe name, not a path")
    if "/" in args.index_stem or args.index_stem in (".", ".."):
        raise PipelineError("index-stem must be a filename-safe name, not a path")
    if args.degree > 64:
        raise PipelineError("index_partition stores at most 64 neighbors; degree must be <= 64")
    if args.navi_dim > base.dims:
        raise PipelineError(f"navi-dim {args.navi_dim} exceeds base dimension {base.dims}")
    if "pq-memory" in args.modes and args.pq_chunks > args.navi_dim:
        raise PipelineError("pq-chunks cannot exceed navi-dim")
    if args.k > base.rows:
        raise PipelineError(f"K={args.k} exceeds base row count {base.rows}")
    if any(value < args.k for value in args.search_l):
        raise PipelineError("every search-L value must be >= K")
    if args.search_memory_gb <= 0 or args.build_memory_gb <= 0:
        raise PipelineError("DiskANN memory budgets must be positive")
    if query is not None and query.dims != base.dims:
        raise PipelineError(
            f"base/query dimension mismatch: {base.dims} versus {query.dims}"
        )


def write_manifest(
    args: argparse.Namespace,
    paths: Paths,
    manifest: Path,
    base: MatrixInfo,
    query: MatrixInfo | None,
    truth: Path | None,
) -> None:
    payload = {
        "dataset": paths.dataset,
        "base": str(base.path),
        "query": str(query.path) if query else None,
        "truth": str(truth) if truth else None,
        "index_prefix": str(paths.index_prefix),
        "modes": args.modes,
        "shape": {"rows": base.rows, "dims": base.dims},
        "navi_dim": args.navi_dim,
        "pq_chunks": args.pq_chunks,
        "degree": args.degree,
        "build_L": args.build_l,
        "search_L": args.search_l,
        "K": args.k,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    tmp = manifest.with_name(f".{manifest.name}.tmp-{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, manifest)
    finally:
        if tmp.exists():
            tmp.unlink()


def main() -> int:
    args = parser().parse_args()
    repo = Path(__file__).resolve().parents[1]
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = (args.output_dir or data_dir).expanduser().resolve()
    diskann_build_dir = (args.diskann_build_dir or repo / "DiskANN/build").expanduser().resolve()
    skipdisk_build_dir = (args.skipdisk_build_dir or repo / "SkipDisk/build").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = Paths(
        repo, data_dir, output_dir, diskann_build_dir, skipdisk_build_dir,
        args.dataset, args.index_stem,
    )

    base_path = (args.base or data_dir / f"{args.dataset}_base.bin").expanduser().resolve()
    query_path = (args.query or data_dir / f"{args.dataset}_query.bin").expanduser().resolve()
    base = matrix_info(base_path, "base data")
    query = matrix_info(query_path, "query data") if args.stage in ("all", "search") else None
    validate_args(args, base, query)
    binaries = ensure_executables(paths, args.build_projects, args.jobs)

    log(f"dataset={args.dataset} base={base.rows}x{base.dims} modes={','.join(args.modes)}")
    if args.stage in ("all", "build"):
        build_indexes(args, paths, base, binaries, args.modes)

    truth: Path | None = None
    if args.stage in ("all", "search"):
        assert query is not None
        truth = resolve_truth(args, paths, base, query, binaries)
        search(args, paths, base, query, truth, binaries, args.modes)

    manifest = (args.manifest or paths.manifest).expanduser().resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(args, paths, manifest, base, query, truth)
    log(f"done; manifest: {manifest}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (PipelineError, subprocess.CalledProcessError) as error:
        print(f"[pipeline] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
