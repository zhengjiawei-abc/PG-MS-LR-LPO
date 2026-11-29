"""Fetch a PDEBench Burgers split from HTTP ranges or a local HDF5 file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from http_hdf5 import open_http_hdf5


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url")
    source.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--t-stride", type=int, default=2)
    parser.add_argument("--x-stride", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--http-block-mb", type=float, default=1.0)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.checkpoint_dir or (
        args.output.parent / f"{args.output.stem}.parts"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if args.input:
        import h5py

        source_file = h5py.File(args.input, "r")
        source_label = str(args.input)
    else:
        source_file = open_http_hdf5(
            args.url,
            block_size=max(1, int(args.http_block_mb * 1024 * 1024)),
        )
        source_label = args.url
    with source_file as data:
        tensor = data["tensor"]
        source_shape = list(tensor.shape)
        time = np.asarray(data["t-coordinate"][...], dtype=np.float32)
        x = np.asarray(data["x-coordinate"][...], dtype=np.float32)
        stop_all = args.start + args.samples
        for start in range(args.start, stop_all, args.batch_size):
            stop = min(start + args.batch_size, stop_all)
            part = checkpoint_dir / (
                f"field_{start:05d}_{stop:05d}"
                f"_t{args.t_stride}_x{args.x_stride}.npy"
            )
            if part.exists():
                print(f"reused {stop - args.start}/{args.samples}", flush=True)
                continue
            raw = np.asarray(tensor[start:stop], dtype=np.float32)
            selected = raw[:, :: args.t_stride, :: args.x_stride]
            selected = selected.transpose(0, 2, 1)[..., None]
            np.save(part, selected)
            print(f"fetched {stop - args.start}/{args.samples}", flush=True)
        attributes = {
            key: float(value)
            for key, value in data.attrs.items()
            if np.isscalar(value)
        }

    parts = [
        checkpoint_dir
        / f"field_{start:05d}_{min(start + args.batch_size, stop_all):05d}"
        f"_t{args.t_stride}_x{args.x_stride}.npy"
        for start in range(args.start, stop_all, args.batch_size)
    ]
    missing = [str(part) for part in parts if not part.exists()]
    if missing:
        raise RuntimeError(f"missing checkpoint parts: {missing[:3]}")
    first = np.load(parts[0], mmap_mode="r")
    merged_path = args.output.parent / f"{args.output.stem}.merged.npy"
    merged = np.lib.format.open_memmap(
        merged_path,
        mode="w+",
        dtype=np.float32,
        shape=(args.samples, *first.shape[1:]),
    )
    offset = 0
    for part in parts:
        values = np.load(part, mmap_mode="r")
        merged[offset : offset + values.shape[0]] = values
        offset += values.shape[0]
    merged.flush()
    sample_count = int(merged.shape[0])
    output_shape = list(merged.shape[1:])
    np.savez(args.output, fields=merged)
    del first
    del merged
    merged_path.unlink(missing_ok=True)
    metadata = {
        "source": source_label,
        "source_shape": source_shape,
        "samples": sample_count,
        "source_start": args.start,
        "output_shape": output_shape,
        "checkpoint_dir": str(checkpoint_dir),
        "http_block_mb": args.http_block_mb,
        "time_range": [float(time[0]), float(time[-1])],
        "x_range": [float(x[0]), float(x[-1])],
        "downsample": {
            "t_stride": args.t_stride,
            "x_stride": args.x_stride,
        },
        "attributes": attributes,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
