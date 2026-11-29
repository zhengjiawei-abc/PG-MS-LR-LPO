"""Convert [N, X, T, 1] NPZ fields into project parquet splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def nested_tensor(values: np.ndarray) -> pa.FixedSizeListArray:
    values = np.ascontiguousarray(values, dtype=np.float32)
    flattened = pa.array(values.reshape(-1), type=pa.float32())
    channels = pa.FixedSizeListArray.from_arrays(flattened, values.shape[3])
    time = pa.FixedSizeListArray.from_arrays(channels, values.shape[2])
    return pa.FixedSizeListArray.from_arrays(time, values.shape[1])


def write_split(
    fields: np.ndarray,
    output: Path,
    parameters: str,
    batch_size: int,
) -> None:
    schema = pa.schema(
        [
            pa.field("parameters", pa.string()),
            pa.field(
                "tensor",
                pa.list_(
                    pa.list_(
                        pa.list_(pa.float32(), fields.shape[3]),
                        fields.shape[2],
                    ),
                    fields.shape[1],
                ),
            ),
        ]
    )
    with pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for start in range(0, len(fields), batch_size):
            batch = fields[start : start + batch_size]
            table = pa.Table.from_arrays(
                [
                    pa.array(
                        [parameters] * len(batch),
                        type=pa.string(),
                    ),
                    nested_tensor(batch),
                ],
                schema=schema,
            )
            writer.write_table(table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--parameters", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source_dir": str(args.input_dir),
        "prefix": args.prefix,
        "parameters": args.parameters,
        "splits": {},
    }
    for split in ("train", "dev", "test"):
        with np.load(
            args.input_dir / f"{split}.npz",
            allow_pickle=False,
        ) as data:
            fields = np.asarray(data["fields"], dtype=np.float32)
        output = args.output_dir / f"{args.prefix}_{split}.parquet"
        write_split(fields, output, args.parameters, args.batch_size)
        metadata["splits"][split] = {
            "path": str(output),
            "samples": int(fields.shape[0]),
            "shape": list(fields.shape),
        }
        print(f"{split}: {fields.shape}", flush=True)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
