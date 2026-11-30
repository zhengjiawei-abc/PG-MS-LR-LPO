"""Select the latent decoder grid length on dev without changing parameters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze_multiviscosity_errors import predict_pg
from burgers_common import NU, count_parameters, relative_l2
from coord_attention_operator import CoordAttentionOperator, OperatorConfig


ROOT = Path(__file__).resolve().parent.parent
DATA_001 = ROOT / "datasets" / "pdebench_burgers_official"
DATA_01 = ROOT / "datasets" / "external" / "burgers_nu0.1_full"
DEFAULT_CHECKPOINT = (
    ROOT
    / "experiments"
    / "burgers_multiviscosity"
    / "nu001_01_s7_spectral_gain_ft2k"
    / "model.pt"
)


def load_model(
    checkpoint_path: Path,
    grid_length: int,
    device: torch.device,
) -> CoordAttentionOperator:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    valid = set(OperatorConfig.__dataclass_fields__)
    config = {
        key: value
        for key, value in checkpoint["operator"].items()
        if key in valid
    }
    config["grid_length"] = grid_length
    model = CoordAttentionOperator(OperatorConfig(**config)).to(device)
    current = model.state_dict()
    compatible = {
        key: value
        for key, value in checkpoint["state_dict"].items()
        if key in current and current[key].shape == value.shape
    }
    model.load_state_dict(compatible, strict=False)
    return model.eval()


def evaluate(
    model: CoordAttentionOperator,
    tasks: dict,
    device: torch.device,
    batch_size: int,
) -> dict:
    scores = {}
    for name, (fields, viscosity) in tasks.items():
        prediction = predict_pg(
            model,
            fields,
            viscosity,
            device,
            batch_size,
        )
        target = torch.from_numpy(
            np.array(fields[..., 0], dtype=np.float32, copy=True)
        )
        scores[name] = relative_l2(torch.from_numpy(prediction), target)
    scores["score"] = 0.5 * (scores["nu0.01"] + scores["nu0.1"])
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--grid-lengths",
        type=int,
        nargs="+",
        default=[64, 96, 128, 192, 256],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT
            / "analysis_plots_clean"
            / "burgers_grid_length_sweep.json"
        ),
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = {
        "dev": {
            "nu0.01": (
                np.load(
                    DATA_001 / "burgers_nu0.01_dev.cache.npy",
                    mmap_mode="r",
                )[: args.samples],
                NU,
            ),
            "nu0.1": (
                np.load(DATA_01 / "dev.cache.npy", mmap_mode="r")[
                    : args.samples
                ],
                0.1,
            ),
        },
        "test": {
            "nu0.01": (
                np.load(
                    DATA_001 / "burgers_nu0.01_test.cache.npy",
                    mmap_mode="r",
                )[: args.samples],
                NU,
            ),
            "nu0.1": (
                np.load(DATA_01 / "test.cache.npy", mmap_mode="r")[
                    : args.samples
                ],
                0.1,
            ),
        },
    }
    history = []
    for length in args.grid_lengths:
        model = load_model(args.checkpoint, length, device)
        scores = evaluate(
            model,
            datasets["dev"],
            device,
            args.batch_size,
        )
        point = {
            "grid_length": length,
            "parameters": count_parameters(model),
            **scores,
        }
        history.append(point)
        print(point, flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    best = min(history, key=lambda point: point["score"])
    model = load_model(args.checkpoint, best["grid_length"], device)
    test = evaluate(
        model,
        datasets["test"],
        device,
        args.batch_size,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "samples_per_viscosity": args.samples,
        "selection": "mean dev L2 over both viscosities",
        "best_dev": best,
        "test": test,
        "dev_history": history,
    }
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
