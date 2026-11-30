"""Decompose Burgers multi-viscosity errors by time, space, and frequency."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from burgers_common import NU
from conditional_fno_burgers import ConditionalFNO1d
from coord_attention_operator import CoordAttentionOperator, OperatorConfig


ROOT = Path(__file__).resolve().parent.parent
DATA_001 = ROOT / "datasets" / "pdebench_burgers_official"
DATA_01 = ROOT / "datasets" / "external" / "burgers_nu0.1_full"
PG_CHECKPOINT = (
    ROOT
    / "experiments"
    / "burgers_multiviscosity"
    / "nu001_01_s7_spectral_gain_ft2k"
    / "model.pt"
)
FNO_CHECKPOINT = (
    ROOT
    / "experiments"
    / "burgers_multiviscosity"
    / "conditional_fno_s7_24k"
    / "model.pt"
)


def load_pg(path: Path, device: torch.device) -> CoordAttentionOperator:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    valid = set(OperatorConfig.__dataclass_fields__)
    config = {
        key: value
        for key, value in checkpoint["operator"].items()
        if key in valid
    }
    model = CoordAttentionOperator(OperatorConfig(**config)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def load_fno(path: Path, device: torch.device) -> ConditionalFNO1d:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = ConditionalFNO1d(
        config["modes"],
        config["width"],
        config["layers"],
        101,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def predict_pg(
    model: CoordAttentionOperator,
    fields: np.ndarray,
    viscosity: float,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    outputs = []
    with torch.no_grad():
        for start in range(0, fields.shape[0], batch_size):
            batch = torch.from_numpy(
                np.array(fields[start : start + batch_size, :, :, 0])
            ).to(device)
            labels = torch.full(
                (batch.size(0),),
                viscosity,
                device=device,
            )
            outputs.append(model.forward_grid(batch[:, :, 0], labels).cpu())
    return torch.cat(outputs).numpy()


def predict_fno(
    model: ConditionalFNO1d,
    fields: np.ndarray,
    viscosity: float,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    outputs = []
    with torch.no_grad():
        for start in range(0, fields.shape[0], batch_size):
            batch = torch.from_numpy(
                np.array(fields[start : start + batch_size, :, :, 0])
            ).to(device)
            labels = torch.full(
                (batch.size(0),),
                viscosity,
                device=device,
            )
            outputs.append(model(batch[:, :, 0], labels).cpu())
    return torch.cat(outputs).numpy()


def decompose(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict:
    error = prediction - target
    per_sample = np.sqrt(
        np.sum(error**2, axis=(1, 2))
        / np.maximum(np.sum(target**2, axis=(1, 2)), 1.0e-12)
    )
    time_error = np.sum(error**2, axis=(0, 1))
    time_energy = np.sum(target**2, axis=(0, 1))
    space_error = np.sum(error**2, axis=(0, 2))
    space_energy = np.sum(target**2, axis=(0, 2))
    pred_spectrum = np.fft.rfft(prediction, axis=1)
    target_spectrum = np.fft.rfft(target, axis=1)
    spectrum_error = np.sum(
        np.abs(pred_spectrum - target_spectrum) ** 2,
        axis=(0, 2),
    )
    spectrum_energy = np.sum(np.abs(target_spectrum) ** 2, axis=(0, 2))
    return {
        "mean_relative_l2": float(per_sample.mean()),
        "median_relative_l2": float(np.median(per_sample)),
        "p90_relative_l2": float(np.quantile(per_sample, 0.9)),
        "time_relative_rms": np.sqrt(
            time_error / np.maximum(time_energy, 1.0e-12)
        ).tolist(),
        "space_relative_rms": np.sqrt(
            space_error / np.maximum(space_energy, 1.0e-12)
        ).tolist(),
        "frequency_relative_rms": np.sqrt(
            spectrum_error / np.maximum(spectrum_energy, 1.0e-12)
        ).tolist(),
        "frequency_error_share": (
            spectrum_error / spectrum_error.sum()
        ).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pg-checkpoint", type=Path, default=PG_CHECKPOINT)
    parser.add_argument("--fno-checkpoint", type=Path, default=FNO_CHECKPOINT)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=(
            ROOT
            / "analysis_plots_clean"
            / "multiviscosity_error_diagnostic.json"
        ),
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=(
            ROOT
            / "analysis_plots_clean"
            / "multiviscosity_error_diagnostic.png"
        ),
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pg = load_pg(args.pg_checkpoint, device)
    fno = load_fno(args.fno_checkpoint, device)
    datasets = {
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
    }
    result = {"samples": args.samples, "tasks": {}}
    for name, (fields, viscosity) in datasets.items():
        target = np.array(fields[..., 0], dtype=np.float32, copy=True)
        pg_prediction = predict_pg(
            pg,
            fields,
            viscosity,
            device,
            args.batch_size,
        )
        fno_prediction = predict_fno(
            fno,
            fields,
            viscosity,
            device,
            args.batch_size,
        )
        result["tasks"][name] = {
            "pg": decompose(pg_prediction, target),
            "fno": decompose(fno_prediction, target),
        }
        print(name, result["tasks"][name], flush=True)

    args.output_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    time = np.linspace(0.0, 2.0, 101)
    for row, name in enumerate(("nu0.01", "nu0.1")):
        for model_name, color in (("pg", "#087F8C"), ("fno", "#D97706")):
            values = result["tasks"][name][model_name]
            axes[row, 0].plot(
                time,
                values["time_relative_rms"],
                label=model_name.upper(),
                color=color,
                linewidth=1.8,
            )
            frequency_rms = np.asarray(values["frequency_relative_rms"])
            axes[row, 1].semilogy(
                np.arange(len(frequency_rms)),
                frequency_rms,
                label=model_name.upper(),
                color=color,
                linewidth=1.8,
            )
        axes[row, 0].set_title(f"{name}: error by time")
        axes[row, 0].set_xlabel("t")
        axes[row, 0].set_ylabel("relative RMS")
        axes[row, 1].set_title(f"{name}: error by spatial frequency")
        axes[row, 1].set_xlabel("mode")
        axes[row, 1].set_ylabel("relative RMS")
        for axis in axes[row]:
            axis.grid(alpha=0.25)
            axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(args.output_plot, dpi=180)
    plt.close(figure)
    print(args.output_json.resolve())
    print(args.output_plot.resolve())


if __name__ == "__main__":
    main()
