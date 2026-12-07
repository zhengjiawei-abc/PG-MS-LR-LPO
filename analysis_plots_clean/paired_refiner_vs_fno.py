"""Paired sample-level comparison: PG refiner seeds vs Conditional FNO seeds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from adaptive_physics_burgers import viscosity_tasks
from conditional_fno_burgers import ConditionalFNO1d
from coord_attention_operator import CoordAttentionOperator, OperatorConfig


PG_RUNS = [
    "refiner_task20_pde20_h32k7_2k",
    "refiner_h32k7_s2_2k",
    "refiner_h32k7_s3_2k",
]
FNO_RUNS = [
    "conditional_fno_s7_24k",
    "conditional_fno_s11_24k",
    "conditional_fno_s23_24k",
]


def relative_l2_per_sample(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> np.ndarray:
    error = torch.linalg.vector_norm(
        (prediction - target).flatten(1),
        dim=1,
    )
    scale = torch.linalg.vector_norm(
        target.flatten(1),
        dim=1,
    ).clamp_min(1.0e-8)
    return (error / scale).numpy()


def predict_pg(
    model: CoordAttentionOperator,
    fields,
    viscosity: float,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, fields.shape[0], 64):
            batch = torch.from_numpy(
                np.array(fields[start : start + 64], dtype=np.float32, copy=True)
            ).to(device)
            labels = torch.full((batch.size(0),), viscosity, device=device)
            outputs.append(model.forward_grid(batch[:, :, 0, 0], labels).cpu())
    return torch.cat(outputs, dim=0)


def predict_fno(
    model: ConditionalFNO1d,
    fields,
    viscosity: float,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, fields.shape[0], 64):
            batch = torch.from_numpy(
                np.array(fields[start : start + 64], dtype=np.float32, copy=True)
            ).to(device)
            labels = torch.full((batch.size(0),), viscosity, device=device)
            outputs.append(model(batch[:, :, 0, 0], labels).cpu())
    return torch.cat(outputs, dim=0)


def paired_stats(pg: np.ndarray, fno: np.ndarray) -> dict:
    diff = pg - fno
    t_result = stats.ttest_rel(pg, fno)
    wilcoxon = stats.wilcoxon(pg, fno, zero_method="wilcox")
    rng = np.random.default_rng(20261207)
    boot = np.empty(20000)
    for index in range(boot.size):
        sample = rng.integers(0, diff.size, diff.size)
        boot[index] = diff[sample].mean()
    return {
        "n": int(diff.size),
        "pg_mean": float(pg.mean()),
        "fno_mean": float(fno.mean()),
        "mean_difference": float(diff.mean()),
        "relative_difference": float(diff.mean() / fno.mean()),
        "paired_t": float(t_result.statistic),
        "paired_t_p": float(t_result.pvalue),
        "wilcoxon_stat": float(wilcoxon.statistic),
        "wilcoxon_p": float(wilcoxon.pvalue),
        "bootstrap_95_ci": [
            float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)),
        ],
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = viscosity_tasks(1000, 1000)
    fields_001 = tasks["nu0.01"][2]
    fields_01 = tasks["nu0.1"][2]
    targets = {
        "nu0.01": torch.from_numpy(
            np.array(fields_001[..., 0], dtype=np.float32, copy=True)
        ),
        "nu0.1": torch.from_numpy(
            np.array(fields_01[..., 0], dtype=np.float32, copy=True)
        ),
    }

    pg_errors = {"nu0.01": [], "nu0.1": []}
    for run in PG_RUNS:
        checkpoint = torch.load(
            ROOT
            / "experiments"
            / "burgers_multiviscosity"
            / run
            / "model.pt",
            map_location=device,
            weights_only=False,
        )
        model = CoordAttentionOperator(
            OperatorConfig(**checkpoint["operator"])
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        for name, fields, viscosity in (
            ("nu0.01", fields_001, tasks["nu0.01"][3]),
            ("nu0.1", fields_01, tasks["nu0.1"][3]),
        ):
            prediction = predict_pg(model, fields, viscosity, device)
            pg_errors[name].append(
                relative_l2_per_sample(prediction, targets[name])
            )
        del model, checkpoint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fno_errors = {"nu0.01": [], "nu0.1": []}
    for run in FNO_RUNS:
        path = (
            ROOT
            / "experiments"
            / "burgers_multiviscosity"
            / run
            / "model.pt"
        )
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
        config = checkpoint["config"]
        model = ConditionalFNO1d(
            config["modes"],
            config["width"],
            config["layers"],
            101,
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        for name, fields, viscosity in (
            ("nu0.01", fields_001, tasks["nu0.01"][3]),
            ("nu0.1", fields_01, tasks["nu0.1"][3]),
        ):
            prediction = predict_fno(model, fields, viscosity, device)
            fno_errors[name].append(
                relative_l2_per_sample(prediction, targets[name])
            )
        del model, checkpoint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pg = {name: np.stack(values).mean(axis=0) for name, values in pg_errors.items()}
    fno = {name: np.stack(values).mean(axis=0) for name, values in fno_errors.items()}
    results = {
        "protocol": {
            "pg_runs": PG_RUNS,
            "fno_runs": FNO_RUNS,
            "device": str(device),
            "metric": "per-sample relative L2, seed-averaged over three seeds",
            "bootstrap": 20000,
        },
        "nu0.01": paired_stats(pg["nu0.01"], fno["nu0.01"]),
        "nu0.1": paired_stats(pg["nu0.1"], fno["nu0.1"]),
        "unified": paired_stats(
            np.concatenate([pg["nu0.01"], pg["nu0.1"]]),
            np.concatenate([fno["nu0.01"], fno["nu0.1"]]),
        ),
    }
    # Holm correction over the three primary comparisons.
    ordered = sorted(
        (results[key]["paired_t_p"], key)
        for key in ("nu0.01", "nu0.1", "unified")
    )
    running = 0.0
    for rank, (p_value, key) in enumerate(ordered):
        adjusted = min(1.0, (3 - rank) * p_value)
        running = max(running, adjusted)
        results[key]["holm_p"] = float(running)

    output = ROOT / "analysis_plots_clean" / "paired_refiner_vs_fno.json"
    output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
