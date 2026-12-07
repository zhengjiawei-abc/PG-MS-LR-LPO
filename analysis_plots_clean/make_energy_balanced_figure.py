"""Build the energy-balanced Burgers fine-tuning summary and figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis_plots_clean"
STAGES = [
    ("FT-1K", "energy_balanced_ft_1k"),
    ("FT-2K", "energy_balanced_ft_2k"),
    ("FT-3K", "energy_balanced_ft_3k"),
    ("FT-4K", "energy_balanced_ft_4k"),
    ("FT-5K", "energy_balanced_taskweight_5k"),
]
V3_TEST = {
    "nu0.01": 0.021881604567170143,
    "nu0.1": 0.020497219637036324,
    "mean": 0.021189412102103233,
}
V3_DEV = 0.020646413788199425
FNO_TEST = {
    "nu0.01": 0.029775064982191663,
    "nu0.1": 0.006990541524245015,
    "mean": 0.01838280325321831,
}
STANDARD_EVAL_TEST = {
    "nu0.01": 0.02145935781300068,
    "nu0.1": 0.0189632810652256,
    "mean": 0.02021131943911314,
}
STANDARD_EVAL_PDE = {
    "nu0.01": 0.5831740498542786,
    "nu0.1": 0.9314132332801819,
    "mean": 0.7572936415672302,
}


def load_stage(directory: str) -> dict:
    path = (
        ROOT
        / "experiments"
        / "burgers_multiviscosity"
        / directory
        / "metrics.json"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "run": directory,
        "steps": data["config"]["steps"],
        "learning_rate": data["config"]["lr"],
        "best_step": data["best_step"],
        "dev_mean_l2": data["best_dev_score"],
        "test_nu0.01_l2": data["test"]["nu0.01_l2"],
        "test_nu0.1_l2": data["test"]["nu0.1_l2"],
        "test_mean_l2": data["test"]["score"],
        "training_seconds": data["training_seconds"],
        "nu001_weight": data["config"]["nu001_weight"],
        "nu01_weight": data["config"]["nu01_weight"],
    }


def main() -> None:
    stages = [load_stage(directory) for _, directory in STAGES]
    selected = stages[-1]
    summary = {
        "task": "Energy-balanced MSE fine-tuning from the live adaptive PG checkpoint",
        "source_checkpoint": (
            "experiments/burgers_multiviscosity/live_web_training_v3/model.pt"
        ),
        "selection": "lowest dev mean relative L2; test evaluated after selection",
        "loss": "energy_balanced_mse",
        "parameter_count": 499419,
        "last_stage_task_weights": {
            "nu0.01": selected["nu001_weight"],
            "nu0.1": selected["nu01_weight"],
        },
        "baseline_v3": {
            "dev_mean_l2": V3_DEV,
            "test": V3_TEST,
        },
        "stages": stages,
        "selected": selected,
        "standard_evaluator_test": STANDARD_EVAL_TEST,
        "standard_evaluator_pde_rms": STANDARD_EVAL_PDE,
        "evaluator_note": (
            "The training script and CUDA evaluator both report 0.020211 on the "
            "same test split; CPU evaluation differs at the 1e-5 level."
        ),
        "conditional_fno": {"test": FNO_TEST},
        "improvement_over_v3": {
            "test_mean_l2_reduction": (
                V3_TEST["mean"] - selected["test_mean_l2"]
            )
            / V3_TEST["mean"],
            "nu0.01_l2_reduction": (
                V3_TEST["nu0.01"] - selected["test_nu0.01_l2"]
            )
            / V3_TEST["nu0.01"],
            "nu0.1_l2_reduction": (
                V3_TEST["nu0.1"] - selected["test_nu0.1_l2"]
            )
            / V3_TEST["nu0.1"],
        },
        "conditional_fno_relative_gap": (
            selected["test_mean_l2"] - FNO_TEST["mean"]
        )
        / selected["test_mean_l2"],
    }
    (OUT / "energy_balanced_finetune.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    labels = ["PG-v3", *[label for label, _ in STAGES]]
    dev = [V3_DEV, *[item["dev_mean_l2"] for item in stages]]
    test = [V3_TEST["mean"], *[item["test_mean_l2"] for item in stages]]
    x = np.arange(len(labels))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.2, 4.3),
        gridspec_kw={"width_ratios": [1.12, 1.0]},
    )

    ax = axes[0]
    ax.plot(
        x,
        dev,
        marker="o",
        linewidth=2.0,
        color="#D97706",
        label="Dev L2",
    )
    ax.plot(
        x,
        test,
        marker="s",
        linewidth=2.0,
        color="#087F8C",
        label="Test L2",
    )
    for index, value in enumerate(dev):
        ax.annotate(
            f"{value:.6f}",
            (index, value),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            fontsize=7.5,
            color="#9A3412",
        )
    for index, value in enumerate(test):
        ax.annotate(
            f"{value:.6f}",
            (index, value),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=7.5,
            color="#155E75",
        )
    ax.set_xticks(x, labels, rotation=18)
    ax.set_ylabel("Mean relative L2")
    ax.set_title("(a) Dev-selected fine-tuning trajectory")
    ax.set_ylim(0.0196, 0.0214)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    metric_labels = ["Nu=0.01", "Nu=0.1", "Unified mean"]
    v3_values = [
        V3_TEST["nu0.01"],
        V3_TEST["nu0.1"],
        V3_TEST["mean"],
    ]
    eb_values = [
        selected["test_nu0.01_l2"],
        selected["test_nu0.1_l2"],
        selected["test_mean_l2"],
    ]
    fno_values = [FNO_TEST["nu0.01"], FNO_TEST["nu0.1"], FNO_TEST["mean"]]
    width = 0.25
    positions = np.arange(len(metric_labels))
    for offset, values, label, color in (
        (-width, v3_values, "PG-v3", "#94A3B8"),
        (0.0, eb_values, "Energy-balanced", "#D97706"),
        (width, fno_values, "Conditional FNO", "#087F8C"),
    ):
        bars = ax.bar(
            positions + offset,
            values,
            width,
            label=label,
            color=color,
        )
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.5f}",
                (bar.get_x() + bar.get_width() / 2, value),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=6.5,
                color="#334155",
            )
    ax.set_xticks(positions, metric_labels)
    ax.set_ylabel("Test relative L2")
    ax.set_title("(b) Viscosity breakdown")
    ax.set_ylim(0.0, 0.038)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    ax.legend(frameon=False, fontsize=7.7, loc="upper left", ncol=1)

    fig.suptitle(
        "Energy-balanced fine-tuning and task reweighting (499,419 parameters)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.99,
        0.01,
        "FT-5K uses Nu=0.01:0.1 = 0.35:0.65. Test is read after dev selection; values are not used for checkpoint choice.",
        ha="right",
        fontsize=7,
        color="#64748B",
    )
    fig.tight_layout()
    fig.savefig(
        OUT / "energy_balanced_finetune.png",
        dpi=190,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(OUT / "energy_balanced_finetune.png")
    print(OUT / "energy_balanced_finetune.json")


if __name__ == "__main__":
    main()
