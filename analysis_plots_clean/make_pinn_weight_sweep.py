"""Plot the Burgers PINN task/PDE weight sweep."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "analysis_plots_clean" / "pinn_weight_sweep.json"
OUT = ROOT / "analysis_plots_clean" / "pinn_weight_sweep.png"


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    runs = {item["id"]: item for item in data["runs"]}

    task_ids = ["task35", "task25", "task20", "task15"]
    task_x = [runs[item]["nu01_weight"] for item in task_ids]
    task_l2 = [runs[item]["test_l2"] for item in task_ids]
    task_pde = [runs[item]["test_pde_rms"] for item in task_ids]

    physics_ids = ["task20", "task20_pde5", "task20_pde20", "task20_pde100"]
    physics_labels = ["0", "5e-6", "2e-5", "1e-4"]
    physics_l2 = [runs[item]["test_l2"] for item in physics_ids]
    physics_pde = [runs[item]["test_pde_rms"] for item in physics_ids]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35), sharey=True)

    v3 = runs["v3"]
    ax = axes[0]
    ax2 = ax.twinx()
    ax2.axhline(
        v3["test_pde_rms"],
        color="#9A3412",
        linestyle=":",
        linewidth=1.0,
        label="PG-v3 PDE",
    )
    ax.plot(
        task_x,
        task_l2,
        marker="o",
        color="#087F8C",
        linewidth=2.0,
        label="Test L2",
    )
    ax2.plot(
        task_x,
        task_pde,
        marker="s",
        color="#D97706",
        linewidth=2.0,
        label="PDE RMS",
    )
    for x, y in zip(task_x, task_l2):
        ax.annotate(
            f"{y:.6f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            fontsize=7,
            color="#155E75",
        )
    for x, y in zip(task_x, task_pde):
        ax2.annotate(
            f"{y:.5f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7,
            color="#9A3412",
        )
    ax.set_xticks(task_x, [f"{x:.2f}" for x in task_x])
    ax.set_xlabel("Nu=0.1 task weight (PDE weight = 0)")
    ax.set_title("(a) Task-weight sweep")
    ax.set_ylim(0.02000, 0.02028)
    ax2.set_ylim(0.7555, 0.7585)
    ax.set_ylabel("Test mean L2")
    ax2.set_ylabel("Test PDE RMS", color="#9A3412")
    ax2.tick_params(axis="y", colors="#9A3412")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)

    ax = axes[1]
    ax2 = ax.twinx()
    ax2.axhline(
        v3["test_pde_rms"],
        color="#9A3412",
        linestyle=":",
        linewidth=1.0,
        label="PG-v3 PDE",
    )
    positions = list(range(len(physics_ids)))
    ax.plot(
        positions,
        physics_l2,
        marker="o",
        color="#087F8C",
        linewidth=2.0,
        label="Test L2",
    )
    ax2.plot(
        positions,
        physics_pde,
        marker="s",
        color="#D97706",
        linewidth=2.0,
        label="PDE RMS",
    )
    for x, y in zip(positions, physics_l2):
        ax.annotate(
            f"{y:.6f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            fontsize=7,
            color="#155E75",
        )
    for x, y in zip(positions, physics_pde):
        ax2.annotate(
            f"{y:.5f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7,
            color="#9A3412",
        )
    ax.set_xticks(positions, physics_labels)
    ax.set_xlabel("PDE weight (task weights = 0.20/0.80)")
    ax.set_title("(b) Physics-weight sweep")
    ax2.set_ylim(0.7555, 0.7585)
    ax.set_ylabel("Test mean L2")
    ax2.set_ylabel("Test PDE RMS", color="#9A3412")
    ax2.tick_params(axis="y", colors="#9A3412")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)

    handles = [
        Line2D([0], [0], color="#087F8C", marker="o", label="Test L2"),
        Line2D([0], [0], color="#D97706", marker="s", label="Test PDE RMS"),
        Line2D([0], [0], color="#9A3412", linestyle=":", label="PG-v3 PDE"),
    ]
    labels = [handle.get_label() for handle in handles]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
        fontsize=8,
    )
    fig.suptitle(
        "PINN loss-weight sweep on Burgers (499,419 parameters)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.045,
        "PG-v3 reference: L2 0.021189 (outside plotted L2 range), PDE RMS 0.75596.",
        ha="center",
        fontsize=7.2,
        color="#64748B",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
