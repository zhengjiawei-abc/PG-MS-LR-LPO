"""Plot the three-seed lightweight PDE-refiner result."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "analysis_plots_clean" / "refiner_three_seed.json"
OUT = ROOT / "analysis_plots_clean" / "refiner_three_seed.png"


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    seed_rows = data["seeds"]
    l2_values = np.array([row["test_l2"] for row in seed_rows])
    pde_values = np.array([row["pde"] for row in seed_rows])
    l2_mean = data["summary"]["test_mean_l2"]["mean"]
    l2_std = data["summary"]["test_mean_l2"]["std"]
    pde_mean = data["summary"]["test_pde_rms"]["mean"]
    pde_std = data["summary"]["test_pde_rms"]["std"]
    fno_mean = data["references"]["conditional_fno"]["test_mean_l2_mean"]
    fno_std = data["references"]["conditional_fno"]["test_mean_l2_std"]
    v3_pde = data["references"]["pg_v3"]["test_pde_rms"]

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
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    positions = np.arange(len(seed_rows) + 1)
    labels = [row["pair"] for row in seed_rows] + ["mean"]

    ax = axes[0]
    ax.plot(
        positions[:-1],
        l2_values,
        "o",
        color="#087F8C",
        markersize=8,
        label="PG refiner seeds",
    )
    ax.errorbar(
        positions[-1],
        l2_mean,
        yerr=l2_std,
        fmt="D",
        color="#0F766E",
        capsize=4,
        markersize=8,
        label="PG mean ± std",
    )
    ax.axhline(
        fno_mean,
        color="#9A3412",
        linestyle="--",
        linewidth=1.3,
        label="Conditional FNO mean",
    )
    ax.set_xlim(-0.4, positions[-1] + 0.4)
    ax.set_ylim(0.01755, 0.01845)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Test mean L2")
    ax.set_title("(a) Unified L2: point estimate vs FNO")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.text(
        0.02,
        0.96,
        "FNO mean ± std: 0.018383 ± 0.000233; seed p = 0.039; paired p = 0.080",
        transform=ax.transAxes,
        fontsize=7.2,
        color="#64748B",
        va="top",
    )
    ax.text(
        0.02,
        0.86,
        "PG-v3 0.021189 is above this zoomed range",
        transform=ax.transAxes,
        fontsize=7.2,
        color="#64748B",
        va="top",
    )

    ax = axes[1]
    ax.plot(
        positions[:-1],
        pde_values,
        "s",
        color="#D97706",
        markersize=8,
        label="PG refiner seeds",
    )
    ax.errorbar(
        positions[-1],
        pde_mean,
        yerr=pde_std,
        fmt="D",
        color="#9A3412",
        capsize=4,
        markersize=8,
        label="PG mean ± std",
    )
    ax.axhline(
        v3_pde,
        color="#64748B",
        linestyle=":",
        linewidth=1.3,
        label="PG-v3 reference",
    )
    ax.set_xlim(-0.4, positions[-1] + 0.4)
    ax.set_ylim(0.710, 0.760)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Test PDE RMS")
    ax.set_title("(b) Physical residual")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.text(
        0.02,
        0.96,
        f"PDE RMS reduction vs v3: {data['comparison']['v3_pde_reduction']:.1%}",
        transform=ax.transAxes,
        fontsize=7.2,
        color="#64748B",
        va="top",
    )

    fig.suptitle(
        "Lightweight output PDE refiner: three-seed Burgers result "
        f"({data['parameter_count']:,} parameters)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
