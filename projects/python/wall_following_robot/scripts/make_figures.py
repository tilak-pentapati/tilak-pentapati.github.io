"""Generate high-DPI static publication figures for the Technical Brief & Full Study."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = ROOT / "data/data_python/wall_following_robot"
ASSETS_DIR = ROOT / "projects/python/wall_following_robot/assets"
BRIEF_DIR = ROOT / "projects/python/wall_following_robot/brief_figures"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
BRIEF_DIR.mkdir(parents=True, exist_ok=True)

M = json.loads((DATA_DIR / "results/metrics.json").read_text())

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})

PALETTE = {
    "Move-Forward": "#0d9488",
    "Sharp-Right-Turn": "#dc2626",
    "Slight-Right-Turn": "#d97706",
    "Slight-Left-Turn": "#4f46e5",
}


def fig1_phase_space_and_cv() -> None:
    """Two-panel figure: (A) Sensor phase-space safety corridor, (B) 4-fold LOLO CV comparison."""
    import pandas as pd
    dfs = [pd.read_csv(DATA_DIR / f"raw/turn{i}.csv") for i in range(1, 5)]
    df = pd.concat(dfs, ignore_index=True)
    corr = M["dataset"]["fitted_corridor_full"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=220)

    # Panel A: Phase space (zoomed to [0.3, 3.6] x [0.25, 2.5] to show all 4 zones clearly)
    for cls, col in PALETTE.items():
        sub = df[df["direction"] == cls]
        ax1.scatter(sub["front"], sub["left"], s=7, alpha=0.52, color=col, label=cls, edgecolors="none")

    ax1.axvline(corr["d_front_crit"], color="#dc2626", ls="--", lw=1.6, zorder=5)
    ax1.plot([corr["d_front_crit"], 3.65], [corr["d_left_min"], corr["d_left_min"]], color="#d97706", ls="--", lw=1.5, zorder=5)
    ax1.plot([corr["d_front_crit"], 3.65], [corr["d_left_max"], corr["d_left_max"]], color="#4f46e5", ls="--", lw=1.5, zorder=5)

    ax1.text(0.54, 2.15, r"$d_{\mathrm{front}} \leq 0.90\,$m", fontsize=8.5, color="#991b1b", fontweight="bold")
    ax1.text(2.25, 0.70, "Move-Forward Corridor", fontsize=8.5, color="#115e59", fontweight="bold")
    ax1.set_xlim(0.35, 3.65)
    ax1.set_ylim(0.25, 2.45)
    ax1.set_xlabel("Front ultrasonic range $d_{\\mathrm{front}}$ (m)", fontsize=10, color="#1e293b")
    ax1.set_ylabel("Left ultrasonic range $d_{\\mathrm{left}}$ (m)", fontsize=10, color="#1e293b")
    ax1.set_title("A. SCITOS G5 Sensor Phase Space (n = 5,456)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="upper right", frameon=True, facecolor="#ffffff", framealpha=0.92, fontsize=8.3, markerscale=1.8)

    # Panel B: 4-fold Leave-One-Lap-Out CV Accuracy & Macro-F1
    cv = M["cv_4fold"]
    models = list(cv.keys())
    short_labels = [
        "LogReg\n(Linear)",
        "RBF-SVM\n(Static)",
        "Analytical\nCorridor",
        "Causal\nUni-LSTM",
        "Causal LSTM\n(+Physics)",
        "Non-Causal\nBiLSTM*",
    ]
    accs = [cv[m]["accuracy"] for m in models]
    f1s = [cv[m]["macro_f1"] for m in models]
    x = np.arange(len(models))
    w = 0.39

    b1 = ax2.bar(x - w / 2, accs, w * 0.92, label="Accuracy (%)", color="#0f4c81", alpha=0.92)
    b2 = ax2.bar(x + w / 2, f1s, w * 0.92, label="Macro-F1 (%)", color="#0d9488", alpha=0.88)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            lbl = "100" if h >= 99.95 else f"{h:.1f}"
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, lbl, ha="center", va="bottom", fontsize=7.5, color="#334155")

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.4)
    ax2.set_ylim(0, 111)
    ax2.set_ylabel("Out-of-Fold Score (%)", fontsize=10, color="#1e293b")
    ax2.set_title("B. 4-Fold Leave-One-Lap-Out CV (*Non-Causal Oracle)", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, axis="y", alpha=0.7)
    ax2.legend(loc="lower right", frameon=True, facecolor="#ffffff", framealpha=0.92, fontsize=8.5)

    plt.tight_layout(pad=1.6)
    fig.savefig(BRIEF_DIR / "fig_phase_cv.png", dpi=220)
    fig.savefig(ASSETS_DIR / "fig_phase_cv.png", dpi=220)
    plt.close(fig)


def fig2_noise_and_chatter() -> None:
    """Two-panel ultrasonic noise robustness figure: Accuracy & Control Switching Chatter."""
    ns = M["noise_stress"]
    sigmas = [s * 100.0 for s in ns["accuracy"]["sigmas"]]  # cm
    series = [
        ("Analytical Corridor (Memoryless)", "#d97706", "--", "o"),
        ("Kalman + Analytical Corridor", "#0d9488", "-", "s"),
        ("Causal Uni-LSTM (Clean-Trained)", "#64748b", ":", "^"),
        ("Causal Uni-LSTM (Noise-Regularized)", "#0f4c81", "-", "D"),
        ("Non-Causal BiLSTM (MATLAB)", "#dc2626", "-.", "v"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=220)
    for name, col, ls, mk in series:
        ax1.plot(sigmas, ns["accuracy"][name], color=col, ls=ls, marker=mk, lw=2.0, ms=5.5, label=name)
        ax2.plot(sigmas, ns["switches"][name], color=col, ls=ls, marker=mk, lw=2.0, ms=5.5, label=name)

    ax2.axhline(ns["true_switches_turn4"], color="#0f172a", ls=":", lw=1.4, label=f"Ground-truth switches ({ns['true_switches_turn4']})")

    ax1.set_xlabel("Ultrasonic range noise $\\sigma$ (cm)", fontsize=10, color="#1e293b")
    ax1.set_ylabel("Held-Out Lap 4 Accuracy (%)", fontsize=10, color="#1e293b")
    ax1.set_title("A. Accuracy Under Ultrasonic Sensor Noise", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylim(66, 103)
    ax1.grid(True, alpha=0.7)

    ax2.set_xlabel("Ultrasonic range noise $\\sigma$ (cm)", fontsize=10, color="#1e293b")
    ax2.set_ylabel("Action Switches on Lap 4 (Chatter)", fontsize=10, color="#1e293b")
    ax2.set_title("B. Boundary Chatter Under Sensor Noise", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(True, alpha=0.7)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.3, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.11, 1, 1], pad=1.4)
    fig.savefig(BRIEF_DIR / "fig_noise_chatter.png", dpi=220, bbox_inches="tight")
    fig.savefig(ASSETS_DIR / "fig_noise_chatter.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig3_closed_loop_room() -> None:
    """Two-panel 2D kinematic closed-loop room simulation (Clean vs 5 cm Noisy Sonar)."""
    segs = M["room_segments"]
    sim = M["closed_loop_sim"]
    models_plot = [
        ("Multinomial LogReg (Linear)", "#dc2626", "--", 1.7),
        ("Analytical Corridor (Memoryless)", "#d97706", ":", 1.9),
        ("Kalman + Analytical Corridor", "#0d9488", "-", 2.2),
        ("Causal Uni-LSTM (Noise-Regularized)", "#0f4c81", "-", 2.0),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=220)
    titles = [
        "A. Closed-Loop 2D Unicycle Rollout (Clean Sonar, σ = 0 cm)",
        "B. Closed-Loop 2D Unicycle Rollout (Noisy Sonar, σ = 5 cm)",
    ]
    regimes = ["clean_sonar", "noisy_sonar_5cm"]

    for ax, reg, title in zip(axes, regimes, titles):
        for (x1, y1), (x2, y2) in segs:
            ax.plot([x1, x2], [y1, y2], color="#0f172a", lw=2.5, zorder=4)
        # Shade pillar
        ax.add_patch(patches.Rectangle((3.4, 5.2), 1.0, 0.8, facecolor="#e2e8f0", edgecolor="#0f172a", lw=1.6, zorder=3))
        # Start point
        ax.scatter([0.95], [1.2], s=55, color="#16a34a", zorder=6, label="Start pose")

        for mname, col, ls, lw in models_plot:
            r = sim[reg][mname]
            status = "CRASH" if r["collided"] else f"{r['distance_m']:.1f}m, {r['action_switches']} sw"
            ax.plot(r["traj_x"], r["traj_y"], color=col, ls=ls, lw=lw, alpha=0.9, label=f"{mname} ({status})")
            if r["collided"]:
                ax.scatter([r["traj_x"][-1]], [r["traj_y"][-1]], marker="X", s=75, color=col, zorder=7)

        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-0.5, 8.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Room X (m)", fontsize=9.8, color="#1e293b")
        ax.set_ylabel("Room Y (m)", fontsize=9.8, color="#1e293b")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
        ax.grid(True, alpha=0.55)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="#ffffff", framealpha=0.94)

    plt.tight_layout(pad=1.5)
    fig.savefig(BRIEF_DIR / "fig_closed_loop.png", dpi=220)
    fig.savefig(ASSETS_DIR / "fig_closed_loop.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig1_phase_space_and_cv()
    fig2_noise_and_chatter()
    fig3_closed_loop_room()
    print("Generated all 3 publication figures in assets/ and brief_figures/.")
