"""Generate publication-grade static figures for brief.qmd from verified metrics.json."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[4]
M = json.loads((REPO / "data/data_python/photo_ocr/results/metrics.json").read_text())
OUT = REPO / "projects/python/photo_ocr/brief_figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY, BLUE, TEAL, AMBER, CRIMSON, SLATE = "#0f4c81", "#2563eb", "#0d9488", "#d97706", "#dc2626", "#64748b"

# ---------------------------------------------------------------------------
# Figure 1: 4-Way Distortion Ablation & 1x->33x Bias-Variance Learning Curves
# ---------------------------------------------------------------------------
ab = M["distortion_ablation"]
lc = M["learning_curves"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=180, facecolor="white")

labels = ["Clean Fonts\n(Uniform BG)", "+ Random\nPixel Noise", "+ Real SVT BG\n& Blur/Light", "Full Coates–\nWang–Simard"]
x = np.arange(len(labels))
w = 0.26
y_cnn_g = [r["cnn_unseen_glyph"] * 100 for r in ab]
y_cnn_s = [r["cnn_svt_lex"] * 100 for r in ab]
y_mlp_s = [r["hog_mlp_svt_lex"] * 100 for r in ab]

b1 = ax1.bar(x - w, y_cnn_g, width=w, color=NAVY, label="CNN: Unseen Fonts")
b2 = ax1.bar(x, y_cnn_s, width=w, color=TEAL, label="CNN: Real SVT MAP")
b3 = ax1.bar(x + w, y_mlp_s, width=w, color=AMBER, label="HOG+MLP: Real SVT MAP")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1e293b")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=8.5)
ax1.set_ylim(0, 96)
ax1.set_ylabel("Accuracy (%)", fontsize=9.5, fontweight="bold", color="#334155")
ax1.set_title("A. 4-Way Distortion Ablation (N = 10,800)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
ax1.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)
ax1.grid(axis="y", alpha=0.25)
for sp in ("top", "right"):
    ax1.spines[sp].set_visible(False)

ms = [r["m"] for r in lc]
ax2.plot(ms, [r["cnn_train"] * 100 for r in lc], ":", color=NAVY, lw=1.6, label="CNN Train")
ax2.plot(ms, [r["cnn_val"] * 100 for r in lc], "-o", color=NAVY, lw=2.5, ms=5.5, label="CNN Val (Unseen Fonts)")
ax2.plot(ms, [r["cnn_svt_lex"] * 100 for r in lc], "-D", color=TEAL, lw=2.3, ms=5.2, label="CNN Real SVT MAP")
ax2.plot(ms, [r["hog_mlp_val"] * 100 for r in lc], "-s", color=AMBER, lw=2.1, ms=5.0, label="HOG+MLP Val")
ax2.plot(ms, [r["raw_lr_train"] * 100 for r in lc], ":", color=CRIMSON, lw=1.4, label="Raw+LR Train")
ax2.plot(ms, [r["raw_lr_val"] * 100 for r in lc], "-x", color=CRIMSON, lw=2.1, ms=5.5, label="Raw+LR Val (High Bias)")
ax2.set_xscale("log")
ax2.set_xticks(ms)
ax2.set_xticklabels([f"{m:,}" for m in ms], fontsize=8, rotation=15)
ax2.set_ylim(0, 106)
ax2.set_xlabel("Synthetic Training Set Size m (log scale)", fontsize=9.5, fontweight="bold", color="#334155")
ax2.set_ylabel("Accuracy (%)", fontsize=9.5, fontweight="bold", color="#334155")
ax2.set_title("B. Bias–Variance & 1×→33× Learning Curves", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7.8, frameon=True, facecolor="white", ncol=3)
ax2.grid(alpha=0.25)
for sp in ("top", "right"):
    ax2.spines[sp].set_visible(False)

plt.tight_layout(w_pad=2.4)
fig.savefig(OUT / "fig_ablation_lc.png", dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: Stage 3 Model Benchmark & Oracle Ceiling Analysis Waterfalls
# ---------------------------------------------------------------------------
rec = M["stage3_recognition"]["models"]
ca = M["ceiling_analysis"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=180, facecolor="white", gridspec_kw={"width_ratios": [1.18, 1.0]})

m_short = ["Raw+LR", "HOG+LR", "HOG+SVM", "HOG+MLP", "CNN\n(Synth)", "CNN\n(Real)", "CNN\n(Synth+Real)"]
x1 = np.arange(len(m_short))
w1 = 0.27
ax1.bar(x1 - w1, [r["unseen_font_top1"] * 100 for r in rec], width=w1, color=NAVY, label="Unseen-Font Top-1")
ax1.bar(x1, [r["svt_lev_lex_acc"] * 100 for r in rec], width=w1, color=AMBER, label="SVT-test Levenshtein")
b_map = ax1.bar(x1 + w1, [r["svt_prob_lex_acc"] * 100 for r in rec], width=w1, color=TEAL, label="SVT-test MAP DP")
for bar in b_map:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f766e")
ax1.axhline(57.0, color=CRIMSON, ls="--", lw=1.2, label="ICCV 2011 PLEX (57.0%)")
ax1.set_xticks(x1)
ax1.set_xticklabels(m_short, fontsize=8.2)
ax1.set_ylim(0, 102)
ax1.set_ylabel("Accuracy (%)", fontsize=9.5, fontweight="bold", color="#334155")
ax1.set_title("A. Stage 3 Recognition (Unseen Fonts & 647 Real SVT Words)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=10)
ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, ncol=2)
ax1.grid(axis="y", alpha=0.25)
for sp in ("top", "right"):
    ax1.spines[sp].set_visible(False)

# Panel B: Side-by-side Oracle Ceiling Bars (Synthetic CNN+HNM vs Real SVT CNN+Mix)
syn_c = ca["synthetic_cnn_lex"]
svt_c = ca["svt_cnn_mix_lex"]

y_pos = np.array([1.0, 0.0])
bar_h = 0.44
# Synthetic stacked error budget
s_base = syn_c[0]["accuracy"] * 100
s_d1 = syn_c[1]["marginal_gain"] * 100
s_d2 = syn_c[2]["marginal_gain"] * 100
s_d3 = syn_c[3]["marginal_gain"] * 100
# Real SVT stacked error budget
r_base = svt_c[0]["accuracy"] * 100
r_d1 = svt_c[1]["marginal_gain"] * 100
r_d23 = svt_c[2]["marginal_gain"] * 100

ax2.barh(1.0, s_base, height=bar_h, color=NAVY, label="Overall End-to-End")
ax2.barh(1.0, s_d1, left=s_base, height=bar_h, color=CRIMSON, label="Δ₁ Text Detection")
ax2.barh(1.0, s_d2, left=s_base + s_d1, height=bar_h, color=AMBER, label="Δ₂ Char. Segmentation")
ax2.barh(1.0, s_d3, left=s_base + s_d1 + s_d2, height=bar_h, color=TEAL, label="Δ₃ Char. Recognition")

ax2.barh(0.0, r_base, height=bar_h, color=NAVY)
ax2.barh(0.0, r_d1, left=r_base, height=bar_h, color=CRIMSON)
ax2.barh(0.0, r_d23, left=r_base + r_d1, height=bar_h, color=TEAL)

ax2.text(s_base / 2, 1.0, f"{s_base:.1f}%\nE2E", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
ax2.text(s_base + s_d1 / 2, 1.0, f"+{s_d1:.1f} pp\nDetection", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
ax2.annotate(f"Seg +{s_d2:.1f} pp\nRec +{s_d3:.1f} pp", xy=(97.8, 1.22), xytext=(80, 1.48),
             fontsize=7.6, fontweight="bold", color="#334155", arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.9))

ax2.text(r_base / 2, 0.0, f"{r_base:.1f}%", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
ax2.text(r_base + r_d1 / 2, 0.0, f"+{r_d1:.1f} pp\nDetection", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
ax2.text(r_base + r_d1 + r_d23 / 2, 0.0, f"+{r_d23:.1f} pp\nSeg. & Rec.", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

ax2.set_yticks([0.0, 1.0])
ax2.set_yticklabels(["Real SVT-test\n(80 scenes, MAP)", "Synthetic Scenes\n(50 scenes, MAP)"], fontsize=8.8, fontweight="bold")
ax2.set_xlim(0, 102)
ax2.set_ylim(-0.55, 1.72)
ax2.set_xlabel("Share of 100% Word Accuracy Budget (%)", fontsize=9.5, fontweight="bold", color="#334155")
ax2.set_title("B. Quantitative Oracle Ceiling Analysis (Error Budgets)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=10)
ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=7.8, frameon=True, facecolor="white")
ax2.grid(axis="x", alpha=0.25)
for sp in ("top", "right"):
    ax2.spines[sp].set_visible(False)

plt.tight_layout(w_pad=2.2)
fig.savefig(OUT / "fig_ceiling_benchmark.png", dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Brief figures generated cleanly!")
