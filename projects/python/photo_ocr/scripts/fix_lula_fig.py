"""Cleanly re-render fig_lula_pipeline.png with proper Matplotlib math strings."""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from synth_engine import (
    IDX_TO_CHAR, NUM_CLASSES, TEST_FONT_PATHS, TRAIN_FONT_PATHS, FontCache,
    generate_glyph_dataset, generate_segmentation_dataset, generate_text_detection_patches,
    load_svt_split, sample_nontext_backgrounds,
)
from models import (
    decode_lexicon_probabilistic, detect_text_regions, mine_hard_negatives,
    normalize_word_strip, predict_cnn_proba, segment_1d_sliding_window,
    slice_strip_to_glyphs, train_cnn,
)
from run_experiments import SVT_ROOT, ASSETS_DIR, load_scene_gray, load_scene_rgb, extract_weak_real_glyphs_from_svt


def main() -> None:
    svt_train = load_svt_split(SVT_ROOT, "train")
    svt_test = load_svt_split(SVT_ROOT, "test")
    lula_rec = [r for r in svt_train if r.image_id == "img/06_08.jpg"][0]
    train_fonts = FontCache(TRAIN_FONT_PATHS)
    test_fonts = FontCache(TEST_FONT_PATHS)
    rng_bg = np.random.default_rng(42)
    bg_train = sample_nontext_backgrounds(svt_train, 900, (64, 64), rng_bg, 100)
    bg_test = sample_nontext_backgrounds(svt_test, 600, (64, 64), rng_bg, 80)

    X_seg_tr, y_seg_tr = generate_segmentation_dataset(750, train_fonts, bg_train, seed=101)
    X_seg_va, y_seg_va = generate_segmentation_dataset(150, test_fonts, bg_test, seed=102)
    seg_cnn, _ = train_cnn(X_seg_tr, y_seg_tr, 2, X_seg_va, y_seg_va, epochs=12, batch_size=128, seed=101)
    seg_cnn_fn = lambda st: segment_1d_sliding_window(st, lambda P: predict_cnn_proba(seg_cnn, P)[:, 1], stride=2, prob_thresh=0.48)

    X_glyph_tr, y_glyph_tr = generate_glyph_dataset(600, train_fonts, bg_train, regime="full", seed=42)
    X_glyph_val, y_glyph_val = generate_glyph_dataset(30, test_fonts, bg_test, regime="full", seed=2024)
    X_real_tr, y_real_tr = extract_weak_real_glyphs_from_svt(svt_train, seg_cnn_fn)
    X_mix = np.concatenate([X_glyph_tr, np.repeat(X_real_tr, 4, axis=0)], axis=0)
    y_mix = np.concatenate([y_glyph_tr, np.repeat(y_real_tr, 4, axis=0)], axis=0)
    glyph_cnn_mix, _ = train_cnn(X_mix, y_mix, NUM_CLASSES, X_glyph_val, y_glyph_val, epochs=18, batch_size=128, lr=1.5e-3, seed=42)
    rec_mix_fn = lambda X: predict_cnn_proba(glyph_cnn_mix, X)

    X_det_tr, y_det_tr = generate_text_detection_patches(9000, 9000, train_fonts, bg_train, seed=202)
    X_det_va, y_det_va = generate_text_detection_patches(1500, 1500, test_fonts, bg_test, seed=203)
    det_cnn_r1, _ = train_cnn(X_det_tr, y_det_tr, 2, X_det_va, y_det_va, epochs=12, batch_size=128, seed=202)
    hard_negs = mine_hard_negatives(svt_train, lambda P: predict_cnn_proba(det_cnn_r1, P)[:, 1], 40, 3200, 90, 0.55)
    X_det_r2 = np.concatenate([X_det_tr, hard_negs], axis=0)
    y_det_r2 = np.concatenate([y_det_tr, np.zeros(len(hard_negs), dtype=np.int64)], axis=0)
    perm_r2 = np.random.default_rng(204).permutation(len(y_det_r2))
    det_cnn_r2, _ = train_cnn(X_det_r2[perm_r2], y_det_r2[perm_r2], 2, X_det_va, y_det_va, epochs=12, batch_size=128, seed=204)
    det_r2_fn = lambda P: predict_cnn_proba(det_cnn_r2, P)[:, 1]
    det_kwargs_svt = dict(scales=(1.05, 0.78, 0.56, 0.40), stride=6, prob_thresh=0.80, expand_rx=2, expand_ry=0, min_aspect=1.15, max_width_px=640)

    rgb = load_scene_rgb(lula_rec)
    gray = load_scene_gray(lula_rec)
    H, W = gray.shape
    pred_boxes, maps = detect_text_regions(gray, det_r2_fn, return_maps=True, **det_kwargs_svt)
    heatmap, expanded, bscale = maps["heatmap"], maps["expanded"], float(maps["base_scale"][0])

    target_wb = [w for w in lula_rec.words if w.text == "ANTIQUE"][0]
    px = max(2, int(round(target_wb.h * 0.08)))
    crop_ant = gray[max(0, target_wb.y - 3):min(H, target_wb.y + target_wb.h + 3),
                    max(0, target_wb.x - px):min(W, target_wb.x + target_wb.w + px)]
    strip_ant = normalize_word_strip(crop_ant, target_h=32)
    splits_ant, curve_ant = seg_cnn_fn(strip_ant)
    glyphs_ant = slice_strip_to_glyphs(strip_ant, splits_ant, out_size=32)
    probs_ant = rec_mix_fn(np.stack(glyphs_ant, axis=0))
    raw_ant = "".join(IDX_TO_CHAR[int(i)] for i in probs_ant.argmax(axis=1))
    prob_ant, _ = decode_lexicon_probabilistic(probs_ant, lula_rec.lexicon)

    fig = plt.figure(figsize=(14.0, 8.2), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.05], wspace=0.22, hspace=0.40)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(rgb)
    for wb in lula_rec.words:
        ax1.add_patch(patches.Rectangle((wb.x, wb.y), wb.w, wb.h, lw=1.8, ec="#16a34a", fc="none", ls="--"))
    for (bx, by, bw, bh, sc) in pred_boxes[:12]:
        ax1.add_patch(patches.Rectangle((bx, by), bw, bh, lw=2.0, ec="#dc2626", fc="none"))
    ax1.set_title("Stage 1a: Storefront Detection (SVT img/06_08.jpg)\nGreen dashed = GT  ·  Red solid = Multi-scale CNN + Expansion", fontsize=9.5, fontweight="bold", color="#1e293b", pad=8)
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(heatmap, cmap="inferno", vmin=0, vmax=1)
    ax2.contour(expanded, levels=[0.5], colors=["#38bdf8"], linewidths=1.3)
    for (bx, by, bw, bh, sc) in pred_boxes[:12]:
        ax2.add_patch(patches.Rectangle((bx * bscale, by * bscale), bw * bscale, bh * bscale, lw=1.4, ec="#4ade80", fc="none"))
    ax2.set_title(r"Stage 1b: 2D Sliding-Window Heatmap $P(\mathrm{text}\mid x)$" + "\n" + r"Cyan contour = Morphological Expansion $M \oplus B_{r_x,r_y}$", fontsize=9.5, fontweight="bold", color="#1e293b", pad=8)
    ax2.axis("off")

    sub_c = gs[1, 0].subgridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.14)
    ax3a = fig.add_subplot(sub_c[0])
    ax3a.imshow(strip_ant, cmap="gray", aspect="auto", vmin=0, vmax=1)
    for sx in splits_ant:
        ax3a.axvline(sx, color="#dc2626", lw=1.8)
    ax3a.set_title(f'Stage 2: 1D Split Classifier on "ANTIQUE" ({len(splits_ant)} cuts → {len(glyphs_ant)} glyphs)', fontsize=9.3, fontweight="bold", color="#1e293b", pad=7)
    ax3a.set_xticks([]); ax3a.set_yticks([])

    ax3b = fig.add_subplot(sub_c[1])
    xs_c = np.arange(len(curve_ant))
    ax3b.fill_between(xs_c, 0, curve_ant, color="#2563eb", alpha=0.18)
    ax3b.plot(xs_c, curve_ant, color="#1d4ed8", lw=1.8, label=r"$P(\mathrm{split}\mid x)$")
    ax3b.axhline(0.48, color="#64748b", ls="--", lw=1.0, label=r"NMS threshold $\tau=0.48$")
    for sx in splits_ant:
        ax3b.scatter([sx], [curve_ant[sx]], color="#dc2626", s=34, zorder=5)
    ax3b.annotate("Missed inner splits\n(low-contrast N-T-I-Q)", xy=(40, 0.24), xytext=(20, 0.56),
                  fontsize=7.3, color="#991b1b", arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9))
    ax3b.set_xlim(0, len(curve_ant) - 1); ax3b.set_ylim(0, 1.06)
    ax3b.set_xlabel(r"Horizontal pixel coordinate $x$ (height-normalised strip $H=32$)", fontsize=8.5)
    ax3b.set_ylabel("Split prob.", fontsize=8.5)
    ax3b.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax3b.grid(alpha=0.25)

    n_show = min(len(glyphs_ant), 9)
    sub_d = gs[1, 1].subgridspec(3, max(n_show, 1), height_ratios=[0.24, 1.15, 0.95], wspace=0.18, hspace=0.30)
    ax_hdr = fig.add_subplot(sub_d[0, :])
    ax_hdr.axis("off")
    ax_hdr.text(0.5, 0.5, f'Stage 3: 36-Class CNN  |  Raw: "{raw_ant}"  →  Lexicon MAP: "{prob_ant}" (cascaded under-seg.)',
                ha="center", va="center", fontsize=9.1, fontweight="bold", color="#0f4c81")

    for i in range(n_show):
        gax = fig.add_subplot(sub_d[1, i])
        gax.imshow(glyphs_ant[i], cmap="gray", vmin=0, vmax=1)
        top_idx = int(probs_ant[i].argmax())
        top_p = float(probs_ant[i, top_idx])
        top_ch = IDX_TO_CHAR[top_idx]
        gax.set_title(f"{top_ch} ({top_p:.2f})", fontsize=8.2, fontweight="bold", pad=4,
                      color="#15803d" if (i == 0 and top_ch == "A") or (i == n_show - 1 and top_ch == "E") else "#b45309")
        gax.axis("off")

        bax = fig.add_subplot(sub_d[2, i])
        top3 = np.argsort(-probs_ant[i])[:3]
        labels = [IDX_TO_CHAR[int(k)] for k in top3][::-1]
        vals = [float(probs_ant[i, k]) for k in top3][::-1]
        bax.barh(range(3), vals, color=["#cbd5e1", "#93c5fd", "#1d4ed8"], height=0.65)
        bax.set_yticks(range(3)); bax.set_yticklabels(labels, fontsize=7.5)
        bax.set_xlim(0, 1.05); bax.set_xticks([])
        for sp in ("top", "right", "bottom"):
            bax.spines[sp].set_visible(False)

    fig.savefig(ASSETS_DIR / "fig_lula_pipeline.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Clean fig_lula_pipeline.png rendered!")


if __name__ == "__main__":
    main()
