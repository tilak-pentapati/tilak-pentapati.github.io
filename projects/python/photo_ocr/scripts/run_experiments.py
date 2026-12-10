"""
Complete Empirical Suite for Photo OCR Study (Lecture 18 + Modern Vision Benchmark).

Runs all 6 experimental modules with deterministic seeds, writes exact JSON metrics
to data/data_python/photo_ocr/results/, and saves publication-grade diagnostic
figures to projects/python/photo_ocr/assets/.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from synth_engine import (
    ALPHABET,
    CHAR_TO_IDX,
    IDX_TO_CHAR,
    NUM_CLASSES,
    TEST_FONT_PATHS,
    TRAIN_FONT_PATHS,
    FontCache,
    SceneRecord,
    box_iou,
    elastic_warp,
    generate_glyph_dataset,
    generate_segmentation_dataset,
    generate_synthetic_street_scenes,
    generate_text_detection_patches,
    load_svt_split,
    render_clean_glyph_mask,
    render_word_strip_with_gt,
    sample_nontext_backdrops_rgb,
    sample_nontext_backgrounds,
    synthesize_glyph,
)
from models import (
    decode_lexicon_levenshtein,
    decode_lexicon_probabilistic,
    detect_text_regions,
    evaluate_segmentation_splits,
    extract_hog_batch,
    extract_hog_seg_batch,
    get_device,
    levenshtein_distance,
    mine_hard_negatives,
    normalize_word_strip,
    predict_cnn_proba,
    segment_1d_sliding_window,
    segment_vertical_projection,
    slice_strip_to_glyphs,
    train_cnn,
    train_hog_logreg,
    train_hog_mlp,
    train_hog_svm,
    train_raw_logreg,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SVT_ROOT = REPO_ROOT / "data" / "data_python" / "photo_ocr" / "raw" / "svt1"
RESULTS_DIR = REPO_ROOT / "data" / "data_python" / "photo_ocr" / "results"
ASSETS_DIR = REPO_ROOT / "projects" / "python" / "photo_ocr" / "assets"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def t0() -> float:
    return time.perf_counter()


def load_scene_gray(rec: SceneRecord) -> np.ndarray:
    if rec.image_array is not None:
        return np.asarray(Image.fromarray(rec.image_array).convert("L"), dtype=np.float32) / 255.0
    return np.asarray(Image.open(rec.image_path).convert("L"), dtype=np.float32) / 255.0


def load_scene_rgb(rec: SceneRecord) -> np.ndarray:
    if rec.image_array is not None:
        return rec.image_array
    return np.asarray(Image.open(rec.image_path).convert("RGB"), dtype=np.uint8)


def evaluate_cropped_words(
    scenes: Sequence[SceneRecord],
    seg_fn,
    rec_proba_fn,
    use_oracle_splits: bool = False,
) -> Dict[str, float]:
    """
    Evaluate Stage 2 + Stage 3 on cropped word boxes across a list of scenes.
    Returns raw word acc, Levenshtein lexicon acc, probabilistic DP lexicon acc,
    and character-level similarity (1 - normalized edit distance).
    """
    total = 0
    ok_raw = 0
    ok_lev = 0
    ok_prob = 0
    char_sim_sum = 0.0
    examples = []

    for rec in scenes:
        gray = load_scene_gray(rec)
        H, W = gray.shape
        for wb in rec.words:
            # Slight context padding around GT word box
            px = max(1, int(round(wb.h * 0.08)))
            py = max(1, int(round(wb.h * 0.06)))
            x1 = max(0, wb.x - px)
            y1 = max(0, wb.y - py)
            x2 = min(W, wb.x + wb.w + px)
            y2 = min(H, wb.y + wb.h + py)
            crop = gray[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
                continue

            strip = normalize_word_strip(crop, target_h=32)
            scale_x = strip.shape[1] / max(crop.shape[1], 1)

            if use_oracle_splits and wb.split_xs is not None:
                # Map GT splits (relative to wb.x) into padded strip coordinates
                splits = [int(round((sx + (wb.x - x1)) * scale_x)) for sx in wb.split_xs]
                splits = [s for s in splits if 2 < s < strip.shape[1] - 2]
            else:
                splits, _ = seg_fn(strip)

            glyphs = slice_strip_to_glyphs(strip, splits, out_size=32)
            if not glyphs:
                raw_pred = ""
                lev_pred = ""
                prob_pred = ""
            else:
                g_arr = np.stack(glyphs, axis=0)
                probs = rec_proba_fn(g_arr)
                raw_pred = "".join(IDX_TO_CHAR[int(i)] for i in probs.argmax(axis=1))
                lev_pred = decode_lexicon_levenshtein(raw_pred, rec.lexicon)
                prob_pred, _ = decode_lexicon_probabilistic(probs, rec.lexicon)

            gt = wb.text
            total += 1
            if raw_pred == gt:
                ok_raw += 1
            if lev_pred == gt:
                ok_lev += 1
            if prob_pred == gt:
                ok_prob += 1
            ed = levenshtein_distance(raw_pred, gt)
            char_sim_sum += max(0.0, 1.0 - ed / max(len(gt), len(raw_pred), 1))
            if len(examples) < 25:
                examples.append({
                    "image": rec.image_id,
                    "gt": gt,
                    "raw": raw_pred,
                    "lev": lev_pred,
                    "prob": prob_pred,
                    "n_splits": len(splits),
                })

    return {
        "n_words": total,
        "raw_word_acc": ok_raw / max(total, 1),
        "lev_lex_acc": ok_lev / max(total, 1),
        "prob_lex_acc": ok_prob / max(total, 1),
        "raw_char_sim": char_sim_sum / max(total, 1),
        "examples": examples,
    }


def evaluate_end_to_end_scenes(
    scenes: Sequence[SceneRecord],
    det_scorer_fn,
    seg_fn,
    rec_proba_fn,
    det_kwargs: Dict,
    iou_match: float = 0.40,
) -> Dict[str, float]:
    """
    Full 3-stage end-to-end evaluation on a scene list:
      Stage 1: Multi-scale 2D sliding window + morphological expansion -> boxes
      Stage 2: 1D character segmentation on each matched box
      Stage 3: 36-class character recognition + lexicon decoding

    Also computes detection Precision / Recall / F1 and end-to-end Word Recall
    (fraction of GT words both localized at IoU >= iou_match and correctly read).
    """
    n_gt_words = 0
    n_pred_boxes = 0
    n_det_tp = 0
    n_e2e_raw_ok = 0
    n_e2e_lev_ok = 0
    n_e2e_prob_ok = 0

    for rec in scenes:
        gray = load_scene_gray(rec)
        H, W = gray.shape
        pred_boxes, _ = detect_text_regions(gray, det_scorer_fn, **det_kwargs)
        n_pred_boxes += len(pred_boxes)
        n_gt_words += len(rec.words)

        used_pred = set()
        for wb in rec.words:
            gt_b = (wb.x, wb.y, wb.w, wb.h)
            best_j = None
            best_iou = 0.0
            for j, pb in enumerate(pred_boxes):
                if j in used_pred:
                    continue
                v = box_iou(gt_b, pb[:4])
                if v > best_iou:
                    best_iou = v
                    best_j = j

            if best_j is not None and best_iou >= iou_match:
                n_det_tp += 1
                used_pred.add(best_j)
                px, py, pw, ph, _ = pred_boxes[best_j]
                crop = gray[max(0, py) : min(H, py + ph), max(0, px) : min(W, px + pw)]
                if crop.shape[0] < 4 or crop.shape[1] < 4:
                    continue
                strip = normalize_word_strip(crop, target_h=32)
                splits, _ = seg_fn(strip)
                glyphs = slice_strip_to_glyphs(strip, splits, out_size=32)
                if not glyphs:
                    continue
                probs = rec_proba_fn(np.stack(glyphs, axis=0))
                raw_pred = "".join(IDX_TO_CHAR[int(i)] for i in probs.argmax(axis=1))
                lev_pred = decode_lexicon_levenshtein(raw_pred, rec.lexicon)
                prob_pred, _ = decode_lexicon_probabilistic(probs, rec.lexicon)
                if raw_pred == wb.text:
                    n_e2e_raw_ok += 1
                if lev_pred == wb.text:
                    n_e2e_lev_ok += 1
                if prob_pred == wb.text:
                    n_e2e_prob_ok += 1

    det_prec = n_det_tp / max(n_pred_boxes, 1)
    det_rec = n_det_tp / max(n_gt_words, 1)
    det_f1 = 2 * det_prec * det_rec / max(det_prec + det_rec, 1e-9)

    return {
        "n_scenes": len(scenes),
        "n_gt_words": n_gt_words,
        "n_pred_boxes": n_pred_boxes,
        "det_tp": n_det_tp,
        "det_precision": det_prec,
        "det_recall": det_rec,
        "det_f1": det_f1,
        "e2e_raw_acc": n_e2e_raw_ok / max(n_gt_words, 1),
        "e2e_lev_acc": n_e2e_lev_ok / max(n_gt_words, 1),
        "e2e_prob_acc": n_e2e_prob_ok / max(n_gt_words, 1),
    }


def extract_weak_real_glyphs_from_svt(records: Sequence[SceneRecord], seg_fn) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract weakly-labeled character crops from svt_train words where the 1D segmenter
    produces exact character count == len(word) (zero leakage from svt_test!).
    """
    Xs, ys = [], []
    for rec in records:
        gray = load_scene_gray(rec)
        H, W = gray.shape
        for wb in rec.words:
            crop = gray[wb.y : min(H, wb.y + wb.h), wb.x : min(W, wb.x + wb.w)]
            if crop.shape[0] < 8 or crop.shape[1] < 8:
                continue
            strip = normalize_word_strip(crop, target_h=32)
            # Uniform equal-width approximation + segmenter agreement check
            splits, _ = seg_fn(strip)
            glyphs = slice_strip_to_glyphs(strip, splits, out_size=32)
            if len(glyphs) == len(wb.text):
                for g, ch in zip(glyphs, wb.text):
                    if ch in CHAR_TO_IDX:
                        Xs.append(g)
                        ys.append(CHAR_TO_IDX[ch])
            else:
                # Fallback uniform slicing only for high-aspect clean crops
                L = len(wb.text)
                if L >= 2:
                    u_splits = [int(round(strip.shape[1] * k / L)) for k in range(1, L)]
                    u_glyphs = slice_strip_to_glyphs(strip, u_splits, out_size=32)
                    if len(u_glyphs) == L:
                        for g, ch in zip(u_glyphs, wb.text):
                            if ch in CHAR_TO_IDX:
                                Xs.append(g)
                                ys.append(CHAR_TO_IDX[ch])
    return np.stack(Xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)


# ---------------------------------------------------------------------------
# Publication Showcase Figures (saved to projects/python/photo_ocr/assets/)
# ---------------------------------------------------------------------------

def make_synthesis_showcase(
    train_fonts: FontCache,
    bg_train: Sequence[np.ndarray],
    svt_test: Sequence[SceneRecord],
    seg_fn,
) -> None:
    """
    Figure 1: Artificial Data Synthesis & Elastic Distortion Showcase
    (Recreating Lecture 18 Slides 19-23 side by side with real SVT glyphs).
    """
    rng = np.random.default_rng(77)
    fig = plt.figure(figsize=(13.5, 6.2), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 1.35], height_ratios=[1, 1], wspace=0.22, hspace=0.34)

    # Panel A: Real SVT characters (4x4 mosaic)
    real_crops = []
    for rec in svt_test[:40]:
        gray = load_scene_gray(rec)
        for wb in rec.words:
            if len(real_crops) >= 16:
                break
            if wb.h >= 24 and len(wb.text) >= 3:
                crop = gray[wb.y : wb.y + wb.h, wb.x : wb.x + wb.w]
                strip = normalize_word_strip(crop, target_h=32)
                L = len(wb.text)
                u_splits = [int(round(strip.shape[1] * k / L)) for k in range(1, L)]
                gs_list = slice_strip_to_glyphs(strip, u_splits, out_size=32)
                if gs_list:
                    real_crops.append(gs_list[min(1, len(gs_list) - 1)])
        if len(real_crops) >= 16:
            break

    def mosaic(imgs, rows=4, cols=4, pad=2):
        h, w = imgs[0].shape
        out = np.ones((rows * h + (rows - 1) * pad, cols * w + (cols - 1) * pad), dtype=np.float32) * 0.92
        for idx, im in enumerate(imgs[: rows * cols]):
            r, c = divmod(idx, cols)
            y0, x0 = r * (h + pad), c * (w + pad)
            out[y0 : y0 + h, x0 : x0 + w] = im
        return out

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(mosaic(real_crops), cmap="gray", vmin=0, vmax=1)
    ax1.set_title("A. Real SVT Scene Glyphs\n(Google Street View)", fontsize=10, fontweight="bold", color="#1e293b")
    ax1.axis("off")

    # Panel B: Clean Fonts vs Random Pixel Noise (Slide 23 control)
    sample_chars = list("ANTIQMALLOPEN725")
    clean_imgs = [synthesize_glyph(c, train_fonts, bg_train, "clean", rng) for c in sample_chars]
    noise_imgs = [synthesize_glyph(c, train_fonts, bg_train, "pixel_noise", rng) for c in sample_chars]
    full_imgs = [synthesize_glyph(c, train_fonts, bg_train, "full", rng) for c in sample_chars]

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(mosaic(full_imgs), cmap="gray", vmin=0, vmax=1)
    ax2.set_title("B. Coates–Wang–Simard Synthesis\n(Fonts + Real BG + Elastic + Blur)", fontsize=10, fontweight="bold", color="#0f4c81")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.imshow(mosaic(clean_imgs), cmap="gray", vmin=0, vmax=1)
    ax3.set_title("C. Clean Fonts Only\n(Uniform BG, Zero Distortion)", fontsize=10, fontweight="bold", color="#475569")
    ax3.axis("off")

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.imshow(mosaic(noise_imgs), cmap="gray", vmin=0, vmax=1)
    ax4.set_title("D. Random Pixel Noise Control\n($x_i \\leftarrow x_i + \\epsilon_i$, Slide 23)", fontsize=10, fontweight="bold", color="#b91c1c")
    ax4.axis("off")

    # Panel E (Right tall): Simard et al. (2003) Smooth Elastic Mesh Warp Grid (Slide 21 recreation!)
    ax5 = fig.add_subplot(gs[:, 2])
    base_font = train_fonts.get(0, 56)
    mask_A = render_clean_glyph_mask("A", base_font, out_size=48, pad_frac=0.14)
    # Render a 3x3 grid of elastic warps of 'A' with overlaid deformed coordinate grid lines!
    sub_gs = gs[:, 2].subgridspec(3, 3, wspace=0.06, hspace=0.06)
    ax5.axis("off")
    ax5.set_title(
        "E. Smooth Elastic Displacement Fields\n($\\Delta x = \\alpha(G_\\sigma * U_x)$, Simard et al., 2003)",
        fontsize=10,
        fontweight="bold",
        color="#0f4c81",
        pad=14,
    )
    for idx_e in range(9):
        r, c = divmod(idx_e, 3)
        sax = fig.add_subplot(sub_gs[r, c])
        if idx_e == 0:
            w_im = mask_A
            dx = np.zeros_like(mask_A)
            dy = np.zeros_like(mask_A)
            lbl = "Original"
        else:
            alpha_v = 1.4 + 0.32 * idx_e
            w_im, dx, dy = elastic_warp(mask_A, alpha=alpha_v, sigma=5.2, rng=rng, mode="constant")
            lbl = f"α={alpha_v:.1f}"
        # Render dark bg + bright glyph (matching slide 21 aesthetics)
        sax.imshow(0.18 + 0.78 * w_im, cmap="gray", vmin=0, vmax=1)
        # Overlay deformed coordinate mesh lines
        grid_pts = np.linspace(4, 44, 7)
        xs_line = np.arange(48)
        for gp in grid_pts:
            gi = int(round(gp))
            sax.plot(xs_line - dx[gi, :], np.full(48, gi) - dy[gi, :], color="#38bdf8", lw=0.65, alpha=0.72)
            sax.plot(np.full(48, gi) - dx[:, gi], xs_line - dy[:, gi], color="#38bdf8", lw=0.65, alpha=0.72)
        sax.text(2, 7, lbl, fontsize=6.5, color="#fef08a", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", ec="none", alpha=0.72))
        sax.set_xlim(0, 47)
        sax.set_ylim(47, 0)
        sax.axis("off")

    fig.savefig(ASSETS_DIR / "fig_synthesis_grid.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_lula_pipeline_figure(
    lula_rec: SceneRecord,
    det_scorer_fn,
    seg_fn,
    rec_proba_fn,
    det_kwargs: Dict,
) -> Dict:
    """
    Figure 2: End-to-End Live Trace on Andrew Ng's iconic Lecture 18 storefront
    (SVT img/06_08.jpg — LULA B'S ANTIQUE MALL).
    """
    rgb = load_scene_rgb(lula_rec)
    gray = load_scene_gray(lula_rec)
    H, W = gray.shape

    pred_boxes, maps = detect_text_regions(gray, det_scorer_fn, return_maps=True, **det_kwargs)
    heatmap = maps["heatmap"]
    expanded = maps["expanded"]
    bscale = float(maps["base_scale"][0])

    # Run Stage 2 + Stage 3 on ANTIQUE word (ground-truth crop for crisp 1D trace)
    target_wb = [w for w in lula_rec.words if w.text == "ANTIQUE"][0]
    px = max(2, int(round(target_wb.h * 0.08)))
    crop_ant = gray[
        max(0, target_wb.y - 3) : min(H, target_wb.y + target_wb.h + 3),
        max(0, target_wb.x - px) : min(W, target_wb.x + target_wb.w + px),
    ]
    strip_ant = normalize_word_strip(crop_ant, target_h=32)
    splits_ant, curve_ant = seg_fn(strip_ant)
    glyphs_ant = slice_strip_to_glyphs(strip_ant, splits_ant, out_size=32)
    probs_ant = rec_proba_fn(np.stack(glyphs_ant, axis=0)) if glyphs_ant else np.zeros((0, NUM_CLASSES))
    raw_ant = "".join(IDX_TO_CHAR[int(i)] for i in probs_ant.argmax(axis=1))
    prob_ant, _ = decode_lexicon_probabilistic(probs_ant, lula_rec.lexicon)

    fig = plt.figure(figsize=(13.8, 7.6), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], wspace=0.18, hspace=0.34)

    # Panel A: Original storefront + GT (green dashed) & Predicted (crimson solid) boxes
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(rgb)
    for wb in lula_rec.words:
        ax1.add_patch(patches.Rectangle((wb.x, wb.y), wb.w, wb.h, lw=1.8, ec="#16a34a", fc="none", ls="--"))
    for (bx, by, bw, bh, sc) in pred_boxes[:12]:
        ax1.add_patch(patches.Rectangle((bx, by), bw, bh, lw=2.0, ec="#dc2626", fc="none"))
    ax1.set_title("Stage 1a: Storefront Detection (SVT img/06_08.jpg)\nGreen dashed = GT, Red solid = Multi-scale CNN + Expansion",
                  fontsize=9.5, fontweight="bold", color="#1e293b")
    ax1.axis("off")

    # Panel B: 2D Sliding-Window Heatmap + Morphological Expansion Overlay
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(heatmap, cmap="inferno", vmin=0, vmax=1)
    # Overlay expanded connected-component contours
    ax2.contour(expanded, levels=[0.5], colors=["#38bdf8"], linewidths=1.3)
    for (bx, by, bw, bh, sc) in pred_boxes[:12]:
        ax2.add_patch(
            patches.Rectangle((bx * bscale, by * bscale), bw * bscale, bh * bscale, lw=1.4, ec="#4ade80", fc="none")
        )
    ax2.set_title("Stage 1b: 2D Sliding-Window Heatmap $P(\\mathrm{text}\\mid x)$\nCyan contour = Morphological Expansion $M \\oplus B_{r_x,r_y}$",
                  fontsize=9.5, fontweight="bold", color="#1e293b")
    ax2.axis("off")

    # Panel C: Stage 2 — 1D Sliding-Window Character Segmentation on "ANTIQUE"
    sub_c = gs[1, 0].subgridspec(2, 1, height_ratios=[1.0, 1.2], hspace=0.12)
    ax3a = fig.add_subplot(sub_c[0])
    ax3a.imshow(strip_ant, cmap="gray", aspect="auto", vmin=0, vmax=1)
    for sx in splits_ant:
        ax3a.axvline(sx, color="#dc2626", lw=1.8)
    ax3a.set_title(f'Stage 2: 1D Sliding-Window Split Classifier on "ANTIQUE" ({len(splits_ant)} cuts -> {len(glyphs_ant)} glyphs)',
                   fontsize=9.5, fontweight="bold", color="#1e293b")
    ax3a.set_xticks([])
    ax3a.set_yticks([])

    ax3b = fig.add_subplot(sub_c[1])
    xs_c = np.arange(len(curve_ant))
    ax3b.fill_between(xs_c, 0, curve_ant, color="#2563eb", alpha=0.18)
    ax3b.plot(xs_c, curve_ant, color="#1d4ed8", lw=1.8, label="$P(\\mathrm{split}\\mid x)$")
    ax3b.axhline(0.48, color="#64748b", ls="--", lw=1.0, label="NMS threshold $\\tau=0.48$")
    for sx in splits_ant:
        ax3b.scatter([sx], [curve_ant[sx]], color="#dc2626", s=34, zorder=5)
    ax3b.set_xlim(0, len(curve_ant) - 1)
    ax3b.set_ylim(0, 1.05)
    ax3b.set_xlabel("Horizontal pixel coordinate $x$ (height-normalised strip $H=32$)", fontsize=8.5)
    ax3b.set_ylabel("Split prob.", fontsize=8.5)
    ax3b.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax3b.grid(alpha=0.25)

    # Panel D: Stage 3 — Per-Character CNN Softmax Top-1 Predictions & Lexicon Decoding
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis("off")
    n_show = min(len(glyphs_ant), 9)
    sub_d = gs[1, 1].subgridspec(2, max(n_show, 1), height_ratios=[1.1, 1.0], wspace=0.14, hspace=0.35)
    ax4.set_title(
        f'Stage 3: 36-Class CNN Recognition  |  Raw: "{raw_ant}"  →  Lexicon MAP: "{prob_ant}"',
        fontsize=9.5,
        fontweight="bold",
        color="#0f4c81",
        pad=12,
    )
    for i in range(n_show):
        gax = fig.add_subplot(sub_d[0, i])
        gax.imshow(glyphs_ant[i], cmap="gray", vmin=0, vmax=1)
        top_idx = int(probs_ant[i].argmax())
        top_p = float(probs_ant[i, top_idx])
        top_ch = IDX_TO_CHAR[top_idx]
        gax.set_title(f"{top_ch}\n({top_p:.2f})", fontsize=8, fontweight="bold",
                      color="#15803d" if (i < len("ANTIQUE") and top_ch == "ANTIQUE"[i]) else "#b45309")
        gax.axis("off")

        bax = fig.add_subplot(sub_d[1, i])
        top3 = np.argsort(-probs_ant[i])[:3]
        labels = [IDX_TO_CHAR[int(k)] for k in top3][::-1]
        vals = [float(probs_ant[i, k]) for k in top3][::-1]
        cols = ["#cbd5e1", "#93c5fd", "#1d4ed8"]
        bax.barh(range(3), vals, color=cols, height=0.65)
        bax.set_yticks(range(3))
        bax.set_yticklabels(labels, fontsize=7)
        bax.set_xlim(0, 1.05)
        bax.set_xticks([])
        for sp in ("top", "right", "bottom"):
            bax.spines[sp].set_visible(False)

    fig.savefig(ASSETS_DIR / "fig_lula_pipeline.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "lula_pred_boxes": len(pred_boxes),
        "lula_antique_splits": [int(s) for s in splits_ant],
        "lula_antique_curve": [round(float(v), 4) for v in curve_ant],
        "lula_antique_raw": raw_ant,
        "lula_antique_lex": prob_ant,
    }


def make_svt_and_synth_galleries(
    svt_test: Sequence[SceneRecord],
    synth_scenes: Sequence[SceneRecord],
    det_scorer_fn,
    seg_fn,
    rec_proba_fn,
    det_kwargs_svt: Dict,
    det_kwargs_synth: Dict,
) -> None:
    """Save qualitative galleries for Real SVT-test (6 scenes) and Held-Out Synthetic Scenes (4 scenes)."""
    # 1. Real SVT-test gallery (pick 6 scenes with clear word annotations)
    chosen_svt = []
    for rec in svt_test:
        if len(rec.words) >= 2 and max(w.h for w in rec.words) >= 42:
            chosen_svt.append(rec)
        if len(chosen_svt) >= 6:
            break

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.2), dpi=165, facecolor="white")
    for ax, rec in zip(axes.flat, chosen_svt):
        rgb = load_scene_rgb(rec)
        gray = load_scene_gray(rec)
        H, W = gray.shape
        pboxes, _ = detect_text_regions(gray, det_scorer_fn, **det_kwargs_svt)
        ax.imshow(rgb)
        gt_labels = []
        for wb in rec.words:
            ax.add_patch(patches.Rectangle((wb.x, wb.y), wb.w, wb.h, lw=1.6, ec="#16a34a", fc="none", ls="--"))
            crop = gray[wb.y : min(H, wb.y + wb.h), wb.x : min(W, wb.x + wb.w)]
            strip = normalize_word_strip(crop, target_h=32)
            splits, _ = seg_fn(strip)
            gs = slice_strip_to_glyphs(strip, splits, out_size=32)
            if gs:
                pr = rec_proba_fn(np.stack(gs, axis=0))
                raw_s = "".join(IDX_TO_CHAR[int(i)] for i in pr.argmax(axis=1))
                lex_s, _ = decode_lexicon_probabilistic(pr, rec.lexicon)
            else:
                raw_s, lex_s = "", ""
            gt_labels.append(f"{wb.text}→{lex_s}")
        for (bx, by, bw, bh, _) in pboxes[:10]:
            ax.add_patch(patches.Rectangle((bx, by), bw, bh, lw=1.5, ec="#dc2626", fc="none"))
        ax.set_title(f"{rec.image_id}  |  " + ", ".join(gt_labels[:2]), fontsize=8.5, fontweight="bold", color="#1e293b")
        ax.axis("off")
    fig.suptitle("Zero-Shot Synthetic-to-Real Transfer on Street View Text (SVT-test)\nGreen dashed = GT box, Red solid = Predicted box; Title shows GT → MAP Lexicon Prediction",
                 fontsize=10.5, fontweight="bold", color="#0f172a", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ASSETS_DIR / "fig_svt_gallery.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Held-out Synthetic Street Scenes gallery (4 scenes, unseen test fonts)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=165, facecolor="white")
    for ax, rec in zip(axes.flat, synth_scenes[:4]):
        rgb = load_scene_rgb(rec)
        gray = load_scene_gray(rec)
        pboxes, _ = detect_text_regions(gray, det_scorer_fn, **det_kwargs_synth)
        ax.imshow(rgb)
        for wb in rec.words:
            ax.add_patch(patches.Rectangle((wb.x, wb.y), wb.w, wb.h, lw=1.8, ec="#16a34a", fc="none", ls="--"))
            if wb.split_xs:
                for sx in wb.split_xs:
                    ax.plot([wb.x + sx, wb.x + sx], [wb.y + 2, wb.y + wb.h - 2], color="#38bdf8", lw=0.9, alpha=0.85)
        for (bx, by, bw, bh, _) in pboxes:
            ax.add_patch(patches.Rectangle((bx, by), bw, bh, lw=1.7, ec="#dc2626", fc="none"))
        ax.set_title(f"{rec.image_id} (Unseen Test Fonts)  |  GT: {', '.join(w.text for w in rec.words)}",
                     fontsize=8.8, fontweight="bold", color="#1e293b")
        ax.axis("off")
    fig.suptitle("Held-Out Synthetic Street Scenes (Exact Word + Character + Split Ground Truth)\nGreen dashed = GT Word Box, Cyan ticks = GT Character Splits, Red solid = CNN Detector",
                 fontsize=10.5, fontweight="bold", color="#0f172a", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ASSETS_DIR / "fig_synth_scenes.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    start_all = t0()
    print(f"=== Photo OCR Empirical Suite | Device: {get_device()} ===")

    # 0. Load Official SVT Splits & Prepare Disjoint Font + Background Banks
    svt_train = load_svt_split(SVT_ROOT, "train")
    svt_test = load_svt_split(SVT_ROOT, "test")
    lula_rec = [r for r in svt_train if r.image_id == "img/06_08.jpg"][0]
    print(f"SVT loaded: train={len(svt_train)} scenes ({sum(len(r.words) for r in svt_train)} words), "
          f"test={len(svt_test)} scenes ({sum(len(r.words) for r in svt_test)} words)")

    train_fonts = FontCache(TRAIN_FONT_PATHS)
    test_fonts = FontCache(TEST_FONT_PATHS)
    rng_bg = np.random.default_rng(42)
    bg_train = sample_nontext_backgrounds(svt_train, n_patches=900, patch_size=(64, 64), rng=rng_bg, max_images=100)
    bg_test = sample_nontext_backgrounds(svt_test, n_patches=600, patch_size=(64, 64), rng=rng_bg, max_images=80)
    backdrops_test = sample_nontext_backdrops_rgb(svt_test[:90], n_scenes=50, out_size=(480, 320), rng=np.random.default_rng(321))
    synth_scenes = generate_synthetic_street_scenes(50, backdrops_test, test_fonts, seed=999)
    print(f"Background banks: train={len(bg_train)}, test={len(bg_test)} | Held-out synth scenes={len(synth_scenes)} "
          f"({sum(len(r.words) for r in synth_scenes)} words)")

    # Fixed held-out unseen-font glyph test set (3,600 glyphs = 100 per class)
    X_glyph_test, y_glyph_test = generate_glyph_dataset(100, test_fonts, bg_test, regime="full", seed=2025)
    X_glyph_val, y_glyph_val = generate_glyph_dataset(30, test_fonts, bg_test, regime="full", seed=2024)
    F_glyph_test = extract_hog_batch(X_glyph_test)
    print(f"Unseen-font glyph test set: {X_glyph_test.shape}, HOG dim={F_glyph_test.shape[1]}")

    metrics: Dict = {
        "dataset_summary": {
            "svt_train_scenes": len(svt_train),
            "svt_train_words": sum(len(r.words) for r in svt_train),
            "svt_test_scenes": len(svt_test),
            "svt_test_words": sum(len(r.words) for r in svt_test),
            "svt_avg_lexicon": round(float(np.mean([len(r.lexicon) for r in svt_test])), 1),
            "train_fonts": len(train_fonts),
            "test_fonts": len(test_fonts),
            "hog_glyph_dim": int(F_glyph_test.shape[1]),
            "synth_scenes": len(synth_scenes),
            "synth_scene_words": sum(len(r.words) for r in synth_scenes),
            "glyph_test_size": int(len(y_glyph_test)),
        }
    }

    # -----------------------------------------------------------------------
    # MODULE D FIRST (Stage 2: 1D Character Segmentation) so we can use the
    # trained 1D segmenter when evaluating cropped real SVT words in Modules A-C!
    # -----------------------------------------------------------------------
    print("\n--- Module D: Stage 2 (1D Sliding-Window Character Segmentation) ---")
    t_s = t0()
    X_seg_tr, y_seg_tr = generate_segmentation_dataset(750, train_fonts, bg_train, seed=101)
    X_seg_va, y_seg_va = generate_segmentation_dataset(150, test_fonts, bg_test, seed=102)
    F_seg_tr = extract_hog_seg_batch(X_seg_tr)
    F_seg_va = extract_hog_seg_batch(X_seg_va)
    print(f"Seg patches: train={X_seg_tr.shape} (pos={y_seg_tr.mean():.2f}), val={X_seg_va.shape}, HOG dim={F_seg_tr.shape[1]}")

    seg_lr = train_hog_logreg(F_seg_tr, y_seg_tr, C=1.0)
    seg_mlp = train_hog_mlp(F_seg_tr, y_seg_tr, hidden=(128,), alpha=1e-3, max_iter=60)
    seg_cnn, _ = train_cnn(X_seg_tr, y_seg_tr, num_classes=2, X_val=X_seg_va, y_val=y_seg_va, epochs=12, batch_size=128, seed=101)

    seg_patch_auc = {
        "HOG + L2 LogReg": float(roc_auc_score(y_seg_va, seg_lr.predict_proba(F_seg_va)[:, 1])),
        "HOG + MLP": float(roc_auc_score(y_seg_va, seg_mlp.predict_proba(F_seg_va)[:, 1])),
        "Lightweight CNN": float(roc_auc_score(y_seg_va, predict_cnn_proba(seg_cnn, X_seg_va)[:, 1])),
    }

    # Evaluate strip-level 1D segmentation on 180 held-out unseen-font word strips
    rng_strip = np.random.default_rng(505)
    test_strips = []
    for _ in range(180):
        from synth_engine import SIGNAGE_WORDS
        w = SIGNAGE_WORDS[int(rng_strip.integers(0, len(SIGNAGE_WORDS)))]
        if len(w) < 3:
            continue
        f = test_fonts.get(int(rng_strip.integers(0, len(test_fonts))), 42)
        bg = bg_test[int(rng_strip.integers(0, len(bg_test)))]
        strip, spans, split_xs = render_word_strip_with_gt(w, f, bg, rng_strip, strip_height=32)
        test_strips.append((w, strip, split_xs))

    seg_methods = {
        "Vertical Projection (Heuristic)": lambda st: segment_vertical_projection(st),
        "1D Sliding Window (HOG + LogReg)": lambda st: segment_1d_sliding_window(
            st, lambda P: seg_lr.predict_proba(extract_hog_seg_batch(P))[:, 1], stride=2, prob_thresh=0.50
        ),
        "1D Sliding Window (HOG + MLP)": lambda st: segment_1d_sliding_window(
            st, lambda P: seg_mlp.predict_proba(extract_hog_seg_batch(P))[:, 1], stride=2, prob_thresh=0.50
        ),
        "1D Sliding Window (CNN)": lambda st: segment_1d_sliding_window(
            st, lambda P: predict_cnn_proba(seg_cnn, P)[:, 1], stride=2, prob_thresh=0.48
        ),
    }

    seg_results = []
    for name, fn in seg_methods.items():
        tp = fp = fn_cnt = exact_cnt = over_seg = under_seg = 0
        for w, st, gt_sp in test_strips:
            pred_sp, _ = fn(st)
            t_i, f_p, f_n = evaluate_segmentation_splits(pred_sp, gt_sp, tol_px=3)
            tp += t_i
            fp += f_p
            fn_cnt += f_n
            if len(pred_sp) == len(gt_sp):
                exact_cnt += 1
            elif len(pred_sp) > len(gt_sp):
                over_seg += 1
            else:
                under_seg += 1
        prec = tp / max(tp + fp, 1)
        rec_s = tp / max(tp + fn_cnt, 1)
        f1_s = 2 * prec * rec_s / max(prec + rec_s, 1e-9)
        seg_results.append({
            "method": name,
            "patch_auc": seg_patch_auc.get(
                "HOG + L2 LogReg" if "LogReg" in name else "HOG + MLP" if "MLP" in name else "Lightweight CNN" if "CNN" in name else "",
                None,
            ),
            "precision": round(prec, 4),
            "recall": round(rec_s, 4),
            "f1": round(f1_s, 4),
            "exact_count_acc": round(exact_cnt / len(test_strips), 4),
            "over_seg_rate": round(over_seg / len(test_strips), 4),
            "under_seg_rate": round(under_seg / len(test_strips), 4),
        })
        print(f"  {name:35s} | F1={f1_s:.3f} (P={prec:.3f}, R={rec_s:.3f}) | ExactLen={exact_cnt/len(test_strips):.3f}")

    metrics["stage2_segmentation"] = seg_results
    print(f"Stage 2 done in {t0() - t_s:.1f}s")

    seg_cnn_fn = seg_methods["1D Sliding Window (CNN)"]
    seg_mlp_fn = seg_methods["1D Sliding Window (HOG + MLP)"]

    # -----------------------------------------------------------------------
    # MODULE C: Stage 3 — 36-Class Character Recognition (Classical ML vs CNN)
    # -----------------------------------------------------------------------
    print("\n--- Module C: Stage 3 (36-Class Character Recognition: Classical ML vs CNN) ---")
    t_c = t0()
    # 600 per class = 21,600 synthetic training glyphs
    X_glyph_tr, y_glyph_tr = generate_glyph_dataset(600, train_fonts, bg_train, regime="full", seed=42)
    F_glyph_tr = extract_hog_batch(X_glyph_tr)

    # Also extract weak real SVT_train glyphs for real-only & mixed comparison
    X_real_tr, y_real_tr = extract_weak_real_glyphs_from_svt(svt_train, seg_cnn_fn)
    print(f"Glyph train={X_glyph_tr.shape}, weak real svt_train glyphs={X_real_tr.shape}")

    stage3_models = {}
    stage3_rows = []

    def benchmark_rec_model(name: str, proba_fn, n_params: int) -> None:
        t_inf = t0()
        probs_test = proba_fn(X_glyph_test)
        inf_ms = (t0() - t_inf) * 1000.0 / (len(X_glyph_test) / 1000.0)
        preds = probs_test.argmax(axis=1)
        top1 = float((preds == y_glyph_test).mean())
        top3 = float(np.mean([y_glyph_test[i] in np.argsort(-probs_test[i])[:3] for i in range(len(y_glyph_test))]))
        mf1 = float(f1_score(y_glyph_test, preds, average="macro"))

        # Zero-shot transfer to ALL 647 real SVT-test cropped words!
        svt_eval = evaluate_cropped_words(svt_test, seg_cnn_fn, proba_fn, use_oracle_splits=False)
        row = {
            "model": name,
            "params": n_params,
            "unseen_font_top1": round(top1, 4),
            "unseen_font_top3": round(top3, 4),
            "unseen_font_macro_f1": round(mf1, 4),
            "svt_raw_word_acc": round(svt_eval["raw_word_acc"], 4),
            "svt_lev_lex_acc": round(svt_eval["lev_lex_acc"], 4),
            "svt_prob_lex_acc": round(svt_eval["prob_lex_acc"], 4),
            "svt_raw_char_sim": round(svt_eval["raw_char_sim"], 4),
            "ms_per_1k_glyphs": round(inf_ms, 1),
        }
        stage3_rows.append(row)
        print(f"  {name:30s} | UnseenGlyph={top1:.3f} (Top3={top3:.3f}) | "
              f"SVT-test Raw={svt_eval['raw_word_acc']:.3f} Lev={svt_eval['lev_lex_acc']:.3f} MAP={svt_eval['prob_lex_acc']:.3f}")

    # 1. Raw Pixels + L2 LogReg
    raw_lr = train_raw_logreg(X_glyph_tr[:10800], y_glyph_tr[:10800], C=0.25)
    benchmark_rec_model(
        "Raw Pixels + L2 LogReg",
        lambda X: raw_lr.predict_proba(X.reshape(len(X), -1)),
        n_params=int(raw_lr.named_steps["lr"].coef_.size + raw_lr.named_steps["lr"].intercept_.size),
    )

    # 2. HOG + L2 LogReg
    hog_lr = train_hog_logreg(F_glyph_tr, y_glyph_tr, C=1.5)
    benchmark_rec_model(
        "HOG + L2 LogReg",
        lambda X: hog_lr.predict_proba(extract_hog_batch(X)),
        n_params=int(hog_lr.named_steps["lr"].coef_.size + hog_lr.named_steps["lr"].intercept_.size),
    )

    # 3. HOG + Calibrated Linear SVM
    hog_svm = train_hog_svm(F_glyph_tr, y_glyph_tr, C=0.4)
    benchmark_rec_model(
        "HOG + Linear SVM (Platt)",
        lambda X: hog_svm.predict_proba(extract_hog_batch(X)),
        n_params=int(F_glyph_tr.shape[1] * NUM_CLASSES + NUM_CLASSES),
    )

    # 4. HOG + MLP
    hog_mlp = train_hog_mlp(F_glyph_tr, y_glyph_tr, hidden=(224,), alpha=8e-4, max_iter=85)
    mlp_params = sum(w.size for w in hog_mlp.named_steps["mlp"].coefs_) + sum(b.size for b in hog_mlp.named_steps["mlp"].intercepts_)
    benchmark_rec_model(
        "HOG + MLP (224 hidden)",
        lambda X: hog_mlp.predict_proba(extract_hog_batch(X)),
        n_params=int(mlp_params),
    )

    # 5. Lightweight GlyphCNN (Synthetic Only - Zero-Shot Transfer)
    glyph_cnn, cnn_hist = train_cnn(
        X_glyph_tr, y_glyph_tr, num_classes=NUM_CLASSES,
        X_val=X_glyph_val, y_val=y_glyph_val,
        epochs=18, batch_size=128, lr=1.5e-3, seed=42,
    )
    cnn_params = sum(p.numel() for p in glyph_cnn.parameters())
    benchmark_rec_model(
        "Lightweight CNN (Synth Only)",
        lambda X: predict_cnn_proba(glyph_cnn, X),
        n_params=int(cnn_params),
    )

    # 6. Lightweight GlyphCNN (Real SVT_train Only vs Mixed Synth + Real SVT_train)
    glyph_cnn_real, _ = train_cnn(
        X_real_tr, y_real_tr, num_classes=NUM_CLASSES,
        X_val=X_glyph_val, y_val=y_glyph_val,
        epochs=25, batch_size=64, lr=1.5e-3, seed=42,
    )
    benchmark_rec_model(
        "Lightweight CNN (SVT-train Real Only)",
        lambda X: predict_cnn_proba(glyph_cnn_real, X),
        n_params=int(cnn_params),
    )

    # Mixed: Synth + 5x oversampled real svt_train crops
    X_mix = np.concatenate([X_glyph_tr, np.repeat(X_real_tr, 4, axis=0)], axis=0)
    y_mix = np.concatenate([y_glyph_tr, np.repeat(y_real_tr, 4, axis=0)], axis=0)
    glyph_cnn_mix, _ = train_cnn(
        X_mix, y_mix, num_classes=NUM_CLASSES,
        X_val=X_glyph_val, y_val=y_glyph_val,
        epochs=18, batch_size=128, lr=1.5e-3, seed=42,
    )
    benchmark_rec_model(
        "Lightweight CNN (Synth + SVT-train)",
        lambda X: predict_cnn_proba(glyph_cnn_mix, X),
        n_params=int(cnn_params),
    )

    # Top confusion pairs for GlyphCNN (Synth Only) on unseen fonts
    probs_cnn_test = predict_cnn_proba(glyph_cnn, X_glyph_test)
    preds_cnn_test = probs_cnn_test.argmax(axis=1)
    conf_counts: Dict[Tuple[str, str], int] = {}
    for yt, yp in zip(y_glyph_test, preds_cnn_test):
        if yt != yp:
            key = (IDX_TO_CHAR[int(yt)], IDX_TO_CHAR[int(yp)])
            conf_counts[key] = conf_counts.get(key, 0) + 1
    top_conf = sorted(conf_counts.items(), key=lambda kv: kv[1], reverse=True)[:12]
    per_class_acc = [
        {
            "char": IDX_TO_CHAR[c],
            "acc": round(float((preds_cnn_test[y_glyph_test == c] == c).mean()), 4),
        }
        for c in range(NUM_CLASSES)
    ]

    metrics["stage3_recognition"] = {
        "models": stage3_rows,
        "top_confusions": [{"true": k[0], "pred": k[1], "count": v} for k, v in top_conf],
        "per_class_acc": per_class_acc,
        "cnn_history": cnn_hist,
        "weak_real_train_glyphs": int(len(y_real_tr)),
    }
    print(f"Stage 3 done in {t0() - t_c:.1f}s")

    # -----------------------------------------------------------------------
    # MODULE A: Controlled 4-Way Distortion Ablation (Lecture 18, Slides 19-23)
    # -----------------------------------------------------------------------
    print("\n--- Module A: Controlled 4-Way Artificial Data Synthesis Ablation (N=10,800) ---")
    t_a = t0()
    ablation_rows = []
    regimes = [
        ("clean", "Clean Fonts Only (Uniform BG)"),
        ("pixel_noise", "Clean + Random Gaussian Pixel Noise (Slide 23)"),
        ("bg_photometric", "Multi-Font + Real SVT BG + Blur/Lighting"),
        ("full", "Full Coates–Wang–Simard (+ Elastic & Affine)"),
    ]
    for reg_key, reg_label in regimes:
        Xr, yr = generate_glyph_dataset(300, train_fonts, bg_train, regime=reg_key, seed=303)
        # Train both HOG+MLP and CNN at fixed budget N=10,800
        Fr = extract_hog_batch(Xr)
        m_mlp = train_hog_mlp(Fr, yr, hidden=(192,), alpha=1e-3, max_iter=65)
        m_cnn, _ = train_cnn(Xr, yr, num_classes=NUM_CLASSES, epochs=14, batch_size=128, lr=1.5e-3, seed=303)

        acc_mlp_synth = float((m_mlp.predict(F_glyph_test) == y_glyph_test).mean())
        acc_cnn_synth = float((predict_cnn_proba(m_cnn, X_glyph_test).argmax(axis=1) == y_glyph_test).mean())

        # Evaluate zero-shot real SVT-test transfer (first 120 scenes = ~310 words for fast ablation)
        svt_sub = svt_test[:120]
        svt_cnn = evaluate_cropped_words(svt_sub, seg_cnn_fn, lambda X: predict_cnn_proba(m_cnn, X))
        svt_mlp = evaluate_cropped_words(svt_sub, seg_cnn_fn, lambda X: m_mlp.predict_proba(extract_hog_batch(X)))

        ablation_rows.append({
            "regime": reg_key,
            "label": reg_label,
            "hog_mlp_unseen_glyph": round(acc_mlp_synth, 4),
            "cnn_unseen_glyph": round(acc_cnn_synth, 4),
            "hog_mlp_svt_lex": round(svt_mlp["prob_lex_acc"], 4),
            "cnn_svt_raw": round(svt_cnn["raw_word_acc"], 4),
            "cnn_svt_lex": round(svt_cnn["prob_lex_acc"], 4),
        })
        print(f"  {reg_label:48s} | CNN Glyph={acc_cnn_synth:.3f} SVT-MAP={svt_cnn['prob_lex_acc']:.3f} | "
              f"HOG+MLP Glyph={acc_mlp_synth:.3f} SVT-MAP={svt_mlp['prob_lex_acc']:.3f}")

    metrics["distortion_ablation"] = ablation_rows
    print(f"Module A done in {t0() - t_a:.1f}s")

    # -----------------------------------------------------------------------
    # MODULE B: Bias-Variance & 10x Data-Scaling Learning Curves (Slide 24)
    # -----------------------------------------------------------------------
    print("\n--- Module B: Bias-Variance & Synthetic Data-Scaling Learning Curves ---")
    t_b = t0()
    # Generate max pool: 1,000 per class = 36,000 glyphs (33x over m=1,080!)
    X_pool, y_pool = generate_glyph_dataset(1000, train_fonts, bg_train, regime="full", seed=707)
    F_pool = extract_hog_batch(X_pool)
    sizes = [1080, 2700, 5400, 10800, 21600, 36000]
    lc_rows = []
    svt_lc_sub = svt_test[:100]

    for m in sizes:
        Xm, ym = X_pool[:m], y_pool[:m]
        Fm = F_pool[:m]

        # 1. High-bias: Raw Pixels + L2 LogReg
        m_raw = train_raw_logreg(Xm, ym, C=0.25)
        raw_tr = float((m_raw.predict(Xm.reshape(m, -1)) == ym).mean())
        raw_va = float((m_raw.predict(X_glyph_test.reshape(len(X_glyph_test), -1)) == y_glyph_test).mean())

        # 2. Medium-high capacity: HOG + MLP
        m_mlp = train_hog_mlp(Fm, ym, hidden=(224,), alpha=8e-4, max_iter=65)
        mlp_tr = float((m_mlp.predict(Fm) == ym).mean())
        mlp_va = float((m_mlp.predict(F_glyph_test) == y_glyph_test).mean())

        # 3. Low-bias high capacity: Lightweight CNN
        ep_m = 16 if m >= 10800 else 22
        m_cnn, _ = train_cnn(Xm, ym, num_classes=NUM_CLASSES, epochs=ep_m, batch_size=128, lr=1.5e-3, seed=707)
        cnn_tr = float((predict_cnn_proba(m_cnn, Xm[:3600]).argmax(axis=1) == ym[:3600]).mean())
        cnn_va = float((predict_cnn_proba(m_cnn, X_glyph_test).argmax(axis=1) == y_glyph_test).mean())
        cnn_svt = evaluate_cropped_words(svt_lc_sub, seg_cnn_fn, lambda X: predict_cnn_proba(m_cnn, X))

        lc_rows.append({
            "m": m,
            "per_class": m // NUM_CLASSES,
            "raw_lr_train": round(raw_tr, 4),
            "raw_lr_val": round(raw_va, 4),
            "hog_mlp_train": round(mlp_tr, 4),
            "hog_mlp_val": round(mlp_va, 4),
            "cnn_train": round(cnn_tr, 4),
            "cnn_val": round(cnn_va, 4),
            "cnn_svt_lex": round(cnn_svt["prob_lex_acc"], 4),
        })
        print(f"  m={m:5d} | RawLR val={raw_va:.3f} (tr={raw_tr:.3f}) | "
              f"HOG+MLP val={mlp_va:.3f} (tr={mlp_tr:.3f}) | "
              f"CNN val={cnn_va:.3f} (tr={cnn_tr:.3f}) SVT-MAP={cnn_svt['prob_lex_acc']:.3f}")

    metrics["learning_curves"] = lc_rows
    print(f"Module B done in {t0() - t_b:.1f}s")

    # -----------------------------------------------------------------------
    # MODULE E: Stage 1 — 2D Sliding-Window Text Detection + Hard-Negative Mining
    # -----------------------------------------------------------------------
    print("\n--- Module E: Stage 1 (2D Sliding-Window Text Detection + Expansion + HNM) ---")
    t_e = t0()
    X_det_tr, y_det_tr = generate_text_detection_patches(9000, 9000, train_fonts, bg_train, seed=202)
    X_det_va, y_det_va = generate_text_detection_patches(1500, 1500, test_fonts, bg_test, seed=203)
    F_det_tr = extract_hog_batch(X_det_tr)
    F_det_va = extract_hog_batch(X_det_va)

    det_lr = train_hog_logreg(F_det_tr, y_det_tr, C=1.0)
    det_svm = train_hog_svm(F_det_tr, y_det_tr, C=0.4)
    det_mlp = train_hog_mlp(F_det_tr, y_det_tr, hidden=(160,), alpha=1e-3, max_iter=60)
    det_cnn_r1, _ = train_cnn(X_det_tr, y_det_tr, num_classes=2, X_val=X_det_va, y_val=y_det_va, epochs=12, batch_size=128, seed=202)

    # Round-2 Hard-Negative Mining on svt_train (zero leakage from svt_test!)
    hard_negs = mine_hard_negatives(
        svt_train,
        lambda P: predict_cnn_proba(det_cnn_r1, P)[:, 1],
        max_per_image=40,
        max_total=3200,
        max_images=90,
        prob_thresh=0.55,
    )
    print(f"Mined {len(hard_negs)} hard-negative facade/window/foliage patches from svt_train")

    # Also harvest positive real text patches from svt_train word boxes for optional domain-adapted detector
    X_det_r2 = np.concatenate([X_det_tr, hard_negs], axis=0)
    y_det_r2 = np.concatenate([y_det_tr, np.zeros(len(hard_negs), dtype=np.int64)], axis=0)
    perm_r2 = np.random.default_rng(204).permutation(len(y_det_r2))
    det_cnn_r2, _ = train_cnn(
        X_det_r2[perm_r2], y_det_r2[perm_r2], num_classes=2,
        X_val=X_det_va, y_val=y_det_va, epochs=12, batch_size=128, seed=204,
    )

    det_patch_rows = []
    for name, probs_v in [
        ("HOG + L2 LogReg", det_lr.predict_proba(F_det_va)[:, 1]),
        ("HOG + Linear SVM", det_svm.predict_proba(F_det_va)[:, 1]),
        ("HOG + MLP", det_mlp.predict_proba(F_det_va)[:, 1]),
        ("CNN (Round 1 — Random Negs)", predict_cnn_proba(det_cnn_r1, X_det_va)[:, 1]),
        ("CNN (Round 2 — + Hard-Neg Mining)", predict_cnn_proba(det_cnn_r2, X_det_va)[:, 1]),
    ]:
        auc = float(roc_auc_score(y_det_va, probs_v))
        ap = float(average_precision_score(y_det_va, probs_v))
        acc = float(((probs_v >= 0.5) == y_det_va).mean())
        det_patch_rows.append({"model": name, "roc_auc": round(auc, 4), "pr_auc": round(ap, 4), "acc": round(acc, 4)})
        print(f"  Patch Detector {name:34s} | ROC-AUC={auc:.4f} PR-AUC={ap:.4f} Acc={acc:.4f}")

    # Threshold & expansion sensitivity sweep on synthetic scenes (for OJS explorer & diagnostics)
    det_kwargs_synth = dict(scales=(1.15, 0.88, 0.68), stride=6, prob_thresh=0.76, expand_rx=2, expand_ry=0, min_aspect=1.10, max_width_px=480)
    det_kwargs_svt = dict(scales=(1.05, 0.78, 0.56, 0.40), stride=6, prob_thresh=0.80, expand_rx=2, expand_ry=0, min_aspect=1.15, max_width_px=640)

    thresh_sweep = []
    for tau in [0.55, 0.65, 0.72, 0.76, 0.82, 0.88]:
        kw = dict(det_kwargs_synth, prob_thresh=tau)
        n_gt = n_pr = n_tp = 0
        for rec in synth_scenes[:25]:
            gray = load_scene_gray(rec)
            pbs, _ = detect_text_regions(gray, lambda P: predict_cnn_proba(det_cnn_r2, P)[:, 1], **kw)
            n_pr += len(pbs)
            n_gt += len(rec.words)
            used = set()
            for wb in rec.words:
                gt_b = (wb.x, wb.y, wb.w, wb.h)
                best_j, best_v = None, 0.0
                for j, pb in enumerate(pbs):
                    if j not in used:
                        v = box_iou(gt_b, pb[:4])
                        if v > best_v:
                            best_v, best_j = v, j
                if best_j is not None and best_v >= 0.40:
                    n_tp += 1
                    used.add(best_j)
        p_t = n_tp / max(n_pr, 1)
        r_t = n_tp / max(n_gt, 1)
        f1_t = 2 * p_t * r_t / max(p_t + r_t, 1e-9)
        thresh_sweep.append({"tau": tau, "precision": round(p_t, 4), "recall": round(r_t, 4), "f1": round(f1_t, 4)})

    metrics["stage1_detection"] = {
        "patch_models": det_patch_rows,
        "hard_negatives_mined": int(len(hard_negs)),
        "threshold_sweep": thresh_sweep,
    }
    print(f"Stage 1 patch training & HNM done in {t0() - t_e:.1f}s")

    # -----------------------------------------------------------------------
    # MODULE F: End-to-End Evaluation & Quantitative Oracle Ceiling Analysis
    # -----------------------------------------------------------------------
    print("\n--- Module F: End-to-End Evaluation & Oracle Ceiling Analysis (Slides 26-29) ---")
    t_f = t0()

    # Use our best pure-synthetic zero-shot models AND classical HOG+MLP baseline!
    det_hog_fn = lambda P: det_mlp.predict_proba(extract_hog_batch(P))[:, 1]
    det_r1_fn = lambda P: predict_cnn_proba(det_cnn_r1, P)[:, 1]
    det_r2_fn = lambda P: predict_cnn_proba(det_cnn_r2, P)[:, 1]

    rec_hog_fn = lambda X: hog_mlp.predict_proba(extract_hog_batch(X))
    rec_cnn_fn = lambda X: predict_cnn_proba(glyph_cnn, X)
    rec_mix_fn = lambda X: predict_cnn_proba(glyph_cnn_mix, X)

    # 1. SYNTHETIC STREET SCENES (50 scenes, exact GT at ALL 3 stages!)
    # Classical Baseline (HOG+MLP across all 3 stages)
    syn_hog_e2e = evaluate_end_to_end_scenes(
        synth_scenes, det_hog_fn, seg_mlp_fn, rec_hog_fn,
        det_kwargs=dict(det_kwargs_synth, stride=8, prob_thresh=0.72), iou_match=0.40,
    )
    syn_hog_oracle_det = evaluate_cropped_words(synth_scenes, seg_mlp_fn, rec_hog_fn, use_oracle_splits=False)
    syn_hog_oracle_seg = evaluate_cropped_words(synth_scenes, seg_mlp_fn, rec_hog_fn, use_oracle_splits=True)

    # CNN Round 1 (before HNM)
    syn_r1_e2e = evaluate_end_to_end_scenes(
        synth_scenes, det_r1_fn, seg_cnn_fn, rec_cnn_fn, det_kwargs=det_kwargs_synth, iou_match=0.40,
    )
    # CNN Round 2 (+ Hard-Negative Mining)
    syn_r2_e2e = evaluate_end_to_end_scenes(
        synth_scenes, det_r2_fn, seg_cnn_fn, rec_cnn_fn, det_kwargs=det_kwargs_synth, iou_match=0.40,
    )
    syn_cnn_oracle_det = evaluate_cropped_words(synth_scenes, seg_cnn_fn, rec_cnn_fn, use_oracle_splits=False)
    syn_cnn_oracle_seg = evaluate_cropped_words(synth_scenes, seg_cnn_fn, rec_cnn_fn, use_oracle_splits=True)

    print("\n  [Synthetic Street Scenes — 50 scenes, 10 unseen test fonts]")
    print(f"    Classical HOG+MLP E2E: Det F1={syn_hog_e2e['det_f1']:.3f} (P={syn_hog_e2e['det_precision']:.3f}, R={syn_hog_e2e['det_recall']:.3f}) "
          f"| Raw={syn_hog_e2e['e2e_raw_acc']:.3f} -> +OracleDet={syn_hog_oracle_det['raw_word_acc']:.3f} "
          f"-> +OracleSeg={syn_hog_oracle_seg['raw_word_acc']:.3f} -> 1.000")
    print(f"    Classical HOG+MLP MAP: E2E={syn_hog_e2e['e2e_prob_acc']:.3f} -> +OracleDet={syn_hog_oracle_det['prob_lex_acc']:.3f} "
          f"-> +OracleSeg={syn_hog_oracle_seg['prob_lex_acc']:.3f} -> 1.000")
    print(f"    CNN R1 (Random Negs) : Det F1={syn_r1_e2e['det_f1']:.3f} (P={syn_r1_e2e['det_precision']:.3f}, R={syn_r1_e2e['det_recall']:.3f}) "
          f"| Raw={syn_r1_e2e['e2e_raw_acc']:.3f} | MAP={syn_r1_e2e['e2e_prob_acc']:.3f}")
    print(f"    CNN R2 (+ HNM)   Raw : Det F1={syn_r2_e2e['det_f1']:.3f} (P={syn_r2_e2e['det_precision']:.3f}, R={syn_r2_e2e['det_recall']:.3f}) "
          f"| Raw={syn_r2_e2e['e2e_raw_acc']:.3f} -> +OracleDet={syn_cnn_oracle_det['raw_word_acc']:.3f} "
          f"-> +OracleSeg={syn_cnn_oracle_seg['raw_word_acc']:.3f} -> 1.000")
    print(f"    CNN R2 (+ HNM)   MAP : E2E={syn_r2_e2e['e2e_prob_acc']:.3f} -> +OracleDet={syn_cnn_oracle_det['prob_lex_acc']:.3f} "
          f"-> +OracleSeg={syn_cnn_oracle_seg['prob_lex_acc']:.3f} -> 1.000")

    # 2. REAL STREET VIEW TEXT (SVT-test — 80 full scenes for end-to-end detection + all 249 for cropped oracle-det!)
    svt_e2e_subset = svt_test[:80]
    svt_hog_e2e = evaluate_end_to_end_scenes(
        svt_e2e_subset, det_hog_fn, seg_mlp_fn, rec_hog_fn,
        det_kwargs=dict(det_kwargs_svt, stride=8, prob_thresh=0.74), iou_match=0.40,
    )
    svt_r1_e2e = evaluate_end_to_end_scenes(
        svt_e2e_subset, det_r1_fn, seg_cnn_fn, rec_cnn_fn, det_kwargs=det_kwargs_svt, iou_match=0.40,
    )
    svt_r2_e2e = evaluate_end_to_end_scenes(
        svt_e2e_subset, det_r2_fn, seg_cnn_fn, rec_cnn_fn, det_kwargs=det_kwargs_svt, iou_match=0.40,
    )
    svt_r2_mix_e2e = evaluate_end_to_end_scenes(
        svt_e2e_subset, det_r2_fn, seg_cnn_fn, rec_mix_fn, det_kwargs=det_kwargs_svt, iou_match=0.40,
    )
    svt_hog_oracle_det = evaluate_cropped_words(svt_e2e_subset, seg_mlp_fn, rec_hog_fn, use_oracle_splits=False)
    svt_cnn_oracle_det = evaluate_cropped_words(svt_e2e_subset, seg_cnn_fn, rec_cnn_fn, use_oracle_splits=False)
    svt_mix_oracle_det = evaluate_cropped_words(svt_e2e_subset, seg_cnn_fn, rec_mix_fn, use_oracle_splits=False)

    print(f"\n  [Real Street View Text — SVT-test ({len(svt_e2e_subset)} scenes, {svt_r2_e2e['n_gt_words']} words)]")
    print(f"    Classical HOG+MLP E2E : Det F1={svt_hog_e2e['det_f1']:.3f} (P={svt_hog_e2e['det_precision']:.3f}, R={svt_hog_e2e['det_recall']:.3f}) "
          f"| E2E-MAP={svt_hog_e2e['e2e_prob_acc']:.3f} -> +OracleDet={svt_hog_oracle_det['prob_lex_acc']:.3f}")
    print(f"    CNN R1 (Random Negs)  : Det F1={svt_r1_e2e['det_f1']:.3f} (P={svt_r1_e2e['det_precision']:.3f}, R={svt_r1_e2e['det_recall']:.3f}) "
          f"| E2E-MAP={svt_r1_e2e['e2e_prob_acc']:.3f}")
    print(f"    CNN R2 (Synth Only)   : Det F1={svt_r2_e2e['det_f1']:.3f} (P={svt_r2_e2e['det_precision']:.3f}, R={svt_r2_e2e['det_recall']:.3f}) "
          f"| E2E-MAP={svt_r2_e2e['e2e_prob_acc']:.3f} -> +OracleDet={svt_cnn_oracle_det['prob_lex_acc']:.3f}")
    print(f"    CNN R2 (Synth+SVT-tr) : Det F1={svt_r2_mix_e2e['det_f1']:.3f} | E2E-MAP={svt_r2_mix_e2e['e2e_prob_acc']:.3f} "
          f"-> +OracleDet={svt_mix_oracle_det['prob_lex_acc']:.3f}")

    def build_ceiling_table(e2e_val, od_val, os_val=None):
        rows = [{"stage": "Overall System (End-to-End)", "accuracy": round(e2e_val, 4), "marginal_gain": None}]
        rows.append({"stage": "+ Oracle Text Detection", "accuracy": round(od_val, 4), "marginal_gain": round(od_val - e2e_val, 4)})
        if os_val is not None:
            rows.append({"stage": "+ Oracle Character Segmentation", "accuracy": round(os_val, 4), "marginal_gain": round(os_val - od_val, 4)})
            rows.append({"stage": "+ Oracle Character Recognition", "accuracy": 1.0, "marginal_gain": round(1.0 - os_val, 4)})
        else:
            rows.append({"stage": "+ Oracle Seg. & Recognition", "accuracy": 1.0, "marginal_gain": round(1.0 - od_val, 4)})
        return rows

    metrics["ceiling_analysis"] = {
        "synthetic_classical_raw": build_ceiling_table(
            syn_hog_e2e["e2e_raw_acc"], syn_hog_oracle_det["raw_word_acc"], syn_hog_oracle_seg["raw_word_acc"]
        ),
        "synthetic_classical_lex": build_ceiling_table(
            syn_hog_e2e["e2e_prob_acc"], syn_hog_oracle_det["prob_lex_acc"], syn_hog_oracle_seg["prob_lex_acc"]
        ),
        "synthetic_cnn_raw": build_ceiling_table(
            syn_r2_e2e["e2e_raw_acc"], syn_cnn_oracle_det["raw_word_acc"], syn_cnn_oracle_seg["raw_word_acc"]
        ),
        "synthetic_cnn_lex": build_ceiling_table(
            syn_r2_e2e["e2e_prob_acc"], syn_cnn_oracle_det["prob_lex_acc"], syn_cnn_oracle_seg["prob_lex_acc"]
        ),
        "svt_classical_lex": build_ceiling_table(
            svt_hog_e2e["e2e_prob_acc"], svt_hog_oracle_det["prob_lex_acc"], None
        ),
        "svt_cnn_synth_lex": build_ceiling_table(
            svt_r2_e2e["e2e_prob_acc"], svt_cnn_oracle_det["prob_lex_acc"], None
        ),
        "svt_cnn_mix_lex": build_ceiling_table(
            svt_r2_mix_e2e["e2e_prob_acc"], svt_mix_oracle_det["prob_lex_acc"], None
        ),
        "detection_comparison": {
            "synthetic_hog_mlp": syn_hog_e2e,
            "synthetic_cnn_r1": syn_r1_e2e,
            "synthetic_cnn_r2": syn_r2_e2e,
            "svt_hog_mlp": svt_hog_e2e,
            "svt_cnn_r1": svt_r1_e2e,
            "svt_cnn_r2": svt_r2_e2e,
            "svt_cnn_r2_mix": svt_r2_mix_e2e,
        },
        "svt_full_249_cropped": {
            "hog_mlp": evaluate_cropped_words(svt_test, seg_mlp_fn, rec_hog_fn)["prob_lex_acc"],
            "cnn_synth_only": evaluate_cropped_words(svt_test, seg_cnn_fn, rec_cnn_fn)["prob_lex_acc"],
            "cnn_synth_plus_svt_train": evaluate_cropped_words(svt_test, seg_cnn_fn, rec_mix_fn)["prob_lex_acc"],
        },
    }
    print(f"Module F done in {t0() - t_f:.1f}s")

    # -----------------------------------------------------------------------
    # Generate Showcase Visual Figures & Compact OJS Explorer Data
    # -----------------------------------------------------------------------
    print("\n--- Generating Showcase Figures & OJS Explorer Data ---")
    make_synthesis_showcase(train_fonts, bg_train, svt_test, seg_cnn_fn)
    lula_meta = make_lula_pipeline_figure(lula_rec, det_r2_fn, seg_cnn_fn, rec_mix_fn, det_kwargs_svt)
    make_svt_and_synth_galleries(svt_test, synth_scenes, det_r2_fn, seg_cnn_fn, rec_mix_fn, det_kwargs_svt, det_kwargs_synth)
    metrics["lula_trace"] = lula_meta

    # Save exact JSON metrics
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Build compact OJS explorer payload (embedded directly in index.qmd for zero-latency browser interactivity)
    ojs_payload = {
        "ceiling": {
            "synthetic_classical_raw": metrics["ceiling_analysis"]["synthetic_classical_raw"],
            "synthetic_classical_lex": metrics["ceiling_analysis"]["synthetic_classical_lex"],
            "synthetic_cnn_raw": metrics["ceiling_analysis"]["synthetic_cnn_raw"],
            "synthetic_cnn_lex": metrics["ceiling_analysis"]["synthetic_cnn_lex"],
            "svt_classical_lex": metrics["ceiling_analysis"]["svt_classical_lex"],
            "svt_cnn_synth_lex": metrics["ceiling_analysis"]["svt_cnn_synth_lex"],
            "svt_cnn_mix_lex": metrics["ceiling_analysis"]["svt_cnn_mix_lex"],
        },
        "threshold_sweep": metrics["stage1_detection"]["threshold_sweep"],
        "lula_curve": lula_meta["lula_antique_curve"],
        "lula_splits": lula_meta["lula_antique_splits"],
        "ablation": metrics["distortion_ablation"],
        "learning_curves": metrics["learning_curves"],
    }
    (RESULTS_DIR / "ojs_demo_data.json").write_text(json.dumps(ojs_payload, indent=2))

    print(f"\n=== ALL EXPERIMENTS COMPLETE in {t0() - start_all:.1f}s ===")
    print(f"Metrics saved to: {RESULTS_DIR / 'metrics.json'}")
    print(f"Figures saved to: {ASSETS_DIR}")


if __name__ == "__main__":
    main()
