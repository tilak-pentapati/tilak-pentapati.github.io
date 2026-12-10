"""
Photo OCR Pipeline Models & Inference Algorithms.

Covers all 3 pipeline stages + classical vs. lightweight CNN comparisons:
  - Feature extraction: Dalal & Triggs (2005) HOG descriptors via scikit-image.
  - Classical ML: L2 Logistic Regression, Calibrated Linear SVM, MLP (scikit-learn),
    plus Raw-Pixel Logistic Regression (high-bias baseline for learning curves).
  - Lightweight CNNs (PyTorch, Apple Silicon MPS / CPU):
      * PatchDetectorCNN  (Stage 1: 32x32 text vs non-text)
      * SegSplitCNN       (Stage 2: 32x16 1D inter-character split detector)
      * GlyphCNN          (Stage 3: 32x32 36-class character classifier)
  - Stage 1 inference: Multi-scale 2D sliding window -> per-scale probability map
    -> anisotropic morphological expansion (Serra 1982; Coates et al. 2011)
    -> connected components -> aspect-ratio filter -> cross-scale NMS.
  - Stage 2 inference: 1D sliding window -> smoothed split probability curve
    -> 1D NMS peak picking (plus Vertical Gradient-Projection heuristic baseline).
  - Stage 3 decoding: Unconstrained argmax, Unweighted Levenshtein lexicon decoding,
    and Probabilistic Log-Posterior Dynamic-Programming (MAP) lexicon decoding.
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter1d, label as cc_label
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from synth_engine import ALPHABET, CHAR_TO_IDX, IDX_TO_CHAR, NUM_CLASSES, box_iou


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Vectorized Feature Extraction (HOG - Dalal & Triggs, 2005)
# ---------------------------------------------------------------------------

def extract_hog_batch(
    X: np.ndarray,
    orientations: int = 8,
    pixels_per_cell: Tuple[int, int] = (8, 8),
    cells_per_block: Tuple[int, int] = (2, 2),
) -> np.ndarray:
    """
    Fully vectorized Dalal & Triggs (2005) HOG descriptor with L2-Hys block
    normalization for a batch of [N, H, W] grayscale images.
    """
    X = np.asarray(X, dtype=np.float32)
    N, H, W = X.shape
    cy, cx = pixels_per_cell
    by, bx = cells_per_block
    ny, nx = H // cy, W // cx

    # Central finite-difference spatial gradients [-1, 0, 1]
    gx = np.zeros_like(X)
    gy = np.zeros_like(X)
    gx[:, :, 1:-1] = X[:, :, 2:] - X[:, :, :-2]
    gy[:, 1:-1, :] = X[:, 2:, :] - X[:, :-2, :]
    gx[:, :, 0] = X[:, :, 1] - X[:, :, 0]
    gx[:, :, -1] = X[:, :, -1] - X[:, :, -2]
    gy[:, 0, :] = X[:, 1, :] - X[:, 0, :]
    gy[:, -1, :] = X[:, -1, :] - X[:, -2, :]

    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)  # unsigned [0, pi)
    bin_f = ang * (orientations / np.pi)
    b0 = np.floor(bin_f).astype(np.int32) % orientations
    b1 = (b0 + 1) % orientations
    w1 = bin_f - np.floor(bin_f)
    w0 = 1.0 - w1

    # Reshape into [N, ny, cy, nx, cx] -> [N, ny, nx, cy*cx]
    mag_c = mag[:, : ny * cy, : nx * cx].reshape(N, ny, cy, nx, cx).transpose(0, 1, 3, 2, 4).reshape(N, ny, nx, cy * cx)
    b0_c = b0[:, : ny * cy, : nx * cx].reshape(N, ny, cy, nx, cx).transpose(0, 1, 3, 2, 4).reshape(N, ny, nx, cy * cx)
    b1_c = b1[:, : ny * cy, : nx * cx].reshape(N, ny, cy, nx, cx).transpose(0, 1, 3, 2, 4).reshape(N, ny, nx, cy * cx)
    w0_c = w0[:, : ny * cy, : nx * cx].reshape(N, ny, cy, nx, cx).transpose(0, 1, 3, 2, 4).reshape(N, ny, nx, cy * cx)
    w1_c = w1[:, : ny * cy, : nx * cx].reshape(N, ny, cy, nx, cx).transpose(0, 1, 3, 2, 4).reshape(N, ny, nx, cy * cx)

    hist = np.zeros((N, ny, nx, orientations), dtype=np.float32)
    for k in range(orientations):
        hist[:, :, :, k] = ((b0_c == k) * (mag_c * w0_c) + (b1_c == k) * (mag_c * w1_c)).sum(axis=-1)

    # L2-Hys block normalization over overlapping (by x bx) cell blocks
    blocks = []
    eps = 1e-5
    for r in range(ny - by + 1):
        for c in range(nx - bx + 1):
            blk = hist[:, r : r + by, c : c + bx, :].reshape(N, -1)
            norm1 = np.sqrt(np.sum(blk * blk, axis=1, keepdims=True) + eps)
            blk = np.minimum(blk / norm1, 0.2)
            norm2 = np.sqrt(np.sum(blk * blk, axis=1, keepdims=True) + eps)
            blocks.append(blk / norm2)
    return np.concatenate(blocks, axis=1).astype(np.float32)


def extract_hog_seg_batch(X: np.ndarray) -> np.ndarray:
    """HOG descriptors tailored to 32x16 vertical character-segmentation strips."""
    return extract_hog_batch(X, orientations=8, pixels_per_cell=(8, 4), cells_per_block=(2, 2))


# ---------------------------------------------------------------------------
# Classical ML Models (scikit-learn)
# ---------------------------------------------------------------------------

def train_raw_logreg(X_train: np.ndarray, y_train: np.ndarray, C: float = 0.5) -> Pipeline:
    """High-bias baseline: L2 Logistic Regression directly on flattened raw pixels."""
    N = X_train.shape[0]
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=C, max_iter=300, solver="lbfgs")),
    ])
    clf.fit(X_train.reshape(N, -1), y_train)
    return clf


def train_hog_logreg(F_train: np.ndarray, y_train: np.ndarray, C: float = 2.0) -> Pipeline:
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=C, max_iter=400, solver="lbfgs")),
    ])
    clf.fit(F_train, y_train)
    return clf


def train_hog_svm(F_train: np.ndarray, y_train: np.ndarray, C: float = 0.5) -> Pipeline:
    """Linear SVM with Platt sigmoid probability calibration."""
    base = LinearSVC(C=C, max_iter=3000, dual="auto", random_state=42)
    cal = CalibratedClassifierCV(base, cv=3, method="sigmoid")
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", cal),
    ])
    clf.fit(F_train, y_train)
    return clf


def train_hog_mlp(
    F_train: np.ndarray,
    y_train: np.ndarray,
    hidden: Tuple[int, ...] = (192,),
    alpha: float = 1e-3,
    max_iter: int = 80,
) -> Pipeline:
    clf = Pipeline([
        ("scaler", StandardScaler()),
        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=hidden,
                activation="relu",
                alpha=alpha,
                batch_size=128,
                learning_rate_init=1e-3,
                max_iter=max_iter,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=8,
                random_state=42,
            ),
        ),
    ])
    clf.fit(F_train, y_train)
    return clf


# ---------------------------------------------------------------------------
# Lightweight CNNs (PyTorch, echoing Wang, Wu, Coates & Ng, ICPR 2012)
# ---------------------------------------------------------------------------

class CompactOCRCNN(nn.Module):
    """
    Lightweight 3-block CNN for 32x32 or 32x16 grayscale OCR tasks.
    ~95k parameters; trains cleanly in seconds on Apple Silicon MPS.
    """

    def __init__(self, num_classes: int, in_channels: int = 1, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16 or 16x8

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8 or 8x4

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def normalize_patches(X: np.ndarray) -> np.ndarray:
    """Per-patch local zero-mean unit-variance contrast normalization (Coates et al. 2011)."""
    mean = X.mean(axis=(1, 2), keepdims=True)
    std = X.std(axis=(1, 2), keepdims=True) + 0.08
    return ((X - mean) / std).astype(np.float32)


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    epochs: int = 14,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Tuple[CompactOCRCNN, List[Dict[str, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()

    Xn = normalize_patches(X_train)[:, None, :, :]
    ds = TensorDataset(torch.from_numpy(Xn), torch.from_numpy(y_train.astype(np.int64)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = CompactOCRCNN(num_classes=num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.03 if num_classes > 2 else 0.0)

    history = []
    best_val = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, tot_ok, tot_n = 0.0, 0, 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            logits = model(bx)
            loss = crit(logits, by)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(by)
            tot_ok += int((logits.argmax(dim=1) == by).sum().item())
            tot_n += len(by)
        sched.step()

        rec = {"epoch": ep, "train_loss": tot_loss / max(tot_n, 1), "train_acc": tot_ok / max(tot_n, 1)}
        if X_val is not None and y_val is not None:
            probs = predict_cnn_proba(model, X_val)
            val_acc = float((probs.argmax(axis=1) == y_val).mean())
            rec["val_acc"] = val_acc
            if val_acc > best_val:
                best_val = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(rec)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict_cnn_proba(model: CompactOCRCNN, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    if len(X) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    device = next(model.parameters()).device
    model.eval()
    Xn = normalize_patches(X)[:, None, :, :]
    outs = []
    for i in range(0, len(Xn), batch_size):
        bt = torch.from_numpy(Xn[i : i + batch_size]).to(device)
        probs = F.softmax(model(bt), dim=1).cpu().numpy()
        outs.append(probs)
    return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Stage 1: Multi-Scale 2D Sliding-Window Detection + Morphological Expansion
# ---------------------------------------------------------------------------

def nms_boxes(
    boxes: List[Tuple[int, int, int, int, float]],
    iou_thresh: float = 0.30,
) -> List[Tuple[int, int, int, int, float]]:
    """Standard greedy Non-Maximum Suppression on (x, y, w, h, score)."""
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: b[4], reverse=True)
    kept: List[Tuple[int, int, int, int, float]] = []
    for cand in ordered:
        cbox = cand[:4]
        suppress = False
        for kb in kept:
            if box_iou(cbox, kb[:4]) > iou_thresh:
                suppress = True
                break
            # Also suppress strongly contained sub-boxes
            ax1, ay1, aw, ah = cbox
            bx1, by1, bw, bh = kb[:4]
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / max(min(aw * ah, bw * bh), 1) > 0.72:
                suppress = True
                break
        if not suppress:
            kept.append(cand)
    return kept


def detect_text_regions(
    img_gray: np.ndarray,
    scorer_fn,
    scales: Sequence[float] = (1.15, 0.85, 0.62, 0.45),
    stride: int = 6,
    prob_thresh: float = 0.72,
    expand_rx: int = 2,
    expand_ry: int = 0,
    min_aspect: float = 1.05,
    max_width_px: int = 640,
    return_maps: bool = False,
) -> Tuple[List[Tuple[int, int, int, int, float]], Optional[Dict[str, np.ndarray]]]:
    """
    Multi-scale 2D sliding-window text detection with morphological expansion
    (Lecture 18, slides 12-14; Coates et al., ICDAR 2011).

    img_gray: float32 [H, W] in [0, 1]
    scorer_fn: callable(patches [N, 32, 32]) -> prob_text [N]
    """
    orig_H, orig_W = img_gray.shape
    base_scale = min(1.0, max_width_px / max(orig_W, 1))
    if base_scale < 1.0:
        work_W = int(round(orig_W * base_scale))
        work_H = int(round(orig_H * base_scale))
        work_img = (
            np.asarray(
                Image.fromarray((img_gray * 255).astype(np.uint8)).resize((work_W, work_H), Image.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
    else:
        work_img = img_gray
        work_H, work_W = orig_H, orig_W

    cand_boxes: List[Tuple[int, int, int, int, float]] = []
    combined_heatmap = np.zeros((work_H, work_W), dtype=np.float32) if return_maps else None
    combined_expanded = np.zeros((work_H, work_W), dtype=np.float32) if return_maps else None

    for sc in scales:
        sW = int(round(work_W * sc))
        sH = int(round(work_H * sc))
        if sW < 34 or sH < 34:
            continue
        scaled_im = (
            np.asarray(
                Image.fromarray((work_img * 255).astype(np.uint8)).resize((sW, sH), Image.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        ys = list(range(0, sH - 32 + 1, stride))
        xs = list(range(0, sW - 32 + 1, stride))
        if not ys or not xs:
            continue

        # Vectorized sliding-window extraction via numpy stride tricks / list
        patches = np.empty((len(ys) * len(xs), 32, 32), dtype=np.float32)
        k = 0
        for y in ys:
            for x in xs:
                patches[k] = scaled_im[y : y + 32, x : x + 32]
                k += 1

        probs = scorer_fn(patches).reshape(len(ys), len(xs))
        binary = probs >= prob_thresh

        # Anisotropic horizontal morphological expansion (Serra 1982; Lecture 18 slide 14)
        struct = np.ones((2 * expand_ry + 1, 2 * expand_rx + 1), dtype=bool)
        expanded = binary_dilation(binary, structure=struct)

        if return_maps:
            hm_im = Image.fromarray((np.clip(probs, 0, 1) * 255).astype(np.uint8)).resize(
                (work_W, work_H), Image.BILINEAR
            )
            combined_heatmap = np.maximum(combined_heatmap, np.asarray(hm_im, dtype=np.float32) / 255.0)
            ex_im = Image.fromarray((expanded.astype(np.uint8) * 255)).resize((work_W, work_H), Image.NEAREST)
            combined_expanded = np.maximum(combined_expanded, np.asarray(ex_im, dtype=np.float32) / 255.0)

        labeled, n_comp = cc_label(expanded)
        total_scale = base_scale * sc
        for cid in range(1, n_comp + 1):
            mask_c = labeled == cid
            n_pos_cells = int((mask_c & binary).sum())
            if n_pos_cells < 2:
                continue
            r_idx, c_idx = np.where(mask_c)
            y1_s = ys[int(r_idx.min())]
            y2_s = ys[int(r_idx.max())] + 32
            x1_s = xs[int(c_idx.min())]
            x2_s = xs[int(c_idx.max())] + 32

            # Shrink slightly horizontally because dilation adds expand_rx*stride halo
            halo_x = max(0, (expand_rx - 1) * stride)
            x1_s = min(x2_s - 20, x1_s + halo_x // 2)
            x2_s = max(x1_s + 20, x2_s - halo_x // 2)

            bw_s = x2_s - x1_s
            bh_s = y2_s - y1_s
            aspect = bw_s / max(bh_s, 1)
            # Aspect ratio filter (Lecture 18 slide 14: reject tall skinny false positives)
            if aspect < min_aspect or bh_s > 96:
                continue

            # Map back to original image coordinates
            ox1 = max(0, int(round(x1_s / total_scale)))
            oy1 = max(0, int(round(y1_s / total_scale)))
            ox2 = min(orig_W, int(round(x2_s / total_scale)))
            oy2 = min(orig_H, int(round(y2_s / total_scale)))
            score = float(probs[mask_c & binary].mean()) * (1.0 + 0.05 * min(n_pos_cells, 10))
            cand_boxes.append((ox1, oy1, max(1, ox2 - ox1), max(1, oy2 - oy1), score))

    kept = nms_boxes(cand_boxes, iou_thresh=0.30)
    maps = None
    if return_maps:
        maps = {
            "heatmap": combined_heatmap,
            "expanded": combined_expanded,
            "work_img": work_img,
            "base_scale": np.array([base_scale], dtype=np.float32),
        }
    return kept, maps


def mine_hard_negatives(
    records,
    scorer_fn,
    max_per_image: int = 30,
    max_total: int = 2500,
    max_images: int = 50,
    prob_thresh: float = 0.50,
) -> np.ndarray:
    """
    Dalal & Triggs (2005) / Coates et al. (2011) Round-2 Hard-Negative Mining:
    Scan training images outside annotated text boxes and harvest high-scoring
    false-positive patches (window grids, bricks, car edges, branches).
    """
    hard_patches: List[np.ndarray] = []
    for rec in records[:max_images]:
        if len(hard_patches) >= max_total:
            break
        im = Image.open(rec.image_path).convert("L")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        H, W = arr.shape
        sc = min(1.0, 560.0 / max(W, 1))
        sW, sH = int(round(W * sc)), int(round(H * sc))
        work = np.asarray(im.resize((sW, sH), Image.BILINEAR), dtype=np.float32) / 255.0

        gt_scaled = [
            (
                int(round(wb.x * sc)) - 8,
                int(round(wb.y * sc)) - 8,
                int(round(wb.w * sc)) + 16,
                int(round(wb.h * sc)) + 16,
            )
            for wb in rec.words
        ]

        stride = 12
        cands = []
        coords = []
        for y in range(0, sH - 32 + 1, stride):
            for x in range(0, sW - 32 + 1, stride):
                if any(box_iou((x, y, 32, 32), gb) > 0.0 for gb in gt_scaled):
                    continue
                cands.append(work[y : y + 32, x : x + 32])
                coords.append((x, y))
        if not cands:
            continue
        arr_c = np.stack(cands, axis=0)
        probs = scorer_fn(arr_c)
        hi_idx = np.where(probs >= prob_thresh)[0]
        if len(hi_idx) == 0:
            continue
        order = hi_idx[np.argsort(-probs[hi_idx])][:max_per_image]
        for idx in order:
            hard_patches.append(arr_c[idx])
            if len(hard_patches) >= max_total:
                break

    if not hard_patches:
        return np.zeros((0, 32, 32), dtype=np.float32)
    return np.stack(hard_patches, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 2: 1D Sliding-Window Character Segmentation
# ---------------------------------------------------------------------------

def normalize_word_strip(crop_gray: np.ndarray, target_h: int = 32) -> np.ndarray:
    """Resize a cropped word strip to height=32 preserving aspect ratio."""
    h, w = crop_gray.shape
    new_w = max(16, min(320, int(round(w * target_h / max(h, 1)))))
    im = Image.fromarray((np.clip(crop_gray, 0, 1) * 255).astype(np.uint8)).resize(
        (new_w, target_h), Image.BILINEAR
    )
    return np.asarray(im, dtype=np.float32) / 255.0


def segment_vertical_projection(
    strip: np.ndarray,
    min_char_w: int = 8,
) -> Tuple[List[int], np.ndarray]:
    """
    Heuristic baseline: vertical gradient/deviation projection valleys.
    Computes column-wise contrast deviation from strip median; local minima
    indicate candidate gaps between glyphs.
    """
    H, W = strip.shape
    med = float(np.median(strip))
    col_energy = np.abs(strip - med).mean(axis=0)
    # Invert so valleys become peaks in [0, 1]
    e_min, e_max = float(col_energy.min()), float(col_energy.max())
    score = 1.0 - (col_energy - e_min) / max(e_max - e_min, 1e-6)
    score = gaussian_filter1d(score, sigma=1.2)
    splits = pick_1d_peaks(score, thresh=0.58, min_dist=min_char_w, margin=6)
    return splits, score


def segment_1d_sliding_window(
    strip: np.ndarray,
    seg_scorer_fn,
    stride: int = 2,
    prob_thresh: float = 0.48,
    min_char_w: int = 8,
) -> Tuple[List[int], np.ndarray]:
    """
    Lecture 18 Slide 15: 1D sliding-window character segmentation.
    Slides a 32x16 vertical window horizontally across the H=32 text strip,
    producing a split-probability curve p(x), then picks split peaks via 1D NMS.
    """
    H, W = strip.shape
    win_w = 16
    half_w = win_w // 2
    padded = np.pad(strip, ((0, 0), (half_w, half_w)), mode="edge")
    xs = list(range(0, W, stride))
    patches = np.stack([padded[:, x : x + win_w] for x in xs], axis=0).astype(np.float32)
    probs_s = seg_scorer_fn(patches)
    # Interpolate back to every pixel column [0..W-1]
    curve = np.interp(np.arange(W), xs, probs_s).astype(np.float32)
    curve_smooth = gaussian_filter1d(curve, sigma=1.1)
    splits = pick_1d_peaks(curve_smooth, thresh=prob_thresh, min_dist=min_char_w, margin=6)
    return splits, curve_smooth


def pick_1d_peaks(
    curve: np.ndarray,
    thresh: float = 0.48,
    min_dist: int = 8,
    margin: int = 6,
) -> List[int]:
    """1D Non-Maximum Suppression peak picker for inter-character split coordinates."""
    W = len(curve)
    if W <= 2 * margin + 2:
        return []
    candidates = []
    for x in range(margin, W - margin):
        if curve[x] >= thresh and curve[x] >= curve[x - 1] and curve[x] >= curve[x + 1]:
            candidates.append((float(curve[x]), x))
    candidates.sort(reverse=True)
    chosen: List[int] = []
    for val, x in candidates:
        if all(abs(x - cx) >= min_dist for cx in chosen):
            chosen.append(x)
    chosen.sort()
    return chosen


def slice_strip_to_glyphs(
    strip: np.ndarray,
    splits: Sequence[int],
    out_size: int = 32,
) -> List[np.ndarray]:
    """
    Cut a height-normalized [32, W] strip at `splits` into [32, 32] character patches
    with aspect-preserving centering (padded with local border value).
    """
    H, W = strip.shape
    bounds = [0] + [int(s) for s in splits if 2 < s < W - 2] + [W]
    glyphs: List[np.ndarray] = []
    for x1, x2 in zip(bounds[:-1], bounds[1:]):
        if x2 - x1 < 3:
            continue
        sub = strip[:, x1:x2]
        sh, sw = sub.shape
        # Pad horizontally if narrower than out_size so glyph aspect is not badly distorted
        pad_val = float(np.median(np.concatenate([sub[0, :], sub[-1, :]])))
        if sw < out_size:
            canvas = np.full((out_size, out_size), pad_val, dtype=np.float32)
            ox = (out_size - sw) // 2
            canvas[:, ox : ox + sw] = sub
            glyphs.append(canvas)
        else:
            im = Image.fromarray((np.clip(sub, 0, 1) * 255).astype(np.uint8)).resize(
                (out_size, out_size), Image.BILINEAR
            )
            glyphs.append(np.asarray(im, dtype=np.float32) / 255.0)
    return glyphs


# ---------------------------------------------------------------------------
# Stage 3: Character Recognition + Lexicon Post-Processing (Levenshtein & MAP)
# ---------------------------------------------------------------------------

def levenshtein_distance(a: str, b: str) -> int:
    """Exact Levenshtein edit distance (Levenshtein, 1966)."""
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        ca = a[i - 1]
        for j in range(1, lb + 1):
            temp = dp[j]
            cost = 0 if ca == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[lb]


def decode_lexicon_levenshtein(raw_pred: str, lexicon: Sequence[str]) -> str:
    """Unweighted minimum-edit-distance lexicon correction."""
    if not lexicon:
        return raw_pred
    best_w = lexicon[0]
    best_d = 10**9
    for w in lexicon:
        d = levenshtein_distance(raw_pred, w)
        # Tie-break by length closeness
        score = d * 100 + abs(len(raw_pred) - len(w))
        if score < best_d:
            best_d = score
            best_w = w
    return best_w


def decode_lexicon_probabilistic(
    char_probs: np.ndarray,
    lexicon: Sequence[str],
    ins_del_penalty: float = 2.6,
) -> Tuple[str, float]:
    """
    Confusion-Aware Probabilistic Dynamic-Programming Lexicon Decoder.

    Given a sequence of T segmented character probability distributions
    P_t(c) = P(c | x_t) of shape [T, 36], finds the lexicon word w* minimizing
    the length-normalized negative log-posterior alignment cost:
        cost(w) = (1 / max(T, |w|)) * min_alignment sum_k [-log P_{i_k}(w_{j_k})]
                  + ins_del_penalty * (# insertions + # deletions)

    Mathematically handles visually confusable pairs (1/I/L, 0/O, 5/S, 8/B, C/G)
    using the classifier's full softmax uncertainty rather than hard argmax!
    """
    if not lexicon:
        raw = "".join(IDX_TO_CHAR[int(i)] for i in char_probs.argmax(axis=1))
        return raw, 0.0
    T = len(char_probs)
    if T == 0:
        return lexicon[0], 99.0

    neg_log_p = -np.log(np.clip(char_probs, 1e-5, 1.0))  # [T, 36]
    best_word = lexicon[0]
    best_cost = float("inf")

    for w in lexicon:
        L = len(w)
        if L == 0:
            continue
        # DP table [T+1, L+1]
        dp = np.full((T + 1, L + 1), 1e9, dtype=np.float32)
        dp[0, 0] = 0.0
        for i in range(1, T + 1):
            dp[i, 0] = i * ins_del_penalty
        for j in range(1, L + 1):
            dp[0, j] = j * ins_del_penalty

        w_idx = [CHAR_TO_IDX[ch] for ch in w if ch in CHAR_TO_IDX]
        L = len(w_idx)
        for i in range(1, T + 1):
            row_nlp = neg_log_p[i - 1]
            for j in range(1, L + 1):
                sub_cost = dp[i - 1, j - 1] + float(row_nlp[w_idx[j - 1]])
                del_cost = dp[i - 1, j] + ins_del_penalty
                ins_cost = dp[i, j - 1] + ins_del_penalty
                dp[i, j] = min(sub_cost, del_cost, ins_cost)

        norm_cost = float(dp[T, L]) / max(T, L)
        if norm_cost < best_cost:
            best_cost = norm_cost
            best_word = w

    return best_word, best_cost


def evaluate_segmentation_splits(
    pred_splits: Sequence[int],
    gt_splits: Sequence[int],
    tol_px: int = 3,
) -> Tuple[int, int, int]:
    """
    Match predicted 1D split coordinates to GT splits within +/- tol_px.
    Returns (tp, fp, fn).
    """
    used_gt = set()
    tp = 0
    for ps in pred_splits:
        best_j = None
        best_dist = tol_px + 1
        for j, gs in enumerate(gt_splits):
            if j in used_gt:
                continue
            d = abs(ps - gs)
            if d <= tol_px and d < best_dist:
                best_dist = d
                best_j = j
        if best_j is not None:
            tp += 1
            used_gt.add(best_j)
    fp = len(pred_splits) - tp
    fn = len(gt_splits) - tp
    return tp, fp, fn
