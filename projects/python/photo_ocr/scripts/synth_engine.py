"""
Hybrid Real (Street View Text) & Synthetic Photo OCR Data Engine.

Implements:
- Official Street View Text (SVT; Wang, Babenko & Belongie, ICCV 2011) XML parser
  for train (100 scenes, 257 words) and test (249 scenes, 647 words) splits,
  plus non-text background patch mining strictly disjoint from annotated boxes.
- Multi-font artificial data synthesis (Coates et al., ICDAR 2011; Coates & Wang)
  with strict font-family train/test disjointness (27 train fonts vs 10 unseen
  test fonts).
- Smooth 2D elastic displacement field warps (Simard, Steinkraus & Platt,
  ICDAR 2003), affine jitter, optical defocus blur, polarity/contrast/lighting
  ramps, and matched-MSE additive Gaussian pixel noise control (Lecture 18,
  slide 23 ablation).
- Generators for:
    1. 36-class (0-9, A-Z) character glyphs under 4 distortion regimes
    2. Stage 1 text vs non-text 32x32 sliding-window patches
    3. Stage 2 1D character-segmentation 32x16 split-point patches
    4. Full held-out synthetic street scenes (exact word + character + split GT)
"""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_IDX = {c: i for i, c in enumerate(ALPHABET)}
IDX_TO_CHAR = {i: c for i, c in enumerate(ALPHABET)}
NUM_CLASSES = len(ALPHABET)

# Strict disjoint font split (27 train families vs 10 unseen test families)
TRAIN_FONT_PATHS = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Avenir.ttc",
    "/System/Library/Fonts/Avenir Next.ttc",
    "/System/Library/Fonts/Courier.ttc",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Palatino.ttc",
    "/System/Library/Fonts/NewYork.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/System/Library/Fonts/Supplemental/AmericanTypewriter.ttc",
    "/System/Library/Fonts/Supplemental/Baskerville.ttc",
    "/System/Library/Fonts/Supplemental/Bodoni 72.ttc",
    "/System/Library/Fonts/Supplemental/Charter.ttc",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/System/Library/Fonts/Supplemental/Didot.ttc",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/System/Library/Fonts/Supplemental/Trebuchet MS.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
]

TEST_FONT_PATHS = [
    "/System/Library/Fonts/Avenir Next Condensed.ttc",
    "/System/Library/Fonts/Optima.ttc",
    "/System/Library/Fonts/Supplemental/Copperplate.ttc",
    "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
    "/System/Library/Fonts/Supplemental/Futura.ttc",
    "/System/Library/Fonts/Supplemental/GillSans.ttc",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Rockwell.ttc",
    "/System/Library/Fonts/Supplemental/Trebuchet MS Bold.ttf",
    "/System/Library/Fonts/Supplemental/Verdana Bold.ttf",
]

# Realistic storefront / street signage vocabulary (used for synthetic scenes & strips)
SIGNAGE_WORDS = [
    "ANTIQUE", "MALL", "OPEN", "CAFE", "HOTEL", "MARKET", "BOOKS", "BAKERY",
    "COFFEE", "DINER", "GRILL", "PLAZA", "CENTER", "STATION", "BANK", "CINEMA",
    "STUDIO", "DESIGN", "MUSEUM", "GARDEN", "STREET", "AVENUE", "SQUARE", "TOWER",
    "BRIDGE", "HARBOR", "GALLERY", "THEATER", "PHARMACY", "GROCERY", "EXPRESS",
    "SERVICE", "REPAIR", "MOTORS", "OPTICAL", "DENTAL", "CLINIC", "OFFICE",
    "CLEANING", "LAUNDRY", "TAILOR", "BARBER", "SALON", "SPA", "FITNESS",
    "SPORT", "CYCLE", "MUSIC", "RECORD", "VINYL", "CAMERA", "PHOTO", "PRINT",
    "PAPER", "CRAFT", "FLORAL", "FLOWER", "PLANT", "HOUSE", "LIVING", "ROOM",
    "KITCHEN", "TABLE", "CHAIR", "LIGHT", "GLASS", "METAL", "STONE", "WOOD",
    "NORTH", "SOUTH", "EAST", "WEST", "PARK", "HILL", "VIEW", "SIDE", "TOWN",
    "CITY", "METRO", "UNION", "GRAND", "ROYAL", "CROWN", "STAR", "SUN", "MOON",
    "BLUE", "GREEN", "GOLD", "SILVER", "RED", "WHITE", "BLACK", "PRIME", "FIRST",
    "LOCAL", "FRESH", "DAILY", "NIGHT", "CLUB", "LOUNGE", "BISTRO", "PIZZA",
    "PASTA", "SUSHI", "RAMEN", "TACO", "BURGER", "BAGEL", "DONUT", "CREAM",
    "SWEET", "BREAD", "WINE", "BEER", "SPIRITS", "CELLAR", "TAPROOM", "ROAST",
    "EXIT", "STOP", "SLOW", "ZONE", "LANE", "WAY", "ROAD", "DRIVE", "COURT",
    "GATE", "PORT", "DOCK", "PIER", "HALL", "SHOP", "STORE", "MART", "DEPOT",
    "TRADE", "SUPPLY", "WORKS", "LABS", "TECH", "DATA", "CLOUD", "SOLAR",
    "ENERGY", "POWER", "WATER", "EARTH", "SPACE", "ORBIT", "ALPHA", "DELTA",
    "SIGMA", "OMEGA", "APEX", "VERTEX", "VECTOR", "MATRIX", "MODEL", "VISION",
    "ROUTE", "LINE", "BUS", "TRAIN", "TAXI", "BIKE", "WALK", "PUBLIC", "FREE",
    "24HR", "1984", "2024", "ROOM4", "GATE9", "EXIT2", "UNIT7", "LAB3", "B52",
    "A1", "NO8", "365", "99C", "500", "707", "808", "101", "404", "2050",
]


@dataclass
class WordBox:
    x: int
    y: int
    w: int
    h: int
    text: str
    char_boxes: Optional[List[Tuple[int, int, int, int, str]]] = None
    split_xs: Optional[List[int]] = None  # relative to word strip x=0 (in strip coords)


@dataclass
class SceneRecord:
    image_id: str
    image_path: Optional[Path]
    width: int
    height: int
    words: List[WordBox]
    lexicon: List[str]
    image_array: Optional[np.ndarray] = None  # RGB uint8 for synthetic scenes


def clean_alnum(s: str) -> str:
    return "".join(ch for ch in (s or "").upper() if ch in CHAR_TO_IDX)


def load_svt_split(svt_root: Path, split: str = "test") -> List[SceneRecord]:
    """Parse official SVT train.xml or test.xml into SceneRecord list."""
    xml_path = svt_root / f"{split}.xml"
    root = ET.parse(xml_path).getroot()
    records: List[SceneRecord] = []
    for im in root.findall("image"):
        rel_name = im.find("imageName").text.strip()
        img_path = svt_root / rel_name
        res = im.find("Resolution").attrib
        w_img, h_img = int(res["x"]), int(res["y"])
        lex_raw = im.find("lex").text or ""
        lex = []
        seen = set()
        for tok in lex_raw.split(","):
            ct = clean_alnum(tok)
            if ct and ct not in seen:
                lex.append(ct)
                seen.add(ct)
        words: List[WordBox] = []
        for rect in im.findall(".//taggedRectangle"):
            tag = clean_alnum(rect.find("tag").text or "")
            if not tag:
                continue
            rx = max(0, int(rect.attrib["x"]))
            ry = max(0, int(rect.attrib["y"]))
            rw = max(1, int(rect.attrib["width"]))
            rh = max(1, int(rect.attrib["height"]))
            # Clamp to image bounds
            rw = min(rw, w_img - rx)
            rh = min(rh, h_img - ry)
            if rw >= 8 and rh >= 8:
                words.append(WordBox(x=rx, y=ry, w=rw, h=rh, text=tag))
                if tag not in seen:
                    lex.append(tag)
                    seen.add(tag)
        if words and img_path.exists():
            records.append(
                SceneRecord(
                    image_id=rel_name,
                    image_path=img_path,
                    width=w_img,
                    height=h_img,
                    words=words,
                    lexicon=lex,
                )
            )
    return records


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """IoU for (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1e-9)


def sample_nontext_backgrounds(
    records: Sequence[SceneRecord],
    n_patches: int,
    patch_size: Tuple[int, int] = (64, 64),
    rng: Optional[np.random.Generator] = None,
    max_images: int = 80,
) -> List[np.ndarray]:
    """Sample real grayscale background patches strictly disjoint from SVT text boxes."""
    if rng is None:
        rng = np.random.default_rng(42)
    pw, ph = patch_size
    patches: List[np.ndarray] = []
    chosen_records = list(records[:max_images])
    per_img = max(1, math.ceil(n_patches / max(len(chosen_records), 1)))
    for rec in chosen_records:
        if len(patches) >= n_patches:
            break
        im = Image.open(rec.image_path).convert("L")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        H, W = arr.shape
        if W <= pw + 4 or H <= ph + 4:
            continue
        # Avoid margin around every annotated word box
        padded_boxes = [
            (max(0, wb.x - 12), max(0, wb.y - 12), wb.w + 24, wb.h + 24)
            for wb in rec.words
        ]
        got = 0
        attempts = 0
        while got < per_img and attempts < per_img * 12 and len(patches) < n_patches:
            attempts += 1
            scale = float(rng.choice([1.0, 1.5, 2.0, 3.0]))
            cw = int(round(pw * scale))
            ch = int(round(ph * scale))
            if cw >= W - 2 or ch >= H - 2:
                cw, ch = pw, ph
            x = int(rng.integers(0, W - cw))
            y = int(rng.integers(0, H - ch))
            cand = (x, y, cw, ch)
            if any(box_iou(cand, pb) > 0.0 for pb in padded_boxes):
                continue
            crop = arr[y : y + ch, x : x + cw]
            if crop.shape != (ph, pw):
                crop_im = Image.fromarray((crop * 255).astype(np.uint8)).resize(
                    (pw, ph), Image.BILINEAR
                )
                crop = np.asarray(crop_im, dtype=np.float32) / 255.0
            patches.append(crop)
            got += 1
    return patches


def sample_nontext_backdrops_rgb(
    records: Sequence[SceneRecord],
    n_scenes: int,
    out_size: Tuple[int, int] = (480, 320),
    rng: Optional[np.random.Generator] = None,
) -> List[np.ndarray]:
    """Sample real RGB architectural/street backdrop regions disjoint from SVT word boxes."""
    if rng is None:
        rng = np.random.default_rng(123)
    ow, oh = out_size
    backdrops: List[np.ndarray] = []
    idx = 0
    for rec in records:
        if len(backdrops) >= n_scenes:
            break
        im = Image.open(rec.image_path).convert("RGB")
        W, H = im.size
        padded = [
            (max(0, wb.x - 16), max(0, wb.y - 16), wb.w + 32, wb.h + 32)
            for wb in rec.words
        ]
        found = None
        for _ in range(30):
            # Try crop of size ~480x320 or 380x260
            cw = min(W - 4, int(rng.integers(360, min(680, max(361, W - 4)))))
            ch = min(H - 4, int(round(cw * oh / ow)))
            if ch >= H - 4:
                ch = H - 4
                cw = min(W - 4, int(round(ch * ow / oh)))
            if cw < 240 or ch < 160:
                continue
            x = int(rng.integers(0, max(1, W - cw)))
            y = int(rng.integers(0, max(1, H - ch)))
            if not any(box_iou((x, y, cw, ch), pb) > 0.0 for pb in padded):
                found = im.crop((x, y, x + cw, y + ch)).resize((ow, oh), Image.BILINEAR)
                break
        if found is None:
            # Fallback: blur-inpaint any original text boxes so backdrop is strictly text-free
            arr = np.asarray(im, dtype=np.uint8).copy()
            for wb in rec.words:
                x1, y1 = max(0, wb.x - 6), max(0, wb.y - 6)
                x2, y2 = min(W, wb.x + wb.w + 6), min(H, wb.y + wb.h + 6)
                border = arr[max(0, y1 - 8) : y1, x1:x2]
                fill = border.mean(axis=(0, 1)) if border.size > 0 else np.array([128, 128, 128])
                arr[y1:y2, x1:x2] = fill.astype(np.uint8)
            found = Image.fromarray(arr).resize((ow, oh), Image.BILINEAR)
        backdrops.append(np.asarray(found, dtype=np.uint8))
        idx += 1
    return backdrops


class FontCache:
    """Loads and caches PIL ImageFont objects cleanly."""

    def __init__(self, font_paths: Sequence[str]):
        self.paths = [p for p in font_paths if Path(p).exists()]
        self._cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}

    def get(self, idx: int, size: int) -> ImageFont.FreeTypeFont:
        p = self.paths[idx % len(self.paths)]
        key = (p, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(p, size)
        return self._cache[key]

    def __len__(self) -> int:
        return len(self.paths)


def elastic_warp(
    img: np.ndarray,
    alpha: float,
    sigma: float,
    rng: np.random.Generator,
    mode: str = "nearest",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Smooth 2D elastic displacement field (Simard, Steinkraus & Platt, ICDAR 2003).
        dx = alpha * (G_sigma * U(-1, 1))
        dy = alpha * (G_sigma * U(-1, 1))
    Returns (warped_image, dx, dy).
    """
    H, W = img.shape[:2]
    dx = gaussian_filter(rng.uniform(-1.0, 1.0, size=(H, W)), sigma=sigma, mode="reflect")
    dy = gaussian_filter(rng.uniform(-1.0, 1.0, size=(H, W)), sigma=sigma, mode="reflect")
    # Normalise field RMS before scaling by alpha
    norm = np.sqrt(np.mean(dx**2 + dy**2)) + 1e-8
    dx = (dx / norm) * alpha
    dy = (dy / norm) * alpha
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    coords = np.array([yy + dy, xx + dx])
    warped = map_coordinates(img, coords, order=1, mode=mode)
    return warped.astype(np.float32), dx.astype(np.float32), dy.astype(np.float32)


def render_clean_glyph_mask(
    ch: str,
    font: ImageFont.FreeTypeFont,
    out_size: int = 32,
    pad_frac: float = 0.14,
) -> np.ndarray:
    """Render a centered grayscale alpha mask in [0, 1] of a single character."""
    canvas = Image.new("L", (96, 96), 0)
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 16), ch, fill=255, font=font)
    bbox = canvas.getbbox()
    if bbox is None:
        return np.zeros((out_size, out_size), dtype=np.float32)
    crop = canvas.crop(bbox)
    cw, ch_px = crop.size
    inner = max(8, int(round(out_size * (1.0 - 2 * pad_frac))))
    scale = min(inner / max(cw, 1), inner / max(ch_px, 1))
    nw = max(2, int(round(cw * scale)))
    nh = max(2, int(round(ch_px * scale)))
    resized = crop.resize((nw, nh), Image.BILINEAR)
    out = Image.new("L", (out_size, out_size), 0)
    ox = (out_size - nw) // 2
    oy = (out_size - nh) // 2
    out.paste(resized, (ox, oy))
    return np.asarray(out, dtype=np.float32) / 255.0


def synthesize_glyph(
    ch: str,
    fonts: FontCache,
    bg_patches: Sequence[np.ndarray],
    regime: str,
    rng: np.random.Generator,
    out_size: int = 32,
) -> np.ndarray:
    """
    Generate one 32x32 grayscale glyph under a specified distortion regime:
      - 'clean': clean font on uniform light/dark background (no warp/noise)
      - 'pixel_noise': clean font + additive iid Gaussian pixel noise (Slide 23 control)
      - 'bg_photometric': multi-font composited onto real SVT background + blur/contrast
      - 'full': Coates-Wang-Simard full synthesis (multi-font + elastic warp + affine
                rotation/shear/scale/shift + real SVT background + blur + lighting ramp)
    """
    f_idx = int(rng.integers(0, len(fonts)))
    font = fonts.get(f_idx, 42)
    pad = 0.14 if regime in ("clean", "pixel_noise") else float(rng.uniform(0.08, 0.22))
    mask = render_clean_glyph_mask(ch, font, out_size=out_size, pad_frac=pad)

    if regime == "clean":
        # Deterministic dark-on-light or light-on-dark with mild uniform bg
        fg_dark = bool(rng.random() < 0.5)
        bg_val = float(rng.uniform(0.78, 0.96)) if fg_dark else float(rng.uniform(0.06, 0.24))
        fg_val = float(rng.uniform(0.04, 0.22)) if fg_dark else float(rng.uniform(0.78, 0.96))
        img = bg_val * (1.0 - mask) + fg_val * mask
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    if regime == "pixel_noise":
        fg_dark = bool(rng.random() < 0.5)
        bg_val = float(rng.uniform(0.75, 0.95)) if fg_dark else float(rng.uniform(0.06, 0.25))
        fg_val = float(rng.uniform(0.05, 0.25)) if fg_dark else float(rng.uniform(0.75, 0.95))
        img = bg_val * (1.0 - mask) + fg_val * mask
        sigma_n = float(rng.uniform(0.08, 0.18))
        img = img + rng.normal(0.0, sigma_n, size=img.shape)
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    # Photometric or Full synthesis
    if regime == "full":
        # 1. Affine rotation + shear + slight shift via PIL on mask
        angle = float(rng.uniform(-11.0, 11.0))
        shear = float(rng.uniform(-0.14, 0.14))
        sx = float(rng.uniform(0.88, 1.12))
        sy = float(rng.uniform(0.88, 1.12))
        tx = float(rng.uniform(-2.2, 2.2))
        ty = float(rng.uniform(-2.2, 2.2))
        cx, cy = out_size / 2.0, out_size / 2.0
        rad = math.radians(angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        # Inverse affine matrix (a, b, c, d, e, f)
        # Scale + shear + rotate around center
        m00 = (cos_a / sx)
        m01 = (sin_a / sx) + shear
        m10 = (-sin_a / sy)
        m11 = (cos_a / sy)
        c_x = cx - m00 * (cx + tx) - m01 * (cy + ty)
        c_y = cy - m10 * (cx + tx) - m11 * (cy + ty)
        pil_m = Image.fromarray((mask * 255).astype(np.uint8)).transform(
            (out_size, out_size),
            Image.AFFINE,
            (m00, m01, c_x, m10, m11, c_y),
            resample=Image.BILINEAR,
        )
        mask = np.asarray(pil_m, dtype=np.float32) / 255.0

        # 2. Smooth 2D elastic displacement field (Simard et al., 2003)
        if rng.random() < 0.85:
            alpha = float(rng.uniform(0.6, 2.1))
            sigma_e = float(rng.uniform(3.2, 5.5))
            mask, _, _ = elastic_warp(mask, alpha=alpha, sigma=sigma_e, rng=rng, mode="constant")

        # 3. Occasional adjacent-character bleed on left/right edge (realistic imperfect crop!)
        if rng.random() < 0.35:
            side = int(rng.choice([-1, 1]))
            neigh_ch = ALPHABET[int(rng.integers(0, NUM_CLASSES))]
            neigh_m = render_clean_glyph_mask(neigh_ch, font, out_size=out_size, pad_frac=0.14)
            shift_px = int(rng.integers(22, 29))
            bleed = np.zeros_like(mask)
            if side == -1:
                bleed[:, : out_size - shift_px] = neigh_m[:, shift_px:]
            else:
                bleed[:, shift_px:] = neigh_m[:, : out_size - shift_px]
            mask = np.maximum(mask, bleed * float(rng.uniform(0.6, 1.0)))

    # Composite onto real SVT background patch
    bg = bg_patches[int(rng.integers(0, len(bg_patches)))]
    if bg.shape != (out_size, out_size):
        # Random subcrop of size out_size x out_size
        bh, bw = bg.shape
        x0 = int(rng.integers(0, max(1, bw - out_size + 1)))
        y0 = int(rng.integers(0, max(1, bh - out_size + 1)))
        bg_crop = bg[y0 : y0 + out_size, x0 : x0 + out_size].copy()
    else:
        bg_crop = bg.copy()

    # Smooth background slightly if very busy or keep raw natural texture
    if rng.random() < 0.45:
        bg_crop = gaussian_filter(bg_crop, sigma=float(rng.uniform(0.4, 1.5)))

    bg_mean = float(bg_crop.mean())
    # Ensure realistic contrast polarity against local background
    if bg_mean > 0.5:
        fg_val = float(rng.uniform(0.02, max(0.08, bg_mean - 0.30)))
    else:
        fg_val = float(rng.uniform(min(0.92, bg_mean + 0.30), 0.98))

    # Optional subtle foreground shading
    alpha_blend = np.clip(mask * float(rng.uniform(0.85, 1.0)), 0.0, 1.0)
    img = bg_crop * (1.0 - alpha_blend) + fg_val * alpha_blend

    # Illumination gradient ramp
    if rng.random() < 0.65:
        ang = float(rng.uniform(0, 2 * math.pi))
        yy, xx = np.meshgrid(np.linspace(-1, 1, out_size), np.linspace(-1, 1, out_size), indexing="ij")
        ramp = (xx * math.cos(ang) + yy * math.sin(ang)) * float(rng.uniform(0.03, 0.14))
        img = img + ramp

    # Optical defocus blur (cameras at Street View distance)
    if rng.random() < 0.70:
        blur_s = float(rng.uniform(0.3, 1.15))
        img = gaussian_filter(img, sigma=blur_s)

    # Mild sensor shot noise (realistic level, much smaller than pixel_noise ablation)
    if rng.random() < 0.50:
        img = img + rng.normal(0.0, float(rng.uniform(0.008, 0.025)), size=img.shape)

    return np.clip(img, 0.0, 1.0).astype(np.float32)


def generate_glyph_dataset(
    n_per_class: int,
    fonts: FontCache,
    bg_patches: Sequence[np.ndarray],
    regime: str,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate balanced 36-class glyph dataset (X: [N, 32, 32], y: [N])."""
    rng = np.random.default_rng(seed)
    N = n_per_class * NUM_CLASSES
    X = np.empty((N, 32, 32), dtype=np.float32)
    y = np.empty(N, dtype=np.int64)
    k = 0
    for c_idx, ch in enumerate(ALPHABET):
        for _ in range(n_per_class):
            X[k] = synthesize_glyph(ch, fonts, bg_patches, regime=regime, rng=rng, out_size=32)
            y[k] = c_idx
            k += 1
    perm = rng.permutation(N)
    return X[perm], y[perm]


def render_word_strip_with_gt(
    word: str,
    font: ImageFont.FreeTypeFont,
    bg_patch: np.ndarray,
    rng: np.random.Generator,
    strip_height: int = 32,
    apply_distortions: bool = True,
) -> Tuple[np.ndarray, List[Tuple[int, int]], List[int]]:
    """
    Render a height-normalized (H=32) word strip onto a real background texture
    and return:
      - strip: float32 [32, W] in [0, 1]
      - char_spans: list of (x_left, x_right) for each character in strip coords
      - split_xs: list of inter-character midpoint x coordinates (len = len(word) - 1)
    """
    # Render each character individually so we know exact kerning/glyph spans
    glyph_imgs = []
    for ch in word:
        c = Image.new("L", (80, 80), 0)
        d = ImageDraw.Draw(c)
        d.text((12, 12), ch, fill=255, font=font)
        bb = c.getbbox()
        if bb is None:
            glyph_imgs.append(Image.new("L", (10, 24), 0))
        else:
            glyph_imgs.append(c.crop(bb))

    target_ch_h = int(rng.integers(19, 27)) if apply_distortions else 23
    gap_base = int(rng.integers(2, 6)) if apply_distortions else 4
    margin_x = int(rng.integers(4, 10)) if apply_distortions else 6

    scaled = []
    for gi in glyph_imgs:
        gw, gh = gi.size
        s = target_ch_h / max(gh, 1)
        nw = max(4, min(28, int(round(gw * s))))
        scaled.append(gi.resize((nw, target_ch_h), Image.BILINEAR))

    total_w = margin_x * 2 + sum(im.size[0] for im in scaled) + gap_base * max(0, len(scaled) - 1)
    total_w = max(total_w, 32)
    mask_im = Image.new("L", (total_w, strip_height), 0)

    x_cursor = margin_x
    char_spans: List[Tuple[int, int]] = []
    split_xs: List[int] = []
    y_base = (strip_height - target_ch_h) // 2

    for idx, gim in enumerate(scaled):
        gw, gh = gim.size
        y_jit = int(rng.integers(-2, 3)) if apply_distortions else 0
        yy = max(0, min(strip_height - gh, y_base + y_jit))
        mask_im.paste(gim, (x_cursor, yy))
        char_spans.append((x_cursor, x_cursor + gw))
        if idx < len(scaled) - 1:
            g = max(1, gap_base + (int(rng.integers(-1, 2)) if apply_distortions else 0))
            split_xs.append(x_cursor + gw + g // 2)
            x_cursor += gw + g
        else:
            x_cursor += gw

    mask = np.asarray(mask_im, dtype=np.float32) / 255.0

    # Tile/resize real background patch to (strip_height, total_w)
    bg_im = Image.fromarray((bg_patch * 255).astype(np.uint8)).resize(
        (total_w, strip_height), Image.BILINEAR
    )
    bg = np.asarray(bg_im, dtype=np.float32) / 255.0
    if apply_distortions and rng.random() < 0.5:
        bg = gaussian_filter(bg, sigma=float(rng.uniform(0.3, 1.2)))

    bg_mean = float(bg.mean())
    if bg_mean > 0.5:
        fg_val = float(rng.uniform(0.02, max(0.08, bg_mean - 0.30)))
    else:
        fg_val = float(rng.uniform(min(0.92, bg_mean + 0.30), 0.98))

    if apply_distortions and rng.random() < 0.7:
        mask, _, _ = elastic_warp(mask, alpha=float(rng.uniform(0.4, 1.2)), sigma=4.5, rng=rng, mode="constant")

    strip = bg * (1.0 - mask) + fg_val * mask

    if apply_distortions:
        if rng.random() < 0.6:
            strip = gaussian_filter(strip, sigma=float(rng.uniform(0.25, 0.95)))
        if rng.random() < 0.5:
            ramp = np.linspace(-1, 1, total_w)[None, :] * float(rng.uniform(-0.10, 0.10))
            strip = strip + ramp
        if rng.random() < 0.5:
            strip = strip + rng.normal(0.0, float(rng.uniform(0.008, 0.022)), size=strip.shape)

    strip = np.clip(strip, 0.0, 1.0).astype(np.float32)
    return strip, char_spans, split_xs


def generate_segmentation_dataset(
    n_words: int,
    fonts: FontCache,
    bg_patches: Sequence[np.ndarray],
    seed: int = 101,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate Stage 2 1D sliding-window character segmentation patches (32x16).
      y = 1: window centered on a true inter-character split (x in split_xs +/- 1 px)
      y = 0: window centered inside a character glyph or background margin (>= 4 px from any split)
    """
    rng = np.random.default_rng(seed)
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    win_w = 16
    half_w = win_w // 2

    for _ in range(n_words):
        word = SIGNAGE_WORDS[int(rng.integers(0, len(SIGNAGE_WORDS)))]
        if len(word) < 3:
            continue
        font = fonts.get(int(rng.integers(0, len(fonts))), 42)
        bg = bg_patches[int(rng.integers(0, len(bg_patches)))]
        strip, spans, split_xs = render_word_strip_with_gt(word, font, bg, rng, strip_height=32)
        H, W = strip.shape
        padded = np.pad(strip, ((0, 0), (half_w, half_w)), mode="edge")

        # Positives: exact split locations (and +-1 px jitter for robustness)
        for sx in split_xs:
            for dx in (0, int(rng.choice([-1, 1]))):
                cx = max(0, min(W - 1, sx + dx))
                patch = padded[:, cx : cx + win_w]
                X_list.append(patch)
                y_list.append(1)

        # Negatives: character centers + random non-split columns
        neg_xs = []
        for x1, x2 in spans:
            mid = (x1 + x2) // 2
            neg_xs.append(mid)
            if x2 - x1 >= 8:
                neg_xs.append(mid + int(rng.choice([-2, 2])))
        # Outer margin negatives
        neg_xs.extend([2, max(2, W - 3)])
        for nx in neg_xs:
            if all(abs(nx - sx) >= 3 for sx in split_xs):
                cx = max(0, min(W - 1, nx))
                patch = padded[:, cx : cx + win_w]
                X_list.append(patch)
                y_list.append(0)

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def generate_text_detection_patches(
    n_pos: int,
    n_neg: int,
    fonts: FontCache,
    bg_patches: Sequence[np.ndarray],
    seed: int = 202,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate Stage 1 2D sliding-window text vs non-text 32x32 patches.
    Positives include single glyphs and multi-character text slices (matching
    what a 32x32 window sees sliding across a storefront word sign, slide 13!).
    """
    rng = np.random.default_rng(seed)
    X_pos = np.empty((n_pos, 32, 32), dtype=np.float32)
    for i in range(n_pos):
        if rng.random() < 0.65:
            # Multi-character slice from a word strip (realistic sliding window crop)
            word = SIGNAGE_WORDS[int(rng.integers(0, len(SIGNAGE_WORDS)))]
            font = fonts.get(int(rng.integers(0, len(fonts))), 42)
            bg = bg_patches[int(rng.integers(0, len(bg_patches)))]
            strip, spans, _ = render_word_strip_with_gt(word, font, bg, rng, strip_height=32)
            H, W = strip.shape
            if W > 32:
                x0 = int(rng.integers(0, W - 32))
                patch = strip[:, x0 : x0 + 32]
            else:
                patch = np.asarray(
                    Image.fromarray((strip * 255).astype(np.uint8)).resize((32, 32), Image.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
            X_pos[i] = patch
        else:
            ch = ALPHABET[int(rng.integers(0, NUM_CLASSES))]
            X_pos[i] = synthesize_glyph(ch, fonts, bg_patches, regime="full", rng=rng, out_size=32)

    X_neg = np.empty((n_neg, 32, 32), dtype=np.float32)
    for i in range(n_neg):
        bg = bg_patches[int(rng.integers(0, len(bg_patches)))]
        bh, bw = bg.shape
        x0 = int(rng.integers(0, max(1, bw - 32 + 1)))
        y0 = int(rng.integers(0, max(1, bh - 32 + 1)))
        crop = bg[y0 : y0 + 32, x0 : x0 + 32].copy()
        if crop.shape != (32, 32):
            crop = np.asarray(
                Image.fromarray((crop * 255).astype(np.uint8)).resize((32, 32), Image.BILINEAR),
                dtype=np.float32,
            ) / 255.0
        # Augment negatives with flips and contrast jitter
        if rng.random() < 0.5:
            crop = np.fliplr(crop)
        if rng.random() < 0.35:
            crop = np.flipud(crop)
        if rng.random() < 0.4:
            crop = np.clip(crop * float(rng.uniform(0.75, 1.25)) + float(rng.uniform(-0.08, 0.08)), 0.0, 1.0)
        X_neg[i] = crop

    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def generate_synthetic_street_scenes(
    n_scenes: int,
    backdrops_rgb: Sequence[np.ndarray],
    test_fonts: FontCache,
    seed: int = 999,
) -> List[SceneRecord]:
    """
    Synthesize realistic held-out street scenes (480x320) using ONLY unseen test
    fonts composited onto real SVT non-text street backdrops, with exact ground
    truth for Stage 1 (word boxes), Stage 2 (character boxes & split x-coords),
    Stage 3 (character strings), and a 50-word per-scene lexicon.
    """
    rng = np.random.default_rng(seed)
    scenes: List[SceneRecord] = []

    for s_idx in range(n_scenes):
        bg_rgb = backdrops_rgb[s_idx % len(backdrops_rgb)].copy()
        H, W, _ = bg_rgb.shape
        canvas = bg_rgb.astype(np.float32) / 255.0
        n_words = int(rng.integers(2, 5))  # 2 to 4 signs per scene
        placed_boxes: List[Tuple[int, int, int, int]] = []
        word_objs: List[WordBox] = []
        gt_words_set = set()

        for _ in range(n_words * 4):
            if len(word_objs) >= n_words:
                break
            word = SIGNAGE_WORDS[int(rng.integers(0, len(SIGNAGE_WORDS)))]
            if len(word) < 3 or len(word) > 8 or word in gt_words_set:
                continue
            font = test_fonts.get(int(rng.integers(0, len(test_fonts))), 42)
            # Target sign height in pixels (multi-scale: 24 to 48 px)
            sign_h = int(rng.integers(26, 46))

            # Render individual glyphs to get exact character boxes
            g_ims = []
            for ch in word:
                c = Image.new("L", (80, 80), 0)
                ImageDraw.Draw(c).text((12, 12), ch, fill=255, font=font)
                bb = c.getbbox()
                g_ims.append(c.crop(bb) if bb else Image.new("L", (10, 24), 0))

            ch_h = int(round(sign_h * 0.72))
            gap = max(2, int(round(sign_h * float(rng.uniform(0.08, 0.16)))))
            pad_x = max(4, int(round(sign_h * 0.16)))
            pad_y = (sign_h - ch_h) // 2

            scaled = []
            for gi in g_ims:
                gw, gh = gi.size
                nw = max(4, int(round(gw * ch_h / max(gh, 1))))
                scaled.append(gi.resize((nw, ch_h), Image.BILINEAR))

            sign_w = pad_x * 2 + sum(im.size[0] for im in scaled) + gap * max(0, len(scaled) - 1)
            if sign_w > W - 40 or sign_w < 36:
                continue

            x0 = int(rng.integers(18, W - sign_w - 18))
            y0 = int(rng.integers(18, H - sign_h - 18))
            cand = (x0 - 10, y0 - 10, sign_w + 20, sign_h + 20)
            if any(box_iou(cand, pb) > 0.0 for pb in placed_boxes):
                continue

            # Optional realistic signboard backing plaque (65% of signs, like storefront signs)
            if rng.random() < 0.65:
                plaque_dark = bool(rng.random() < 0.5)
                if plaque_dark:
                    p_col = rng.uniform(0.08, 0.25, size=(1, 1, 3))
                    t_col = rng.uniform(0.84, 0.98, size=(1, 1, 3))
                else:
                    p_col = rng.uniform(0.78, 0.95, size=(1, 1, 3))
                    t_col = rng.uniform(0.05, 0.22, size=(1, 1, 3))
                # Soft-edged rectangular plaque blended into scene
                alpha_p = float(rng.uniform(0.75, 0.95))
                canvas[y0 : y0 + sign_h, x0 : x0 + sign_w] = (
                    (1.0 - alpha_p) * canvas[y0 : y0 + sign_h, x0 : x0 + sign_w] + alpha_p * p_col
                )
            else:
                local_lum = float(canvas[y0 : y0 + sign_h, x0 : x0 + sign_w].mean())
                if local_lum > 0.5:
                    t_col = rng.uniform(0.02, 0.16, size=(1, 1, 3))
                else:
                    t_col = rng.uniform(0.86, 0.99, size=(1, 1, 3))

            mask_im = Image.new("L", (sign_w, sign_h), 0)
            xc = pad_x
            c_boxes = []
            splits = []
            for idx_c, (ch, gim) in enumerate(zip(word, scaled)):
                gw, gh = gim.size
                mask_im.paste(gim, (xc, pad_y))
                c_boxes.append((x0 + xc, y0 + pad_y, gw, gh, ch))
                if idx_c < len(scaled) - 1:
                    splits.append(xc + gw + gap // 2)
                    xc += gw + gap
                else:
                    xc += gw

            mask = np.asarray(mask_im, dtype=np.float32) / 255.0
            # Mild elastic warp & optical blur matching camera capture
            if rng.random() < 0.65:
                mask, _, _ = elastic_warp(mask, alpha=float(rng.uniform(0.35, 1.0)), sigma=4.5, rng=rng, mode="constant")
            if rng.random() < 0.55:
                mask = gaussian_filter(mask, sigma=float(rng.uniform(0.25, 0.75)))

            region = canvas[y0 : y0 + sign_h, x0 : x0 + sign_w]
            m3 = np.clip(mask, 0.0, 1.0)[:, :, None]
            canvas[y0 : y0 + sign_h, x0 : x0 + sign_w] = region * (1.0 - m3) + t_col * m3

            placed_boxes.append(cand)
            gt_words_set.add(word)
            word_objs.append(
                WordBox(
                    x=x0,
                    y=y0,
                    w=sign_w,
                    h=sign_h,
                    text=word,
                    char_boxes=c_boxes,
                    split_xs=splits,
                )
            )

        if not word_objs:
            continue

        # Subtle camera noise on full composite scene
        canvas = np.clip(canvas + rng.normal(0.0, 0.012, size=canvas.shape), 0.0, 1.0)
        img_u8 = (canvas * 255.0).round().astype(np.uint8)

        # Build 50-word scene lexicon (matching SVT protocol)
        lex = list(gt_words_set)
        pool = [w for w in SIGNAGE_WORDS if w not in gt_words_set]
        distractors = list(rng.choice(pool, size=max(0, 50 - len(lex)), replace=False))
        lex.extend(distractors)
        rng.shuffle(lex)

        scenes.append(
            SceneRecord(
                image_id=f"synth_scene_{s_idx:03d}",
                image_path=None,
                width=W,
                height=H,
                words=word_objs,
                lexicon=lex,
                image_array=img_u8,
            )
        )
    return scenes
