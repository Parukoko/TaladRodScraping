from __future__ import annotations

import html
import json
import logging
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from taladrod.config import OUTPUT_DIR

logger = logging.getLogger(__name__)

TECH_METRIC = "topiq_nr"
AES_METRIC = "topiq_iaa"
TECH_WEIGHT = 0.75
AES_WEIGHT = 0.25
MODEL_LONG_SIDE = 1024
FEATURE_LONG_SIDE = 1024
CACHE_VERSION = 1

SHARPNESS_BLUR_THRESHOLD = 600.0  # p10 of Laplacian variance
DARK_MEAN = 50  # p10 of mean brightness
BRIGHT_MEAN = 200  # above p90 (152); bright exteriors are normal
LOW_CONTRAST_STD = 30  # well below p10 (51)
UNDEREXPOSED_FRACTION = 0.30  # p90; black tyres/interiors are normal
OVEREXPOSED_FRACTION = 0.10  # p90
MIN_LONG_SIDE = 600  # taladrod serves images at max 600px
GOOD_MIN = 7.5
LOW_MAX = 6.0

# Dealer text overlay (watermark, phone, LINE id, promo card) via EasyOCR.
# Plain "has text" is useless here: odometers, plates, registration books and tax
# stickers are legitimate content. Only contact/promo patterns count, plus dealer-
# style names in the top/bottom band. On the 1,298-image set this flagged 14 images,
# all true dealer overlays/ad cards on manual review.
OCR_LANGS = ("th", "en")
OCR_MIN_CONF = 0.5
OCR_EDGE_BAND = 0.15  # fraction of height at top/bottom
# Points taken off quality_score for a dealer text overlay: IQA models rate clean
# ad cards and watermarked photos highly, but they are worse listing photos.
OVERLAY_PENALTY = 2.0
_PHONE_RE = re.compile(r"(?<!\d)0\d{8,9}(?!\d)|0\d{1,2}-\d{3,4}-?\d{0,4}")
_CONTACT_RE = re.compile(
    r"@[a-z0-9_.]{3,}|\bline\b|www\.|\.com\b|\.co\.th\b|facebook"
    r"|โทร|ติดต่อ|สาขา|โปรโมชั่น|สแกน|scan|เปิดบริการ|ผ่อน|ดาวน์",
    re.IGNORECASE,
)
_DEALER_RE = re.compile(r"cars?\b|car\s|auto|motor|รถมือสอง", re.IGNORECASE)

QUALITY_KEYS = (
    "technical_score",
    "aesthetic_score",
    "quality_raw",
    "quality_features",
    "quality_flags",
    "quality_explanation",
    "percentile_in_dataset",
    "has_text_overlay",
    "overlay_text",
)


def _mark_unscored(img: dict, error: str) -> None:
    for k in QUALITY_KEYS:
        img.pop(k, None)
    img["quality_score"] = None
    img["error"] = error


def to_0_10(raw: float, metric: str) -> float:
    if metric in ("topiq_nr", "clipiqa+", "maniqa"):  # ~0-1
        v = raw * 10
    elif metric in ("musiq",):  # ~0-100
        v = raw / 10
    elif metric in ("topiq_iaa", "nima", "musiq-ava"):  # ~1-10
        v = (raw - 1) / 9 * 10
    else:
        raise ValueError(f"No fixed scale defined for metric {metric!r}")
    return float(np.clip(v, 0, 10))


def combine(technical: float, aesthetic: float | None) -> float:
    if aesthetic is None:
        return round(technical, 1)
    return round(
        float(np.clip(TECH_WEIGHT * technical + AES_WEIGHT * aesthetic, 0, 10)), 1
    )


def _resize_long_side(img: np.ndarray, long_side: int):
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(
        img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )


def image_features(img_bgr: np.ndarray) -> dict:
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(
        _resize_long_side(img_bgr, FEATURE_LONG_SIDE), cv2.COLOR_BGR2GRAY
    )
    return {
        "width": int(w),
        "height": int(h),
        "sharpness_laplacian_var": round(
            float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1
        ),
        "brightness_mean": round(float(gray.mean()), 1),
        "contrast_std": round(float(gray.std()), 1),
        "pct_underexposed": round(float((gray <= 10).mean()), 4),
        "pct_overexposed": round(float((gray >= 245).mean()), 4),
    }


def flags_for(features: dict) -> list[str]:
    f = features
    flags = []
    if f["sharpness_laplacian_var"] < SHARPNESS_BLUR_THRESHOLD:
        flags.append("blurry")
    if f["brightness_mean"] < DARK_MEAN:
        flags.append("too_dark")
    if f["brightness_mean"] > BRIGHT_MEAN:
        flags.append("too_bright")
    if f["pct_overexposed"] > OVEREXPOSED_FRACTION:
        flags.append("overexposed")
    if f["pct_underexposed"] > UNDEREXPOSED_FRACTION:
        flags.append("crushed_shadows")
    if f["contrast_std"] < LOW_CONTRAST_STD:
        flags.append("low_contrast")
    if max(f["width"], f["height"]) < MIN_LONG_SIDE:
        flags.append("low_resolution")
    if f.get("text_overlay"):
        flags.append("text_overlay")
    return flags


def text_overlay_reasons(boxes: list) -> list[str]:
    """boxes: [conf, x0, y0, x1, y1, text] with coords normalised to 0-1."""
    reasons = set()
    for conf, _x0, y0, _x1, y1, text in boxes:
        if conf < OCR_MIN_CONF:
            continue
        m = _PHONE_RE.search(text)
        if m and len(re.sub(r"\D", "", m.group())) >= 8:
            reasons.add("phone")
        if _CONTACT_RE.search(text):
            reasons.add("contact")
        if (y1 <= OCR_EDGE_BAND or y0 >= 1 - OCR_EDGE_BAND) and _DEALER_RE.search(text):
            reasons.add("dealer_name")
    return sorted(reasons)


_FLAG_TEXT = {
    "blurry": lambda f: (
        f"soft focus (sharpness {f['sharpness_laplacian_var']:.0f} < {SHARPNESS_BLUR_THRESHOLD:.0f})"
    ),
    "too_dark": lambda f: f"dark (mean {f['brightness_mean']:.0f}/255)",
    "too_bright": lambda f: f"very bright (mean {f['brightness_mean']:.0f}/255)",
    "overexposed": lambda f: f"{f['pct_overexposed']:.0%} blown highlights",
    "crushed_shadows": lambda f: f"{f['pct_underexposed']:.0%} crushed shadows",
    "low_contrast": lambda f: f"low contrast (std {f['contrast_std']:.0f})",
    "low_resolution": lambda f: f"low resolution ({f['width']}x{f['height']})",
    "text_overlay": lambda f: f"dealer text overlay ({', '.join(f['text_overlay'])})",
}


def _explain_pixels(score: float, flags: list[str], features: dict) -> str:
    band = "Good" if score >= GOOD_MIN else "Fair" if score >= LOW_MAX else "Low"
    if not flags:
        if band == "Good":
            return "Good score: no exposure, sharpness or resolution issues detected"
        return (
            f"{band} score from the model; no simple pixel-level issue found "
            "(may be noise, compression or composition)"
        )
    issues = ", ".join(_FLAG_TEXT[f](features) for f in flags)
    if band == "Good":
        return f"Good score; minor notes: {issues}"
    return f"{band} score, likely due to: {issues}"


def explain(
    score: float, flags: list[str], features: dict, penalty: float = 0.0
) -> str:
    """score is the final score; penalty is what the text overlay took off it."""
    pixel_flags = [f for f in flags if f != "text_overlay"]
    text = _explain_pixels(score + penalty, pixel_flags, features)
    if "text_overlay" not in flags:
        return text + "."
    overlay = _FLAG_TEXT["text_overlay"](features)
    if penalty:
        return f"{text}; {overlay} lowered it by {penalty:.1f} to {score:.1f}."
    return f"{text}; also {overlay}."


class Scorer:
    def __init__(self, device: str = "cpu", aesthetic: bool = True):
        import pyiqa
        import torch

        if device == "mps" and not torch.backends.mps.is_available():
            logger.warning("MPS not available, falling back to CPU")
            device = "cpu"
        self.device = torch.device(device)
        self.tech = pyiqa.create_metric(TECH_METRIC, device=self.device)
        self.aes = (
            pyiqa.create_metric(AES_METRIC, device=self.device) if aesthetic else None
        )

    def _tensor(self, img_bgr: np.ndarray):
        import torch

        rgb = _resize_long_side(img_bgr, MODEL_LONG_SIDE)[:, :, ::-1].copy()
        return (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .float()
            .div(255)
            .unsqueeze(0)
            .to(self.device)
        )

    def raw_scores(self, img_bgr: np.ndarray) -> dict:
        import torch

        x = self._tensor(img_bgr)
        with torch.no_grad():
            out = {TECH_METRIC: float(self.tech(x).item())}
            if self.aes is not None:
                out[AES_METRIC] = float(self.aes(x).item())
        return out


class TextDetector:
    # easyocr is imported lazily (heavy; first run downloads ~100 MB of models).
    def __init__(self, device: str = "cpu"):
        import easyocr

        self.reader = easyocr.Reader(
            list(OCR_LANGS), gpu=device != "cpu", verbose=False
        )

    def boxes(self, img_bgr: np.ndarray) -> list:
        h, w = img_bgr.shape[:2]
        out = []
        for box, text, conf in self.reader.readtext(img_bgr):
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            out.append(
                [
                    round(float(conf), 3),
                    round(min(xs) / w, 3),
                    round(min(ys) / h, 3),
                    round(max(xs) / w, 3),
                    round(max(ys) / h, 3),
                    text,
                ]
            )
        return out


def _cache_key(path: Path, aesthetic: bool) -> str:
    st = path.stat()
    return (
        f"v{CACHE_VERSION}|{TECH_METRIC}|{AES_METRIC if aesthetic else '-'}"
        f"|{MODEL_LONG_SIDE}|{path.name}|{st.st_size}|{int(st.st_mtime)}"
    )


def score_listings(
    output_dir: Path = OUTPUT_DIR,
    device: str = "cpu",
    aesthetic: bool = False,
    ocr: bool = True,
    overlay_penalty: float = OVERLAY_PENALTY,
) -> list[dict]:

    listings_path = output_dir / "listings.json"
    data_path = output_dir / "data.json"
    cache_path = output_dir / "quality_cache.json"
    cars = json.loads(listings_path.read_text(encoding="utf-8"))
    cache = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.exists()
        else {}
    )

    entries = [
        img for car in cars for img in car.get("images", []) if img.get("local_path")
    ]
    scorer = None
    detector = None
    for img in tqdm(entries, desc="Scoring images", unit="img"):
        path = output_dir / img["local_path"]
        if not path.exists():
            _mark_unscored(img, "file missing")
            continue
        key = _cache_key(path, aesthetic)
        need_iqa = key not in cache
        need_ocr = ocr and "ocr" not in cache.get(key, {})
        if need_iqa or need_ocr:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                _mark_unscored(img, "file unreadable")
                continue
            if need_iqa:
                if scorer is None:
                    scorer = Scorer(device=device, aesthetic=aesthetic)
                cache[key] = {
                    "raw": scorer.raw_scores(bgr),
                    "features": image_features(bgr),
                }
            if need_ocr:
                if detector is None:
                    detector = TextDetector(device=device)
                # OCR results are stored next to the IQA entry so adding OCR to an
                # existing cache does not re-run the IQA models.
                cache[key]["ocr"] = detector.boxes(bgr)
        img["_cached"] = cache[key]

    scored = [img for img in entries if "_cached" in img]

    for img in scored:
        c = img.pop("_cached")
        raw, feats = c["raw"], dict(c["features"])
        boxes = c.get("ocr") if ocr else None
        if boxes is not None:
            feats["text_overlay"] = text_overlay_reasons(boxes)
        tech = to_0_10(raw[TECH_METRIC], TECH_METRIC)
        aes = to_0_10(raw[AES_METRIC], AES_METRIC) if AES_METRIC in raw else None
        score = combine(tech, aes)
        flags = flags_for(feats)
        penalty = 0.0
        if "text_overlay" in flags and overlay_penalty:
            penalty = round(min(overlay_penalty, score), 1)
            score = round(score - penalty, 1)
        img.update(
            quality_score=score,
            technical_score=round(tech, 1),
            aesthetic_score=round(aes, 1) if aes is not None else None,
            quality_raw={k: round(v, 4) for k, v in raw.items()},
            quality_features=feats,
            quality_flags=flags,
            quality_explanation=explain(score, flags, feats, penalty),
            has_text_overlay=bool(feats["text_overlay"]) if boxes is not None else None,
            overlay_text=(
                [b[5] for b in boxes if b[0] >= OCR_MIN_CONF]
                if boxes is not None and feats.get("text_overlay")
                else []
            ),
        )
        img.pop("error", None)

    all_scores = np.array([img["quality_score"] for img in scored])
    for img in scored:
        img["percentile_in_dataset"] = round(
            float((all_scores < img["quality_score"]).mean()) * 100
        )

    for car in cars:
        vals = [
            i["quality_score"]
            for i in car.get("images", [])
            if i.get("quality_score") is not None
        ]
        car["photo_quality"] = {
            "mean": round(float(np.mean(vals)), 1) if vals else None,
            "min": min(vals) if vals else None,
            "max": max(vals) if vals else None,
            "n_scored": len(vals),
            "n_text_overlay": sum(
                1 for i in car.get("images", []) if i.get("has_text_overlay")
            ),
        }

    missing = sum(
        1
        for c in cars
        for i in c.get("images", [])
        if i.get("local_path") and i.get("quality_score") is None
    )
    if missing:
        logger.warning("%d downloaded images have no quality score", missing)

    meta = {
        "technical_model": f"pyiqa:{TECH_METRIC} (KonIQ-10k)",
        "aesthetic_model": f"pyiqa:{AES_METRIC} (AVA)" if aesthetic else None,
        "weights": {
            "technical": TECH_WEIGHT if aesthetic else 1.0,
            "aesthetic": AES_WEIGHT if aesthetic else 0.0,
        },
        "sharpness_blur_threshold": SHARPNESS_BLUR_THRESHOLD,
        "ocr": f"easyocr {'+'.join(OCR_LANGS)} (conf >= {OCR_MIN_CONF})"
        if ocr
        else None,
        "overlay_penalty": overlay_penalty if ocr else None,
        "n_images_scored": len(scored),
        "n_text_overlay": sum(1 for i in scored if i.get("has_text_overlay")),
    }
    data_path.write_text(
        json.dumps(cars, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    (output_dir / "quality_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    write_contact_sheet(scored, output_dir / "quality_report.html", meta)
    logger.info(
        "Scored %d images; mean %.2f; wrote %s; report at %s",
        len(scored),
        all_scores.mean() if len(scored) else float("nan"),
        data_path,
        output_dir / "quality_report.html",
    )
    return cars


def write_contact_sheet(scored: list[dict], out: Path, meta: dict, n: int = 20) -> None:
    ranked = sorted(scored, key=lambda i: i["quality_score"], reverse=True)
    mid = len(ranked) // 2
    sections = [
        (f"Top {n}", ranked[:n]),
        ("Middle 10", ranked[max(0, mid - 5) : mid + 5]),
        (f"Bottom {n}", ranked[-n:][::-1]),
        ("Dealer text overlay", [i for i in ranked if i.get("has_text_overlay")]),
    ]

    def card(img: dict) -> str:
        flags = " ".join(f"<span class=flag>{f}</span>" for f in img["quality_flags"])
        sub = f"tech {img['technical_score']}"
        if img.get("aesthetic_score") is not None:
            sub += f" · aes {img['aesthetic_score']}"
        return (
            f"<figure><img src='{html.escape(img['local_path'])}' loading=lazy>"
            f"<figcaption><b>{img['quality_score']:.1f}</b> <small>{sub}</small><br>"
            f"<small>{html.escape(img['local_path'].split('/')[-1])}</small> {flags}<br>"
            f"<small>{html.escape(img['quality_explanation'])}</small></figcaption></figure>"
        )

    body = "".join(
        f"<h2>{title}</h2><div class=grid>{''.join(card(i) for i in items)}</div>"
        for title, items in sections
    )
    out.write_text(
        "<!doctype html><meta charset=utf-8><title>Photo quality report</title><style>"
        "body{font:14px system-ui;margin:16px;background:#fafafa}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px}"
        "figure{margin:0;background:#fff;border:1px solid #ddd;padding:6px}"
        "img{width:100%;aspect-ratio:4/3;object-fit:cover}"
        ".flag{background:#fde68a;border-radius:4px;padding:0 4px;font-size:11px}"
        f"</style><h1>Photo quality report</h1><pre>{html.escape(json.dumps(meta, indent=2))}</pre>{body}",
        encoding="utf-8",
    )
