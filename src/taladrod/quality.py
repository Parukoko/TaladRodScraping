from __future__ import annotations

import html
import json
import logging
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

QUALITY_KEYS = (
    "technical_score",
    "aesthetic_score",
    "quality_raw",
    "quality_features",
    "quality_flags",
    "quality_explanation",
    "percentile_in_dataset",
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
    return flags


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
}


def explain(score: float, flags: list[str], features: dict) -> str:
    band = "Good" if score >= 6.5 else "Fair" if score >= 4.5 else "Low"
    if not flags:
        if band == "Good":
            return "Good score: no exposure, sharpness or resolution issues detected."
        return (
            f"{band} score from the model; no simple pixel-level issue found "
            "(may be noise, compression or composition)."
        )
    issues = ", ".join(_FLAG_TEXT[f](features) for f in flags)
    if band == "Good":
        return f"Good score; minor notes: {issues}."
    return f"{band} score, likely due to: {issues}."


class Scorer:
    # torch/pyiqa are imported lazily: they are heavy, and the rest of this module
    # (features, flags, cached rescoring, tests) works without them.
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
    for img in tqdm(entries, desc="Scoring images", unit="img"):
        path = output_dir / img["local_path"]
        if not path.exists():
            _mark_unscored(img, "file missing")
            continue
        key = _cache_key(path, aesthetic)
        if key not in cache:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                _mark_unscored(img, "file unreadable")
                continue
            if scorer is None:
                scorer = Scorer(device=device, aesthetic=aesthetic)
            cache[key] = {
                "raw": scorer.raw_scores(bgr),
                "features": image_features(bgr),
            }
        img["_cached"] = cache[key]

    scored = [img for img in entries if "_cached" in img]

    for img in scored:
        c = img.pop("_cached")
        raw, feats = c["raw"], c["features"]
        tech = to_0_10(raw[TECH_METRIC], TECH_METRIC)
        aes = to_0_10(raw[AES_METRIC], AES_METRIC) if AES_METRIC in raw else None
        score = combine(tech, aes)
        flags = flags_for(feats)
        img.update(
            quality_score=score,
            technical_score=round(tech, 1),
            aesthetic_score=round(aes, 1) if aes is not None else None,
            quality_raw={k: round(v, 4) for k, v in raw.items()},
            quality_features=feats,
            quality_flags=flags,
            quality_explanation=explain(score, flags, feats),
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
        "n_images_scored": len(scored),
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
