"""Compare model photo-quality scores with human ratings (Spearman rho).

Usage:
    python scripts/validate_quality.py [output/human_ratings.csv]

The CSV needs columns ``local_path,human_score``; paths must match ``images[].local_path``
in output/data.json (run ``python -m taladrod score`` first).
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

OUTPUT = Path(__file__).resolve().parents[1] / "output"
N_BOOT = 2000


def load(ratings_path: Path) -> tuple[list[dict], np.ndarray]:
    cars = json.loads((OUTPUT / "data.json").read_text(encoding="utf-8"))
    by_path = {
        i["local_path"]: i for c in cars for i in c["images"] if i.get("local_path")
    }
    rows, human = [], []
    with ratings_path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            img = by_path.get(r["local_path"])
            if img is None or img.get("quality_score") is None:
                print(f"skip (not scored): {r['local_path']}")
                continue
            rows.append(img)
            human.append(float(r["human_score"]))
    return rows, np.array(human)


def boot_ci(x: np.ndarray, y: np.ndarray, rng) -> tuple[float, float]:
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(x), len(x))
        if np.ptp(x[idx]) and np.ptp(y[idx]):
            vals.append(spearmanr(x[idx], y[idx])[0])
    return tuple(np.percentile(vals, [2.5, 97.5]))


def main() -> None:
    ratings = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT / "human_ratings.csv"
    rows, human = load(ratings)
    rng = np.random.default_rng(0)
    print(f"n = {len(rows)} rated images\n")

    feat = lambda k: np.array([r["quality_features"][k] for r in rows])
    candidates = {
        "quality_score (final)": np.array([r["quality_score"] for r in rows]),
        "technical_score (topiq_nr)": np.array([r["technical_score"] for r in rows]),
        "baseline: sharpness (Laplacian)": feat("sharpness_laplacian_var"),
        "baseline: brightness mean": feat("brightness_mean"),
        "baseline: contrast std": feat("contrast_std"),
    }
    has_aes = all(r.get("aesthetic_score") is not None for r in rows)
    if has_aes:
        candidates["aesthetic_score (topiq_iaa)"] = np.array(
            [r["aesthetic_score"] for r in rows]
        )
    print(f"{'signal':34s} {'rho':>6s} {'p':>8s}   95% bootstrap CI")
    for name, x in candidates.items():
        rho, p = spearmanr(x, human)
        lo, hi = boot_ci(x, human, rng)
        print(f"{name:34s} {rho:6.3f} {p:8.4f}   [{lo:.2f}, {hi:.2f}]")

    if has_aes:
        tech = candidates["technical_score (topiq_nr)"]
        aes = candidates["aesthetic_score (topiq_iaa)"]
        print("\ntechnical weight sweep (aesthetic = 1 - w):")
        for w in (1.0, 0.9, 0.75, 0.5, 0.25, 0.0):
            rho = spearmanr(w * tech + (1 - w) * aes, human)[0]
            print(f"  w={w:4.2f}  rho={rho:.3f}")
    else:
        print(
            "\n(aesthetic scores absent: rerun `score --aesthetic` for the weight sweep)"
        )

    overlay = np.array([bool(r.get("has_text_overlay")) for r in rows])
    if overlay.any():
        print(
            f"\ntext overlay: {overlay.sum()} rated images; mean human "
            f"{human[overlay].mean():.1f} vs {human[~overlay].mean():.1f} without"
        )

    q = candidates["quality_score (final)"]
    err = np.argsort(-np.abs(rankdata(q) - rankdata(human)))
    print("\nlargest rank disagreements (human vs model):")
    for i in err[:5]:
        r = rows[i]
        print(
            f"  {r['local_path']}: human {human[i]:.0f}, model {q[i]:.1f} "
            f"(tech {r['technical_score']}, aes {r['aesthetic_score']}) {r['quality_flags']}"
        )


if __name__ == "__main__":
    main()
