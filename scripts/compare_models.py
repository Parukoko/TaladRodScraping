"""Compare pyiqa models against the 40 hand-rated images (Spearman rho)."""
import csv
from pathlib import Path

import pyiqa
from scipy.stats import spearmanr

OUT = Path("output")
MODELS = ["topiq_nr", "musiq", "clipiqa+", "liqe", "hyperiqa", "nima"]

rows = [r for r in csv.DictReader(open(OUT / "human_ratings.csv")) if r["human_score"]]
human = [float(r["human_score"]) for r in rows]
print(f"{len(rows)} rated images\n")

for name in MODELS:
    try:
        metric = pyiqa.create_metric(name, device="cpu")
    except Exception as e: 
        print(f"{name:10s} SKIPPED ({type(e).__name__}: {e})")
        continue
    scores = [metric(str(OUT / r["local_path"])).item() for r in rows]
    if metric.lower_better:
        scores = [-s for s in scores]
    rho = spearmanr(human, scores).statistic
    print(f"{name:10s} rho = {rho:5.2f}")