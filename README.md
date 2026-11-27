# TaladRodScraping

Scrapes the newest used-car listings from taladrod.com, downloads every listing
photo, and scores each photo's quality on a 0–10 scale with an explanation and
issue flags.

## Setup

```bash
uv sync --extra score --extra dev   # scraping only: plain `uv sync`
```

The first `score` run downloads model weights: pyiqa TOPIQ (~100 MB) and EasyOCR
Thai+English (~100 MB, into `~/.EasyOCR/model`).

## Usage

```bash
uv run python -m taladrod scrape --limit 100      # -> output/listings.json, output/images/
uv run python -m taladrod score                   # -> output/data.json, quality_report.html
uv run python -m taladrod score --device mps      # Apple-silicon GPU
uv run python -m taladrod score --aesthetic       # blend in topiq_iaa at 25%
uv run python -m taladrod score --no-ocr          # skip dealer text-overlay detection
uv run python -m taladrod score --overlay-penalty 0   # flag overlays without lowering the score
uv run python scripts/validate_quality.py         # Spearman vs output/human_ratings.csv
```

HTML pages are cached in `.cache/html/` and model outputs in
`output/quality_cache.json`, so reruns are fast. Delete a cache to force a refresh.

## Output

`output/data.json` is `listings.json` plus scores. Per car:

| field | meaning |
| --- | --- |
| `cid`, `make`, `model`, `name`, `year`, `price`, `mileage_km`, `source_url` | listing data |
| `category`, `categories` | taladrod car types; `category` is the first match in `PRIMARY_ORDER` |
| `photo_quality` | `mean`, `min`, `max`, `n_scored`, `n_text_overlay` over the car's photos |
| `images[]` | one entry per photo (below) |

Per image:

| field | meaning |
| --- | --- |
| `local_path`, `source_url` | `local_path` is `null` and `error` is set if the download failed |
| `quality_score` | 0–10 final score (model score minus the text-overlay penalty) |
| `technical_score`, `aesthetic_score` | 0–10 model scores (`aesthetic_score` is `null` unless `--aesthetic`) |
| `quality_flags` | `blurry`, `too_dark`, `too_bright`, `overexposed`, `crushed_shadows`, `low_contrast`, `low_resolution`, `text_overlay` |
| `quality_explanation` | one-sentence, human-readable reason |
| `quality_features` | OpenCV measurements behind the flags |
| `has_text_overlay` | dealer watermark / phone / LINE id / promo card found by OCR (`null` with `--no-ocr`) |
| `overlay_text` | OCR text of a flagged image, for review |
| `percentile_in_dataset` | share of images in this run with a lower score |

`output/quality_report.html` shows the top, middle and bottom images and every
image flagged for a text overlay.

## How scoring works

- **Score:** pyiqa `topiq_nr`, a no-reference image-quality model trained on
  KonIQ-10k, mapped to 0–10. `--aesthetic` blends in `topiq_iaa` (AVA) at 25%.
- **Flags:** simple OpenCV measurements (Laplacian sharpness, brightness, clipping,
  contrast, resolution) with thresholds set from this dataset's percentiles. They
  explain the score and do not change it.
- **Text overlay:** IQA models give clean dealer ad cards and watermarked photos
  high scores, so EasyOCR (Thai+English) reads each photo. Detected text alone does
  not set the flag, because odometers, number plates, registration books and tax
  stickers are normal listing content. The flag is set only by confident text
  (conf ≥ 0.5) that contains a phone number, a contact or promo pattern (`@id`,
  `line`, `www`, `โทร`, `สาขา`, `สแกน`, …), or a dealer-style name in the top or
  bottom 15% of the frame. A flagged photo loses 2.0 points (`--overlay-penalty`),
  and its explanation states the deduction.

## Tests

```bash
uv run pytest            # fast unit + end-to-end tests (models faked)
uv run pytest -m slow    # loads the real TOPIQ and EasyOCR models
```
