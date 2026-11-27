# TaladRodScraping

Scrapes the newest used-car listings from taladrod.com, downloads every listing
photo, and scores each photo's quality on a 0–10 scale with an explanation and
issue flags.

## Setup

```bash
uv sync --extra score --extra dev   # scraping only: plain `uv sync`
```

The first `score` run downloads the pyiqa TOPIQ weights (~100 MB).

## Usage

```bash
uv run python -m taladrod scrape --limit 100      # -> output/listings.json, output/images/
uv run python -m taladrod score                   # -> output/data.json, quality_report.html
uv run python -m taladrod score --device mps      # Apple-silicon GPU
uv run python -m taladrod score --aesthetic       # blend in topiq_iaa at 25%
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
| `photo_quality` | `mean`, `min`, `max`, `n_scored` over the car's photos |
| `images[]` | one entry per photo (below) |

Per image:

| field | meaning |
| --- | --- |
| `local_path`, `source_url` | `local_path` is `null` and `error` is set if the download failed |
| `quality_score` | 0–10 final score |
| `technical_score`, `aesthetic_score` | 0–10 model scores (`aesthetic_score` is `null` unless `--aesthetic`) |
| `quality_flags` | `blurry`, `too_dark`, `too_bright`, `overexposed`, `crushed_shadows`, `low_contrast`, `low_resolution` |
| `quality_explanation` | one-sentence, human-readable reason |
| `quality_features` | OpenCV measurements behind the flags |
| `percentile_in_dataset` | share of images in this run with a lower score |

`output/quality_report.html` shows the top, middle and bottom images.

## How scoring works

- **Score:** pyiqa `topiq_nr`, a no-reference image-quality model trained on
  KonIQ-10k, mapped to 0–10. `--aesthetic` blends in `topiq_iaa` (AVA) at 25%.
- **Flags:** simple OpenCV measurements (Laplacian sharpness, brightness, clipping,
  contrast, resolution) with thresholds set from this dataset's percentiles. They
  explain the score and do not change it.
- **Explanation:** the score band (Good ≥ 7.5, Fair ≥ 6.0, otherwise Low) plus the
  flags that fired.

## Limitations

- **Watermarks and text on photos are not detected.** Some dealer photos carry a
  logo, phone number or LINE id, and some are full promo cards. The model does not
  penalise them: it was trained on natural photos, and crisp text can even raise its
  sharpness rating. OCR was prototyped (EasyOCR, Thai+English) and left out. About
  17% of photos (225 of 1,298) contain readable text, and most of it is real
  content: number plates, odometers, registration books and tax stickers. A
  contact/promo-pattern rule cut that to 14 photos, all correct on manual review,
  but there is no labelled set to measure what it misses, and the rule was tuned on
  the same photos. It also added a second ~100 MB model download and about 10 extra
  minutes of CPU time. Whether to penalise a sharp, well-lit photo for carrying a
  dealer logo is a platform policy decision, not image quality.
- **Possible extension:** if the goal becomes moderation, such as finding sellers
  who put phone numbers in photos to bypass the platform's contact system, OCR is
  worth adding as a separate check outside `quality_score`.

## Tests

```bash
uv run pytest            # fast unit + end-to-end tests (models faked)
uv run pytest -m slow    # loads the real TOPIQ model
```
