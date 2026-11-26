import json
import logging

import requests
from tqdm import tqdm

from taladrod.config import (
    CAR_TYPES,
    DEFAULT_LIMIT,
    LIST_URL,
    MMT_URL,
    OUTPUT_DIR,
    PRIMARY_ORDER,
)
from taladrod.http import download, fetch, make_session
from taladrod.parsers import parse_detail_page, parse_listing_page, parse_make_table

logger = logging.getLogger(__name__)


def scrape(limit: int = DEFAULT_LIMIT) -> list[dict]:
    session = make_session()

    makes = parse_make_table(fetch(session, MMT_URL))

    cars = parse_listing_page(fetch(session, LIST_URL))
    if len(cars) < limit:
        logger.warning("Only %d cars available (limit %d)", len(cars), limit)
    cars = cars[:limit]

    for car in cars:
        car["make"] = makes.get(car["make_id"])
        if car["make"] is None:
            logger.warning("Unknown make_id=%s cid=%s", car["make_id"], car["cid"])

    failed: list[str] = []
    for car in tqdm(cars, desc="Fetching details", unit="car"):
        try:
            car.update(parse_detail_page(fetch(session, car["source_url"])))
        except Exception:
            logger.exception("Failed cid=%s", car["cid"])
            failed.append(car["cid"])
            car.setdefault("mileage_km", None)
            car.setdefault("image_urls", [])

    assign_categories(session, cars)
    download_images(session, cars)
    _quality_check(cars)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "listings.json"
    out.write_text(json.dumps(cars, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote %d cars to %s (%d failed)", len(cars), out, len(failed))
    return cars


def download_images(session, cars: list[dict]) -> None:
    images_dir = OUTPUT_DIR / "images"
    ok = failed = 0

    for car in tqdm(cars, desc="Downloading images", unit="car"):
        images = []
        for i, url in enumerate(car.pop("image_urls", []), start=1):
            filename = f"{car['cid']}_{i:02d}.jpg"
            entry = {
                "local_path": f"images/{filename}",
                "source_url": url,
                "quality_score": None,
            }
            try:
                download(session, url, images_dir / filename)
                ok += 1
            except (requests.RequestException, ValueError, OSError) as e:
                logger.warning("Image failed cid=%s %s: %s", car["cid"], url, e)
                entry["local_path"] = None
                entry["error"] = str(e)
                failed += 1
            images.append(entry)
        car["images"] = images

    logger.info("Images: %d ok, %d failed", ok, failed)


def assign_categories(session, cars: list[dict]) -> None:
    members: dict[str, set[str]] = {}
    for type_id, name in CAR_TYPES.items():
        html = fetch(session, f"{LIST_URL}+ty:{type_id}")
        members[name] = {c["cid"] for c in parse_listing_page(html)}
        logger.info("Type %s: %d cars", name, len(members[name]))

    for car in cars:
        cats = [name for name in PRIMARY_ORDER if car["cid"] in members[name]]
        car["categories"] = cats
        car["category"] = cats[0] if cats else None
        if not cats:
            logger.warning("No category cid=%s %s", car["cid"], car["model"])


def _quality_check(cars: list[dict]) -> None:
    no_images = sum(1 for c in cars if not c.get("images"))
    no_mileage = sum(1 for c in cars if c.get("mileage_km") is None)
    no_category = sum(1 for c in cars if c.get("category") is None)
    logger.info(
        "Quality check: %d cars | no images %d | no mileage %d | no category %d",
        len(cars),
        no_images,
        no_mileage,
        no_category,
    )
    if no_images > len(cars) * 0.1:
        logger.error(
            "More than 10%% of cars have no images; site may be throttling. "
            "Delete short files in .cache/html and rerun."
        )
