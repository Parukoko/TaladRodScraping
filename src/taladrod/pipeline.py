import json
import logging

from tqdm import tqdm

from taladrod.config import DEFAULT_LIMIT, LIST_URL, MMT_URL, OUTPUT_DIR, CAR_TYPES, PRIMARY_ORDER
from taladrod.http import fetch, make_session, download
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
            except Exception as e:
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