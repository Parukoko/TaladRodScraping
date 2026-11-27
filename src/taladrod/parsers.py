import json
import logging
import re

from .config import DETAIL_URL

_MK_RE = re.compile(r"MK\s*=\s*'([^']*)'")
_MILEAGE_RE = re.compile(r"เลขไมล์\s*([\d,]+)\s*กม")
_OG_IMAGE_RE = re.compile(
    r'property="og:image"\s+content="https://imgc2\.taladrod\.com/c/cidx/(\d{3}/\d{3}/\d{2})_1\.jpg"'
)
IMG_BASE = "https://imgc2.taladrod.com/c/cidx"

logger = logging.getLogger(__name__)


def _extract_sch_data(html: str) -> dict:
    marker = "SchDataJSON="
    start = html.find(marker)
    if start == -1:
        raise ValueError("SchDataJSON not found")
    start += len(marker)
    obj, _end = json.JSONDecoder().raw_decode(html, start)
    return obj


def parse_listing_page(html: str) -> list[dict]:
    data = _extract_sch_data(html)
    seen: set[str] = set()
    cars = data.get("cars", [])
    if not isinstance(cars, list):
        logger.warning("Expected 'cars' to be a list, got %s", type(cars).__name__)
        return []
    parsed_cars = []
    for car in cars:
        if not isinstance(car, dict):
            logger.debug("Skipping non-dict car entry: %s", car)
            continue
        if car.get("type") != "car":
            logger.debug("Skipping non-car entry: %s", car)
            continue
        cid = car.get("cid")
        if not cid:
            logger.warning("Skipping car entry without cid: %s", car)
            continue
        if cid in seen:
            logger.debug("Duplicate car ID found: %s", cid)
            continue
        try:
            parsed = {
                "cid": cid,
                "make_id": car["mk"],
                "model": car["model"],
                "name": car["namemmt"],
                "year": int(car["yr4"]),
                "price": int(str(car["prc"]).replace(",", "")),
                "source_url": f"{DETAIL_URL}?cid={cid}",
            }
        except (KeyError, TypeError, ValueError) as e:
            # one malformed entry (e.g. empty price) must not drop the whole page
            logger.warning("Skipping malformed car cid=%s: %r", cid, e)
            continue
        seen.add(cid)
        parsed_cars.append(parsed)
    logger.info("Parsed %d cars from listing page", len(parsed_cars))
    return parsed_cars


def parse_make_table(js: str) -> dict[str, str]:
    m = _MK_RE.search(js)
    if not m:
        raise ValueError("MK table not found")
    parts = m.group(1).split(",")
    table: dict[str, str] = {}
    for make_id, name in zip(parts[0::2], parts[1::2]):
        name = name.strip()
        if make_id == "0" or not name:
            continue
        table[make_id] = name
    return table


def _parse_mileage(html: str) -> int | None:
    m = _MILEAGE_RE.search(html)
    return int(m.group(1).replace(",", "")) if m else None


def _parse_image_urls(html: str) -> list[str]:
    og = _OG_IMAGE_RE.search(html)
    if not og:
        logger.warning("og:image not found")
        return []
    prefix = og.group(1)  # "014/108/59"
    pat = re.compile(
        rf"https://imgc2\.taladrod\.com/c/cidx/{re.escape(prefix)}_(\d+)\.jpg"
    )
    numbers = sorted({int(n) for n in pat.findall(html)})
    return [f"{IMG_BASE}/{prefix}_{n}.jpg" for n in numbers]


def parse_detail_page(html: str) -> dict:
    return {
        "mileage_km": _parse_mileage(html),
        "image_urls": _parse_image_urls(html),
    }
