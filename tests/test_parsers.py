import json
from pathlib import Path

from taladrod.config import CAR_TYPES, PRIMARY_ORDER
from taladrod.parsers import parse_detail_page, parse_listing_page, parse_make_table

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_listing_count_and_unique():
    cars = parse_listing_page(load("schc_new.html"))
    assert len(cars) > 100
    assert len({c["cid"] for c in cars}) == len(cars)


def test_listing_types():
    for c in parse_listing_page(load("schc_new.html")):
        assert isinstance(c["year"], int) and 1950 < c["year"] < 2030
        assert isinstance(c["price"], int) and c["price"] > 0
        assert c["make_id"].isdigit()
        assert c["model"]
        assert c["source_url"].endswith(f"cid={c['cid']}")


def test_listing_known_car():
    first = parse_listing_page(load("schc_new.html"))[0]
    assert first["cid"] == "2934835"
    assert first["make_id"] == "10"
    assert first["model"] == "EVEREST"
    assert first["year"] == 2025


def test_make_table():
    makes = parse_make_table(load("mmt.js"))
    assert makes["46"] == "KIA"
    assert makes["33"] == "MITSUBISHI"
    assert makes["10"] == "FORD"
    assert "0" not in makes


def test_detail_mileage():
    d = parse_detail_page(load("cardet_2934807.html"))
    assert d["mileage_km"] == 280000


def test_detail_images_only_this_car():
    urls = parse_detail_page(load("cardet_2934807.html"))["image_urls"]
    assert len(urls) == 4
    assert all("/014/108/59_" in u for u in urls)
    assert all("T3" not in u and "?" not in u for u in urls)
    assert urls[0].endswith("_1.jpg") and urls[-1].endswith("_4.jpg")


def test_detail_no_mileage():
    html = '<meta property="og:image" content="https://imgc2.taladrod.com/c/cidx/014/108/59_1.jpg" />'
    assert parse_detail_page(html)["mileage_km"] is None
    assert len(parse_detail_page(html)["image_urls"]) == 1


def test_primary_order_matches_types():
    assert set(PRIMARY_ORDER) == set(CAR_TYPES.values())


def test_listing_skips_malformed_car():
    good = {
        "type": "car",
        "cid": "1",
        "mk": "10",
        "model": "X",
        "namemmt": "X",
        "yr4": "2020",
        "prc": "1,000",
    }
    cars = [
        good,
        {**good, "cid": "2", "prc": ""},
        {**good, "cid": "3", "yr4": None},
        {k: v for k, v in good.items() if k != "cid"},
        {**good, "cid": "4"},
    ]
    html = f"<script>var SchDataJSON={json.dumps({'cars': cars})};</script>"
    parsed = parse_listing_page(html)
    assert [c["cid"] for c in parsed] == ["1", "4"]
    assert parsed[0]["price"] == 1000
