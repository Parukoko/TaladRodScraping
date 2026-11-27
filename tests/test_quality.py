import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from taladrod import quality
from taladrod.quality import (
    combine,
    explain,
    flags_for,
    image_features,
    text_overlay_reasons,
    to_0_10,
)


def _textured(h=600, w=800, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, size=(h // 20, w // 20, 3), dtype=np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.putText(
        img, "TALADROD", (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 8
    )
    return img


def test_to_0_10_fixed_scales():
    assert to_0_10(0.69, "topiq_nr") == pytest.approx(6.9)
    assert to_0_10(1.0, "topiq_iaa") == 0
    assert to_0_10(10.0, "topiq_iaa") == 10
    assert to_0_10(55, "musiq") == pytest.approx(5.5)
    assert to_0_10(1.3, "topiq_nr") == 10  # clipped
    with pytest.raises(ValueError):
        to_0_10(0.5, "brisque")


def test_combine_weights():
    assert combine(8.0, 4.0) == 7.0
    assert combine(6.94, None) == 6.9


def test_blur_lowers_sharpness():
    img = _textured()
    blurred = cv2.GaussianBlur(img, (0, 0), 5)
    assert (
        image_features(blurred)["sharpness_laplacian_var"]
        < image_features(img)["sharpness_laplacian_var"] / 5
    )


def test_darkening_lowers_brightness_and_sets_flag():
    img = _textured()
    dark = (img * 0.25).astype(np.uint8)
    f = image_features(dark)
    assert f["brightness_mean"] < image_features(img)["brightness_mean"]
    assert "too_dark" in flags_for(f)


def test_features_measured_at_fixed_size_but_report_original_dims():
    img = _textured(1200, 1600)
    f = image_features(img)
    assert (f["width"], f["height"]) == (1600, 1200)
    small = cv2.resize(img, (1024, 768), interpolation=cv2.INTER_AREA)
    assert f["sharpness_laplacian_var"] == pytest.approx(
        image_features(small)["sharpness_laplacian_var"], rel=0.01
    )


CLEAN = {
    "width": 600,
    "height": 450,
    "sharpness_laplacian_var": 1200.0,
    "brightness_mean": 110.0,
    "contrast_std": 65.0,
    "pct_underexposed": 0.05,
    "pct_overexposed": 0.01,
}


def test_clean_features_have_no_flags():
    assert flags_for(CLEAN) == []


@pytest.mark.parametrize(
    "override, flag",
    [
        ({"sharpness_laplacian_var": 599.0}, "blurry"),
        ({"brightness_mean": 49.0}, "too_dark"),
        ({"brightness_mean": 201.0}, "too_bright"),
        ({"pct_overexposed": 0.11}, "overexposed"),
        ({"pct_underexposed": 0.31}, "crushed_shadows"),
        ({"contrast_std": 29.0}, "low_contrast"),
        ({"width": 500, "height": 375}, "low_resolution"),
    ],
)
def test_each_flag_threshold(override, flag):
    assert flags_for({**CLEAN, **override}) == [flag]


def test_flags_keep_fixed_order():
    f = {
        **CLEAN,
        "sharpness_laplacian_var": 20.0,
        "pct_overexposed": 0.15,
        "width": 500,
        "height": 375,
    }
    assert flags_for(f) == ["blurry", "overexposed", "low_resolution"]


def test_explanation_variants():
    f = {
        **CLEAN,
        "sharpness_laplacian_var": 20.0,
        "pct_overexposed": 0.15,
        "width": 500,
        "height": 375,
    }
    flags = flags_for(f)

    low = explain(3.9, flags, f)
    assert low.startswith("Low score, likely due to:")
    assert "500x375" in low and "15% blown" in low and "20 < 600" in low

    assert explain(6.5, flags, f).startswith("Fair score, likely due to:")
    assert explain(8.0, flags, f).startswith("Good score; minor notes:")
    assert explain(8.0, [], f).startswith("Good score: no")
    assert "may be noise, compression or composition" in explain(3.9, [], f)
    assert explain(6.5, [], f).startswith("Fair score from the model")


class _FakeScorer:
    def __init__(self, **_):
        pass

    def raw_scores(self, img):
        # brighter image -> higher fake model score, so ranking is deterministic
        m = float(img.mean()) / 255
        return {"topiq_nr": m, "topiq_iaa": 1 + 9 * m}


class _FakeDetector:
    def __init__(self, **_):
        pass

    def boxes(self, img):
        # bright image (car 1) carries a dealer phone watermark
        if img.mean() > 80:
            return [[0.9, 0.0, 0.02, 0.3, 0.08, "084-899-9999"]]
        return [[0.95, 0.4, 0.7, 0.6, 0.76, "1กข 1234"]]  # number plate


def test_score_listings_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(quality, "Scorer", _FakeScorer)
    monkeypatch.setattr(quality, "TextDetector", _FakeDetector)
    (tmp_path / "images").mkdir()
    cars = []
    for cid, factor in [("1", 1.0), ("2", 0.3)]:
        cv2.imwrite(
            str(tmp_path / "images" / f"{cid}_01.jpg"),
            (_textured() * factor).astype(np.uint8),
        )
        cars.append(
            {
                "cid": cid,
                "images": [
                    {
                        "local_path": f"images/{cid}_01.jpg",
                        "source_url": "x",
                        "quality_score": None,
                    },
                    {
                        "local_path": None,
                        "source_url": "y",
                        "quality_score": None,
                        "error": "404",
                    },
                ],
            }
        )
    (tmp_path / "listings.json").write_text(json.dumps(cars))
    out = quality.score_listings(tmp_path)
    good, bad = out[0]["images"][0], out[1]["images"][0]
    data = json.loads((tmp_path / "data.json").read_text())
    assert data[0]["images"][0]["quality_score"] == good["quality_score"]
    assert good["quality_score"] > bad["quality_score"]
    assert "too_dark" in bad["quality_flags"]
    assert out[0]["images"][1]["quality_score"] is None  # failed download untouched
    assert out[0]["photo_quality"]["n_scored"] == 1
    assert (tmp_path / "quality_report.html").exists()
    listings = json.loads((tmp_path / "listings.json").read_text())
    assert listings[0]["images"][0]["quality_score"] is None
    assert good["has_text_overlay"] is True
    assert good["quality_flags"][-1] == "text_overlay"
    assert good["overlay_text"] == ["084-899-9999"]
    assert (
        "dealer text overlay (phone) lowered it by 2.0" in good["quality_explanation"]
    )
    assert good["quality_score"] == round(good["technical_score"] - 2.0, 1)
    assert bad["quality_score"] == bad["technical_score"]  # plate text: no penalty
    assert bad["has_text_overlay"] is False and bad["overlay_text"] == []
    assert out[0]["photo_quality"]["n_text_overlay"] == 1
    monkeypatch.setattr(quality, "Scorer", lambda **_: pytest.fail("cache miss"))
    monkeypatch.setattr(quality, "TextDetector", lambda **_: pytest.fail("ocr miss"))
    quality.score_listings(tmp_path)
    no_ocr = quality.score_listings(tmp_path, ocr=False)[0]["images"][0]
    assert no_ocr["has_text_overlay"] is None
    assert "text_overlay" not in no_ocr["quality_flags"]
    assert no_ocr["quality_score"] == no_ocr["technical_score"]
    flag_only = quality.score_listings(tmp_path, overlay_penalty=0)[0]["images"][0]
    assert flag_only["has_text_overlay"] is True
    assert flag_only["quality_score"] == flag_only["technical_score"]
    assert "; also dealer text overlay (phone)." in flag_only["quality_explanation"]


def test_adding_ocr_reuses_iqa_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(quality, "Scorer", _FakeScorer)
    (tmp_path / "images").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "1_01.jpg"), _textured())
    cars = [{"cid": "1", "images": [{"local_path": "images/1_01.jpg"}]}]
    (tmp_path / "listings.json").write_text(json.dumps(cars))
    quality.score_listings(tmp_path, ocr=False)
    monkeypatch.setattr(quality, "Scorer", lambda **_: pytest.fail("IQA re-run"))
    monkeypatch.setattr(quality, "TextDetector", _FakeDetector)
    img = quality.score_listings(tmp_path)[0]["images"][0]
    assert img["has_text_overlay"] is True


def _box(text, conf=0.9, y0=0.4, y1=0.45):
    return [conf, 0.1, y0, 0.5, y1, text]


@pytest.mark.parametrize(
    "boxes, expected",
    [
        ([_box("081-239-9999")], ["phone"]),
        ([_box("0812399999")], ["phone"]),
        ([_box(" @bigcar")], ["contact"]),
        ([_box("add line")], ["contact"]),
        ([_box("สาขาบางแค)")], ["contact"]),
        ([_box("zupercars", y0=0.02, y1=0.08)], ["dealer_name"]),
        ([_box("bbsmart car", y0=0.9, y1=0.97)], ["dealer_name"]),
        # in-scene text that is part of a normal listing photo
        ([_box("zupercars")], []),  # dealer word mid-frame (e.g. showroom sign)
        ([_box("ณศ 8100"), _box("กรุงเทพมหานคร")], []),  # number plate
        ([_box("120"), _box("140 160"), _box("031343km")], []),  # odometer
        ([_box("'03112304")], []),  # tax sticker serial, no separator
        ([_box("รายการจดทะเบียน", y0=0.0, y1=0.05)], []),  # registration book
        ([_box("081-239-9999", conf=0.3)], []),  # low confidence
    ],
)
def test_text_overlay_reasons(boxes, expected):
    assert text_overlay_reasons(boxes) == expected


def test_text_overlay_flag_and_explanation():
    f = {**CLEAN, "text_overlay": ["contact", "phone"]}
    assert flags_for(f) == ["text_overlay"]
    # model said 8.1 (Good); the overlay penalty, not a pixel issue, made it 6.1
    assert explain(6.1, ["text_overlay"], f, penalty=2.0) == (
        "Good score: no exposure, sharpness or resolution issues detected; "
        "dealer text overlay (contact, phone) lowered it by 2.0 to 6.1."
    )
    low = explain(
        4.5, ["blurry", "text_overlay"], {**f, "sharpness_laplacian_var": 20.0}, 2.0
    )
    assert low.startswith("Fair score, likely due to: soft focus")
    assert "likely due to: dealer" not in low
    assert explain(7.0, ["text_overlay"], f).endswith(
        "; also dealer text overlay (contact, phone)."
    )
    assert flags_for({**CLEAN, "text_overlay": []}) == []
