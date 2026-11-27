import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from taladrod import quality
from taladrod.quality import combine, explain, flags_for, image_features, to_0_10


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


def test_score_listings_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(quality, "Scorer", _FakeScorer)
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
    monkeypatch.setattr(quality, "Scorer", lambda **_: pytest.fail("cache miss"))
    quality.score_listings(tmp_path)
