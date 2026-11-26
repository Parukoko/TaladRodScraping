from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("pyiqa")

import numpy as np  # noqa: E402

from taladrod.quality import TECH_METRIC, Scorer, to_0_10  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def scorer():
    return Scorer(device="cpu", aesthetic=False)


@pytest.fixture(scope="module")
def good_img():
    img = cv2.imread(str(FIXTURES / "good_car.jpg"))
    assert img is not None
    return img


def tech_score(scorer, img) -> float:
    return to_0_10(scorer.raw_scores(img)[TECH_METRIC], TECH_METRIC)


def test_blur_lowers_score(scorer, good_img):
    base = tech_score(scorer, good_img)
    blurred = tech_score(scorer, cv2.GaussianBlur(good_img, (0, 0), sigmaX=3))
    print(f"base={base:.2f} blurred={blurred:.2f}")
    assert blurred < base - 1.0


def test_darkening_lowers_score(scorer, good_img):
    base = tech_score(scorer, good_img)
    dark = tech_score(scorer, (good_img * 0.25).astype(np.uint8))
    print(f"base={base:.2f} dark={dark:.2f}")
    assert dark < base
