"""Tests of the parts of kaggle/tribe-predict/predict.py that need no GPU."""

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("predict", REPO / "kaggle/tribe-predict/predict.py")
predict = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(predict)


def test_film_list_is_the_labelled_films_from_short_to_long():
    films = json.loads((REPO / "results/labels.meta.json").read_text())["per_film"]
    assert predict.FILMS == [(name, film["seconds"]) for name, film in films.items()]


def test_two_workers_never_get_the_same_film(tmp_path):
    films = [("a", 10), ("b", 20), ("c", 30)]
    got = [predict.claim(films, tmp_path, lambda s: True) for _ in range(4)]
    assert got == [("a", 10), ("b", 20), ("c", 30), None]


def test_claim_stops_at_the_first_film_that_does_not_fit(tmp_path):
    films = [("a", 10), ("b", 200), ("c", 20)]
    assert predict.claim(films, tmp_path, lambda s: s < 100) == ("a", 10)
    assert predict.claim(films, tmp_path, lambda s: s < 100) is None
    assert predict.claim(films, tmp_path, lambda s: True) == ("b", 200)


def test_fits_uses_the_measured_speed_with_a_margin():
    assert predict.fits(100, rate=10, left_s=1200)
    assert not predict.fits(100, rate=10, left_s=1050)


def test_half_precision_gate():
    full = np.random.default_rng(0).normal(size=(4, 64)).astype(np.float32)
    assert predict.relative_error(full, full) == 0
    assert predict.precision_ok(full, full * 1.001)
    assert not predict.precision_ok(full, full * 1.1)
    bad = full.copy()
    bad[0, 0] = np.nan
    assert not predict.precision_ok(full, bad)


def test_kernel_is_private():
    meta = json.loads((REPO / "kaggle/tribe-predict/kernel-metadata.json").read_text())
    assert meta["is_private"] is True
