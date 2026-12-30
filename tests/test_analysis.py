import math

import numpy as np
import pyarrow as pa
import pytest

from tribe_ads import analysis
from tribe_ads.analysis import Film


def brute_auc(score, label):
    pos, neg = score[label], score[~label]
    return np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])


def film(score, label, keep=None):
    label = np.asarray(label, bool)
    keep = np.ones(len(label), bool) if keep is None else np.asarray(keep, bool)
    return Film(np.asarray(score, float), label, keep)


def blocks(rng, n, block=10):
    """Labels in blocks, as faces and speech are in film."""
    return np.repeat(rng.random(n // block) < 0.5, block)


def test_auc_equals_the_pair_count_with_ties():
    rng = np.random.default_rng(0)
    score, label = rng.integers(0, 5, 60).astype(float), rng.random(60) < 0.3
    assert analysis.auc(score, label) == pytest.approx(brute_auc(score, label))


def test_auc_of_two_normal_groups_is_the_known_value():
    rng = np.random.default_rng(1)
    label = rng.random(40_000) < 0.4
    known = 0.5 * (1 + math.erf(1.0 / 2))  # d' = 1: Phi(1 / sqrt(2)) = 0.760
    assert analysis.auc(rng.normal(size=40_000) + label, label) == pytest.approx(known, abs=0.01)


def test_auc_needs_both_classes():
    assert math.isnan(analysis.auc(np.arange(3.0), np.zeros(3, bool)))


def test_film_auc_ignores_a_baseline_difference_between_films():
    # In each film the score has no relation to the label, but film b has more faces and a
    # higher baseline. A pooled AUC would be high.
    a = film([0, 1, 0, 1, 0, 1], [1, 1, 0, 0, 0, 0])
    b = film([10, 11, 10, 11, 10, 11], [1, 1, 1, 1, 0, 0])
    assert analysis.film_auc([a, b]) == pytest.approx(0.5)
    assert analysis.pooled_auc([a, b]) == pytest.approx(24 / 36)


def test_film_auc_weights_and_skips_a_film_with_one_class():
    a = film([0, 1], [0, 1])  # AUC 1, weight 1 * 1 / 2
    b = film([1, 1, 0, 0], [0, 0, 1, 1])  # AUC 0, weight 2 * 2 / 4
    one_class = film([5, 6], [1, 1])
    assert analysis.film_auc([a, b, one_class]) == pytest.approx(0.5 / 1.5)


def test_keep_removes_seconds():
    assert analysis.film_auc([film([0, 1, 9], [0, 1, 0], [1, 1, 0])]) == 1.0


def test_shift_null_is_centred_and_a_true_effect_is_outside_it():
    rng = np.random.default_rng(2)
    labels = [blocks(rng, 200) for _ in range(12)]
    effect = [film(rng.normal(size=200) + 1.5 * x, x) for x in labels]
    null = analysis.shift_null(effect, 200, np.random.default_rng(3))
    assert null.mean() == pytest.approx(0.5, abs=0.02)
    assert analysis.film_auc(effect) > null.max()
    assert analysis.p_value(analysis.film_auc(effect), null) == pytest.approx(1 / 201)


def test_shift_null_never_uses_a_small_shift():
    # A score that equals the label gives 1.0 at shift 0; a small shift would stay near 1.
    label = np.zeros(100, bool)
    label[40:60] = True
    null = analysis.shift_null([film(label, label)], 200, np.random.default_rng(4))
    allowed = {
        round(analysis.auc(np.roll(label.astype(float), k), label), 9)
        for k in range(analysis.MIN_SHIFT, 100 - analysis.MIN_SHIFT + 1)
    }
    assert {round(x, 9) for x in null} <= allowed


def test_bootstrap_interval_holds_the_estimate_and_needs_two_films():
    rng = np.random.default_rng(5)
    films = [film(rng.normal(size=100) + x, x) for x in (blocks(rng, 100) for _ in range(15))]
    low, high = analysis.bootstrap_interval(films, 300, np.random.default_rng(6))
    assert 0.5 < low < analysis.film_auc(films) < high < 1
    assert analysis.bootstrap_interval(films[:1], 300, np.random.default_rng(6)) is None


def tables():
    rng = np.random.default_rng(7)
    rows, preds = [], []
    for name in "abcdef":
        face, speech = blocks(rng, 100), blocks(rng, 100)
        for s in range(100):
            rows.append({"film": name, "second": s, "face": bool(face[s]),
                         "speech": bool(speech[s]), "speech_sure": s % 5 != 0})
            if s != 50:  # a second with no prediction
                preds.append({"film": name, "second": s,
                              "face": 2.0 * face[s] + rng.normal(),
                              "speech": 2.0 * speech[s] + rng.normal(),
                              "visual_control": rng.normal(), "auditory_control": rng.normal()})
    return pa.Table.from_pylist(preds), pa.Table.from_pylist(rows)


def test_analyse_finds_the_planted_effects_only():
    series, labels = tables()
    report = analysis.analyse(series, labels, shifts=100, boots=100)
    tests = {(t["region"], t["label"]): t for t in report["tests"]}
    assert len(tests) == 8
    for region in ("face", "speech"):
        hit = tests[region, region]
        assert hit["primary"] and hit["meets_target"] and hit["auc"] > 0.85
    assert not tests["visual_control", "face"]["primary"]
    assert abs(tests["visual_control", "face"]["auc"] - 0.5) < 0.1
    assert tests["face", "face"]["seconds"] == 6 * 99
    assert tests["speech", "speech"]["seconds"] == 6 * 80  # speech_sure only (not second 50)
    assert report == analysis.analyse(series, labels, shifts=100, boots=100)


def test_analyse_rejects_a_prediction_without_a_label():
    series, labels = tables()
    with pytest.raises(ValueError, match="no label"):
        analysis.analyse(series, labels.slice(1), shifts=10, boots=10)
