import numpy as np
import pyarrow as pa
import pytest

from tribe_ads import ablations
from tribe_ads.analysis import Film, film_auc
from tribe_ads.roi import ROIS


def film(score, label, keep=None):
    label = np.asarray(label, bool)
    keep = np.ones(len(label), bool) if keep is None else np.asarray(keep, bool)
    return Film(np.asarray(score, float), label, keep)


def planted(rng, n_films, effect, n=120):
    labels = [np.repeat(rng.random(n // 10) < 0.5, 10) for _ in range(n_films)]
    return [film(rng.normal(size=n) + effect * x, x) for x in labels]


def test_lagged_finds_the_delay_of_a_late_response():
    rng = np.random.default_rng(0)
    label = np.repeat(rng.random(40) < 0.5, 5)
    late = film(np.roll(label.astype(float), 2), label)  # the response is 2 s late
    values = {k: film_auc([ablations.lagged(late, k)]) for k in range(-5, 6)}
    assert values[2] == 1.0
    assert max(values, key=values.get) == 2


def test_lagged_uses_the_same_label_seconds_for_each_lag():
    f = film(np.arange(30), np.arange(30) % 3 == 0, np.arange(30) % 4 != 0)
    for k in (-5, 0, 5):
        moved = ablations.lagged(f, k)
        assert moved.label.tolist() == f.label[5:25].tolist()
        assert moved.keep.tolist() == f.keep[5:25].tolist()
        assert moved.score.tolist() == list(range(5 + k, 25 + k))


def test_lagged_rejects_a_lag_over_the_maximum():
    with pytest.raises(ValueError, match="lag"):
        ablations.lagged(film(np.arange(30), np.arange(30) > 9), 6)


def test_restrict_keeps_only_the_seconds_of_both_masks():
    f = film([1, 2, 3], [0, 1, 1], [1, 1, 0])
    assert ablations.restrict([f], [np.array([0, 1, 1], bool)])[0].keep.tolist() == [0, 1, 0]


def test_paired_difference_is_zero_for_equal_responses_and_positive_for_a_better_one():
    rng = np.random.default_rng(1)
    good = planted(rng, 15, 2.0)
    bad = [f._replace(score=rng.normal(size=len(f.score))) for f in good]
    same = ablations.difference(good, good, paired=True, boots=200)
    assert same["difference"] == 0 and same["interval_95"] == [0, 0]
    better = ablations.difference(good, bad, paired=True, boots=200)
    assert better["interval_95"][0] > 0.2
    assert better["difference"] == pytest.approx(film_auc(good) - film_auc(bad), abs=1e-4)


def test_unpaired_difference_permits_groups_of_different_size():
    rng = np.random.default_rng(2)
    result = ablations.difference(
        planted(rng, 12, 2.0), planted(rng, 7, 0.0), paired=False, boots=200)
    assert result["interval_95"][0] > 0.2


def test_paired_difference_needs_the_same_films():
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError, match="same films"):
        ablations.difference(planted(rng, 3, 1), planted(rng, 4, 1), paired=True, boots=10)


def test_leave_one_out_is_the_range_of_the_estimates():
    films = [film([0, 1], [0, 1]), film([0, 1], [0, 1]), film([1, 0], [0, 1])]
    low, high = ablations.leave_one_out(films)
    assert (low, high) == (0.5, 1.0)


def test_window_steps_finds_a_step_at_the_edge():
    score = np.r_[np.zeros(100), np.ones(100), np.zeros(50)]
    result = ablations.window_steps([film(score, score > 0)])
    assert result["edges"] == 2
    assert (result["median_step_at_edges"], result["median_step_elsewhere"]) == (1, 0)


def test_report_finds_a_face_effect_that_comes_only_from_speech():
    # The "face" response follows speech only. Faces and speech often occur together, so the
    # face AUC is high over all seconds, and it is near 0.5 when speech does not change.
    rng = np.random.default_rng(4)
    labels, series = [], []
    for name in "abcdefgh":
        speech = np.repeat(rng.random(40) < 0.5, 10)
        face = np.repeat(rng.random(40) < 0.5, 10)
        face = np.where(np.repeat(rng.random(40) < 0.7, 10), speech, face)
        for s in range(400):
            labels.append({"film": name, "second": s, "face": bool(face[s]),
                           "face_height": 0.1 + 0.1 * (s % 2),
                           "speech": bool(speech[s]), "speech_sure": True})
            values = {r: rng.normal() for r in ROIS} | {"face": 2.0 * speech[s] + rng.normal()}
            sides = {f"{r}_{h}": values[r] for r in ROIS for h in ("lh", "rh")}
            series.append({"film": name, "second": s, **values, **sides})
    report = ablations.analyse(pa.Table.from_pylist(series), pa.Table.from_pylist(labels),
                               colour={"a", "b", "c"}, shifts=40, boots=100)
    face = {r["subset"]: r["auc"] for r in report["face_by_speech"] if r["region"] == "face"}
    assert face["all seconds"] > 0.7
    assert face["speech seconds"] == pytest.approx(0.5, abs=0.06)
    assert face["silent seconds"] == pytest.approx(0.5, abs=0.06)
