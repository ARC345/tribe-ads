"""AUC of the predicted region responses against the face and speech labels.

This plan was fixed before the first region mean of the full run was calculated:

- Estimate: the AUC inside each film, then a weighted mean over the films. A film with P
  positive and N negative seconds has the weight P * N / (P + N). A film with one class has
  no AUC and does not count. Baseline differences between films cannot change this value.
- Null: in each film, a circular shift of the response by a random number of seconds, not
  less than MIN_SHIFT from the true alignment. It keeps the slow changes of both signals.
- Interval: 95% percentile bootstrap over films, because the seconds of a film are not
  independent.
- Primary tests: the face region for faces, and the speech region for speech. All other
  pairs are controls. The speech tests use only the seconds where both speech labels agree.
- Target: AUC above 0.7, with p below 0.025 (0.05 for two primary tests).

TRIBE v2 already compensates for the haemodynamic lag, so there is no time shift here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tribe_ads.roi import ROIS

LABELS = {"face": None, "speech": "speech_sure"}  # label: column of the seconds to keep
PRIMARY = {("face", "face"), ("speech", "speech")}  # (region, label)
TARGET_AUC = 0.7
ALPHA = 0.05 / len(PRIMARY)
MIN_SHIFT = 10  # seconds
SEED = 52


class Film(NamedTuple):
    score: np.ndarray  # response for each second
    label: np.ndarray  # bool
    keep: np.ndarray  # bool: the seconds that count


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability that a positive second has a higher score than a negative one."""
    pos = int(label.sum())
    neg = len(label) - pos
    if not pos or not neg:
        return float("nan")
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]  # ties get their mean rank
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _weights(films: list[Film]) -> np.ndarray:
    pos = np.array([(f.label & f.keep).sum() for f in films], float)
    n = np.array([f.keep.sum() for f in films], float)
    return pos * (n - pos) / np.maximum(n, 1)


def _aucs(films: list[Film]) -> np.ndarray:
    return np.array([auc(f.score[f.keep], f.label[f.keep]) for f in films])


def _weighted(values: np.ndarray, weights: np.ndarray) -> float:
    if weights.sum() == 0:
        return float("nan")
    return float(np.nansum(values * weights) / weights.sum())  # NaN values have weight 0


def film_auc(films: list[Film]) -> float:
    return _weighted(_aucs(films), _weights(films))


def pooled_auc(films: list[Film]) -> float:
    """AUC over all seconds together. Differences between films can change it."""
    return auc(
        np.concatenate([f.score[f.keep] for f in films]),
        np.concatenate([f.label[f.keep] for f in films]),
    )


def shift_null(films: list[Film], shifts: int, rng: np.random.Generator) -> np.ndarray:
    weights = _weights(films)
    out = np.empty(shifts)
    for i in range(shifts):
        rolled = [
            f._replace(score=np.roll(f.score, rng.integers(MIN_SHIFT, len(f.score) - MIN_SHIFT + 1)))
            for f in films
        ]
        out[i] = _weighted(_aucs(rolled), weights)
    return out


def p_value(observed: float, null: np.ndarray) -> float:
    """One-sided: the share of null values that are not below the observed value."""
    return float((1 + (null >= observed).sum()) / (1 + len(null)))


def bootstrap_interval(films: list[Film], boots: int, rng: np.random.Generator):
    """95% interval from films drawn with replacement, or None for fewer than two films."""
    weights = _weights(films)
    values, weights = _aucs(films)[weights > 0], weights[weights > 0]
    if len(values) < 2:
        return None
    draws = rng.integers(0, len(values), (boots, len(values)))
    means = (values[draws] * weights[draws]).sum(axis=1) / weights[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def load_films(series: pa.Table, labels: pa.Table, region: str, label: str) -> dict[str, Film]:
    """Match the predictions with the labels by film and second."""
    keep_column = LABELS[label]
    truth = {(r["film"], r["second"]): r for r in labels.to_pylist()}
    rows: dict[str, list] = {}
    for r in series.select(["film", "second", region]).to_pylist():
        t = truth.get((r["film"], r["second"]))
        if t is None:
            raise ValueError(f"{r['film']} second {r['second']} has no label")
        keep = t[keep_column] if keep_column else True
        rows.setdefault(r["film"], []).append((r["second"], r[region], t[label], keep))
    films = {}
    for name, values in rows.items():
        _, score, truth_label, keep = zip(*sorted(values), strict=True)
        films[name] = Film(np.array(score, float), np.array(truth_label, bool), np.array(keep, bool))
    return films


def analyse(series: pa.Table, labels: pa.Table, shifts: int = 1000, boots: int = 2000) -> dict:
    tests = []
    for label in LABELS:
        for region in ROIS:
            named = load_films(series, labels, region, label)
            films = list(named.values())
            rng = np.random.default_rng(SEED)
            observed = film_auc(films)
            null = shift_null(films, shifts, rng)
            p = p_value(observed, null)
            interval = bootstrap_interval(films, boots, rng)
            weights = _weights(films)
            tests.append({
                "region": region,
                "label": label,
                "primary": (region, label) in PRIMARY,
                "auc": round(observed, 4),
                "interval_95": interval and [round(x, 4) for x in interval],
                "null_mean": round(float(null.mean()), 4),
                "null_95": [round(float(x), 4) for x in np.percentile(null, [2.5, 97.5])],
                "p": round(p, 5),
                "meets_target": observed > TARGET_AUC and p < ALPHA,
                "pooled_auc": round(pooled_auc(films), 4),
                "films": int((weights > 0).sum()),
                "seconds": int(sum(f.keep.sum() for f in films)),
                "positive_seconds": int(sum((f.label & f.keep).sum() for f in films)),
                "per_film": {
                    name: round(value, 4)
                    for name, value, w in zip(named, _aucs(films), weights, strict=True) if w > 0
                },
            })
    return {
        "note": "The responses are TRIBE v2 predictions, not brain measurements.",
        "target_auc": TARGET_AUC, "alpha": ALPHA, "shifts": shifts, "bootstraps": boots,
        "min_shift_s": MIN_SHIFT, "seed": SEED, "tests": tests,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", default="results/roi_series.parquet")
    parser.add_argument("--labels", default="results/labels.parquet")
    parser.add_argument("--out", default="results/auc.json")
    args = parser.parse_args(argv)
    report = analyse(pq.read_table(args.series), pq.read_table(args.labels))
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    for t in report["tests"]:
        print(t["region"], t["label"], t["auc"], t["interval_95"], t["p"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
