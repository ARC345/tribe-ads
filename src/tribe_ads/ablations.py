"""Exploratory tests that explain the primary result. They do not change it.

These tests were written after the primary result (results/auc.json) was known, and there is
no correction for the number of tests. Read them as descriptions, not as confirmations. The
estimate, the null and the bootstrap are those of tribe_ads.analysis.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tribe_ads.analysis import (
    SEED,
    Film,
    _aucs,
    _weights,
    bootstrap_interval,
    film_auc,
    load_films,
    p_value,
    shift_null,
)
from tribe_ads.roi import ROIS

MAX_LAG = 5  # seconds
LARGE_FACE = 0.136  # median height of the labelled faces, as a share of the frame height
WINDOW_S = 100  # the predictions have steps at these times, as if the model restarts there
CARTOONS = ("InMyMerr1932", "Adventur1948")  # an agent saw this in frames of the films


def lagged(film: Film, lag: int) -> Film:
    """Pair label second s with response second s + lag. Each lag uses the same seconds s."""
    if abs(lag) > MAX_LAG:
        raise ValueError(f"lag {lag} is over the maximum of {MAX_LAG} s")
    n = len(film.score)
    inner = slice(MAX_LAG, n - MAX_LAG)
    return Film(film.score[MAX_LAG + lag : n - MAX_LAG + lag], film.label[inner], film.keep[inner])


def restrict(films: list[Film], masks: list[np.ndarray]) -> list[Film]:
    """Use only the seconds that are also in the mask of the film."""
    return [f._replace(keep=f.keep & m) for f, m in zip(films, masks, strict=True)]


def difference(a: list[Film], b: list[Film], paired: bool, boots: int) -> dict:
    """AUC of a minus AUC of b, with a 95% bootstrap interval over films.

    Paired: a and b are the same films with different responses or seconds, and each draw
    takes the same films from both. Not paired: a and b are two groups of films.
    """
    if paired and len(a) != len(b):
        raise ValueError("a paired difference needs the same films in both lists")
    rng = np.random.default_rng(SEED)
    values_a, weights_a = np.nan_to_num(_aucs(a)), _weights(a)  # a NaN AUC has weight 0
    values_b, weights_b = np.nan_to_num(_aucs(b)), _weights(b)
    draw_a = rng.integers(0, len(a), (boots, len(a)))
    draw_b = draw_a if paired else rng.integers(0, len(b), (boots, len(b)))
    total_a, total_b = weights_a[draw_a].sum(axis=1), weights_b[draw_b].sum(axis=1)
    valid = (total_a > 0) & (total_b > 0)
    means_a = (values_a * weights_a)[draw_a].sum(axis=1)[valid] / total_a[valid]
    means_b = (values_b * weights_b)[draw_b].sum(axis=1)[valid] / total_b[valid]
    low, high = np.percentile(means_a - means_b, [2.5, 97.5])
    return {"difference": round(film_auc(a) - film_auc(b), 4),
            "interval_95": [round(float(low), 4), round(float(high), 4)]}


def leave_one_out(films: list[Film]) -> tuple[float, float]:
    """The lowest and the highest estimate when one film is removed."""
    values = [film_auc(films[:i] + films[i + 1 :]) for i in range(len(films))]
    return min(values), max(values)


def window_steps(films: list[Film]) -> dict:
    """Size of the response step between seconds at the multiples of WINDOW_S, and elsewhere."""
    at_edge, other = [], []
    for f in films:
        steps = np.abs(np.diff(f.score))  # steps[i] goes from second i to second i + 1
        edge = (np.arange(len(steps)) + 1) % WINDOW_S == 0
        at_edge.extend(steps[edge])
        other.extend(steps[~edge])
    return {"window_s": WINDOW_S, "edges": len(at_edge),
            "median_step_at_edges": round(float(np.median(at_edge)), 4),
            "median_step_elsewhere": round(float(np.median(other)), 4)}


def _summary(films: list[Film], shifts: int, boots: int) -> dict:
    rng = np.random.default_rng(SEED)
    observed = film_auc(films)
    null = shift_null(films, shifts, rng)
    interval = bootstrap_interval(films, boots, rng)
    return {
        "auc": round(observed, 4),
        "interval_95": interval and [round(x, 4) for x in interval],
        "null_95": [round(float(x), 4) for x in np.percentile(null, [2.5, 97.5])],
        "p": round(p_value(observed, null), 5),
        "films": int((_weights(films) > 0).sum()),
        "positive_seconds": int(sum((f.label & f.keep).sum() for f in films)),
        "negative_seconds": int(sum((~f.label & f.keep).sum() for f in films)),
    }


def _columns(labels: pa.Table, names: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Label columns of each film, in the order of the seconds."""
    out: dict[str, list] = {}
    for r in labels.to_pylist():
        out.setdefault(r["film"], []).append((r["second"], *(r[n] for n in names)))
    return {film: dict(zip(names, map(np.array, list(zip(*sorted(rows), strict=True))[1:]),
                           strict=True)) for film, rows in out.items()}


def analyse(series: pa.Table, labels: pa.Table, colour: set[str],
            shifts: int = 1000, boots: int = 2000) -> dict:
    named = {(region, label): load_films(series, labels, region, label)
             for region in [*ROIS, *(f"{r}_{h}" for r in ("face", "speech") for h in ("lh", "rh"))]
             for label in ("face", "speech")}
    names = list(named["face", "face"])
    films = {key: list(value.values()) for key, value in named.items()}
    columns = _columns(labels, ["face_height", "speech", "speech_sure"])
    for name, film in named["face", "face"].items():  # the masks below need equal rows
        if len(film.score) != len(columns[name]["speech"]):
            raise ValueError(f"{name}: each labelled second needs a prediction")

    def mask(rule) -> list[np.ndarray]:
        return [rule(columns[n]) for n in names]

    subsets = {
        "all seconds": mask(lambda c: np.ones(len(c["speech"]), bool)),
        "speech seconds": mask(lambda c: c["speech_sure"] & c["speech"]),
        "silent seconds": mask(lambda c: c["speech_sure"] & ~c["speech"]),
    }
    face = films["face", "face"]
    large = mask(lambda c: c["face_height"] >= LARGE_FACE)
    sizes = {
        "large faces": restrict(face, [~f.label | m for f, m in zip(face, large, strict=True)]),
        "small faces": restrict(face, [~f.label | ~m for f, m in zip(face, large, strict=True)]),
    }
    groups = {
        "colour": [n in colour for n in names],
        "black and white": [n not in colour for n in names],
        "no cartoons": [n not in CARTOONS for n in names],
    }

    def group(key, name):
        return [f for f, inside in zip(films[key], groups[name], strict=True) if inside]

    jobs: dict[tuple, list[Film]] = {}
    for region in ("face", "speech"):
        for subset, masks in subsets.items():
            jobs["face_by_speech", region, "face", subset] = restrict(films[region, "face"], masks)
        for hemi in ("lh", "rh"):
            jobs["hemispheres", region, region, hemi] = films[f"{region}_{hemi}", region]
        for name in groups:
            jobs["film_groups", region, region, name] = group((region, region), name)
    for name, subset in sizes.items():
        jobs["face_size", "face", "face", name] = subset
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(partial(_summary, shifts=shifts, boots=boots), jobs.values()))
    report: dict = {
        "note": "Exploratory: written after the primary result was known, with no correction "
                "for the number of tests. The responses are TRIBE v2 predictions.",
        "shifts": shifts, "bootstraps": boots, "seed": SEED,
        "large_face_height": LARGE_FACE, "cartoons": list(CARTOONS),
        "face_by_speech": [], "hemispheres": [], "film_groups": [], "face_size": [],
    }
    for (table, region, label, subset), row in zip(jobs, rows, strict=True):
        report[table].append({"region": region, "label": label, "subset": subset, **row})

    def compare(a, b, paired=True):
        return difference(a, b, paired, boots)

    report["differences"] = [
        {"label": label, "a": label, "b": other,
         **compare(films[label, label], films[other, label])}
        for label in ("face", "speech") for other in ROIS if other != label
    ] + [
        {"label": "face", "a": "large faces", "b": "small faces", **compare(*sizes.values())},
    ] + [
        {"label": r, "a": f"{r} {a}", "b": f"{r} {b}", **compare(x, y, paired)}
        for r in ("face", "speech")
        for a, b, x, y, paired in (
            ("right", "left", films[f"{r}_rh", r], films[f"{r}_lh", r], True),
            ("colour", "black and white", group((r, r), "colour"),
             group((r, r), "black and white"), False),
        )
    ]
    report["lags"] = [
        {"region": region, "label": label,
         "auc": {str(k): round(film_auc([lagged(f, k) for f in films[region, label]]), 4)
                 for k in range(-MAX_LAG, MAX_LAG + 1)}}
        for region in ROIS for label in ("face", "speech")
    ]
    report["leave_one_film_out"] = [
        {"region": r, "label": r, "range": [round(x, 4) for x in leave_one_out(films[r, r])]}
        for r in ("face", "speech")
    ]
    report["window_steps"] = [
        {"region": region, **window_steps(films[region, "face"])} for region in ROIS
    ]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", default="results/roi_series.parquet")
    parser.add_argument("--labels", default="results/labels.parquet")
    parser.add_argument("--colour", default="results/colour.json")
    parser.add_argument("--out", default="results/ablations.json")
    args = parser.parse_args(argv)
    colour = set(json.loads(Path(args.colour).read_text())["colour"])
    report = analyse(pq.read_table(args.series), pq.read_table(args.labels), colour)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
