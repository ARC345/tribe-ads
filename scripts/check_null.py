"""Is the circular-shift null calibrated on the real label times?

It replaces the predictions with smooth random noise that has no relation to the labels, and
counts how often each primary label gives p < ALPHA. A calibrated test does so in about 2.5%
of the simulations. It uses the films of the analysis, but no TRIBE v2 prediction value.
It writes results/null_check.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from tribe_ads.analysis import ALPHA, LABELS, Film, film_auc, p_value, shift_null

SIMULATIONS = 400
SHIFTS = 200
SMOOTH_S = (3, 10)  # standard deviation of the Gaussian filter, in seconds


def smooth_noise(rng, n: int, sd: float) -> np.ndarray:
    pad = int(4 * sd)
    kernel = np.exp(-0.5 * (np.arange(-pad, pad + 1) / sd) ** 2)
    return np.convolve(rng.normal(size=n + 2 * pad), kernel, mode="valid")


def label_films(label: str) -> list[tuple[np.ndarray, np.ndarray]]:
    predicted = set(pq.read_table("results/roi_series.parquet", columns=["film"])["film"].to_pylist())
    films: dict[str, list] = {}
    for r in pq.read_table("results/labels.parquet").to_pylist():
        if r["film"] not in predicted:
            continue
        keep = r[LABELS[label]] if LABELS[label] else True
        films.setdefault(r["film"], []).append((r["second"], r[label], keep))
    out = []
    for rows in films.values():
        _, truth, keep = zip(*sorted(rows), strict=True)
        out.append((np.array(truth, bool), np.array(keep, bool)))
    return out


def simulate(job) -> tuple[float, float]:
    label, sd, seed = job
    rng = np.random.default_rng([seed, int(sd), list(LABELS).index(label)])
    films = [Film(smooth_noise(rng, len(t), sd), t, k) for t, k in label_films(label)]
    observed = film_auc(films)
    return observed, p_value(observed, shift_null(films, SHIFTS, rng))


def main() -> None:
    rows = []
    with ProcessPoolExecutor() as pool:
        for label in LABELS:
            for sd in SMOOTH_S:
                jobs = [(label, sd, seed) for seed in range(SIMULATIONS)]
                aucs, ps = np.array(list(pool.map(simulate, jobs, chunksize=10))).T
                rows.append({
                    "label": label, "smooth_s": sd,
                    "share_p_below_alpha": round(float((ps < ALPHA).mean()), 4),
                    "share_p_below_0.05": round(float((ps < 0.05).mean()), 4),
                    "auc_mean": round(float(aucs.mean()), 4),
                    "auc_sd": round(float(aucs.std()), 4),
                    "auc_max": round(float(aucs.max()), 4),
                })
    report = {"alpha": ALPHA, "simulations": SIMULATIONS, "shifts": SHIFTS,
              "films": len(label_films("face")), "rows": rows}
    Path("results/null_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
