"""Run the fixed test of tribe_ads.analysis on the 5 films that the first run did not reach.

The primary result of the 29 films was known before these predictions existed. The labels, the
regions and the test did not change. The result goes to separate files and is never pooled
with the primary result.

Usage: uv run python scripts/held_out.py <folder with the output of tribe-ads-predict-rest>
"""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

from tribe_ads.analysis import analyse
from tribe_ads.preds import roi_table, run_summary
from tribe_ads.roi import ensure_atlas, load_rois

RESULTS = Path("results")


def held_out_seconds(per_film: dict, first_run: list[str]) -> dict[str, int]:
    """Labelled seconds of each film that is not in the first run."""
    return {f: m["seconds"] for f, m in per_film.items() if f not in first_run}


def main(folder: str) -> None:
    per_film = json.loads((RESULTS / "labels.meta.json").read_text())["per_film"]
    first_run = json.loads((RESULTS / "predict_v2.json").read_text())["films"]
    seconds = held_out_seconds(per_film, first_run)
    summary = {
        "source": "Output of the private Kaggle kernel arc345/tribe-ads-predict-rest, version 1",
        "note": "The predictions are TRIBE v2 output, not brain measurements.",
        **run_summary(Path(folder), seconds),
    }
    if summary["films_without_predictions"]:
        raise ValueError(f"no predictions for {summary['films_without_predictions']}")
    series = roi_table(Path(folder), load_rois(ensure_atlas(Path("data/atlas"))), seconds)
    report = analyse(series, pq.read_table(RESULTS / "labels.parquet"))
    report["note"] += " Held-out films: this test ran after the primary result was known."
    pq.write_table(series, RESULTS / "held_out_roi_series.parquet")
    (RESULTS / "predict_rest_v1.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RESULTS / "held_out_auc.json").write_text(json.dumps(report, indent=2) + "\n")
    for t in report["tests"]:
        print(t["region"], t["label"], t["auc"], t["interval_95"], t["null_95"], t["p"],
              t["per_film"])


if __name__ == "__main__":
    main(sys.argv[1])
