"""Region time courses from the TRIBE v2 predictions of the Kaggle kernel tribe-ads-predict.

TRIBE v2 already shifts its predictions 5 s back to compensate for the haemodynamic lag.
So the prediction row that starts at second t belongs to stimulus second t. Do not shift again.
The vertex predictions are large and stay in the kernel output; this repo keeps the region means.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tribe_ads.roi import ensure_atlas, load_rois, roi_series


def roi_table(folder: Path, rois: dict, label_seconds: dict[str, int]) -> pa.Table:
    """One row for each film and second that has a prediction and a label."""
    films = [f for f in label_seconds if (Path(folder) / f"preds_{f}.npz").exists()]
    if not films:
        raise FileNotFoundError(f"{folder} has no preds_<film>.npz of a labelled film")
    parts = []
    for film in films:
        with np.load(Path(folder) / f"preds_{film}.npz") as data:
            values, start = data["preds"], data["start"]
        second = np.floor(start + 1e-6).astype(np.int32)
        if len(np.unique(second)) != len(second):
            raise ValueError(f"{film}: more than one prediction for a second")
        keep = second < label_seconds[film]
        series = roi_series(values, rois)
        columns = {"film": pa.array([film] * int(keep.sum())), "second": second[keep]}
        columns |= {name: x[keep].astype(np.float32) for name, x in series.items()}
        parts.append(pa.table(columns))
    return pa.concat_tables(parts)


def compare_runs(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """How close two predictions of the same film are (for example float32 and float16)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"the shapes differ: {a.shape} and {b.shape}")
    x, y = a - a.mean(axis=0), b - b.mean(axis=0)
    r = (x * y).sum(axis=0) / np.sqrt((x**2).sum(axis=0) * (y**2).sum(axis=0))
    return {
        "mean_vertex_r": float(r.mean()),
        "min_vertex_r": float(r.min()),
        "relative_error": float(np.linalg.norm(b - a) / np.linalg.norm(a)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="folder with the output of the kernel tribe-ads-predict")
    parser.add_argument("--atlas", default="data/atlas")
    parser.add_argument("--labels", default="results/labels.meta.json")
    parser.add_argument("--out", default="results/roi_series.parquet")
    args = parser.parse_args(argv)
    per_film = json.loads(Path(args.labels).read_text())["per_film"]
    rois = load_rois(ensure_atlas(Path(args.atlas)))
    table = roi_table(Path(args.folder), rois, {f: m["seconds"] for f, m in per_film.items()})
    pq.write_table(table, args.out)
    films = table.column("film").unique()
    print(json.dumps({"films": len(films), "seconds": table.num_rows}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
