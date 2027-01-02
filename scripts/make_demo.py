"""Write demo/data.js: the region time courses, labels and AUC values of the 34 films."""

import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

from tribe_ads.ablations import _columns
from tribe_ads.roi import ROIS

OUT = Path("demo/data.js")


def film_auc_values(report: dict) -> dict[tuple, float]:
    """(film, region, label): AUC inside the film. A film with one class has no value."""
    return {(film, t["region"], t["label"]): value
            for t in report["tests"] for film, value in t["per_film"].items()}


def demo_data(results: Path) -> dict:
    with open(results / "catalog.csv", newline="") as f:
        catalog = {r["identifier"]: r for r in csv.DictReader(f)}
    labels = _columns(pq.read_table(results / "labels.parquet"), ["face", "speech"])
    films = []
    for prefix, held_out in (("", False), ("held_out_", True)):
        report = json.loads((results / f"{prefix}auc.json").read_text())
        values = film_auc_values(report)
        series = _columns(pq.read_table(results / f"{prefix}roi_series.parquet"), list(ROIS))
        for name, regions in series.items():
            films.append({
                "id": name, "title": catalog[name]["title"], "year": catalog[name]["year"],
                "held_out": held_out,
                "regions": {r: [round(float(v), 4) for v in x] for r, x in regions.items()},
                "labels": {k: "".join("1" if v else "0" for v in x)
                           for k, x in labels[name].items()},
                "auc": {r: {label: values.get((name, r, label)) for label in ("face", "speech")}
                        for r in ROIS},
            })
    return {"films": films}


if __name__ == "__main__":
    data = json.dumps(demo_data(Path("results")), separators=(",", ":"))
    OUT.write_text(f"window.DEMO = {data};\n")
    print(OUT, OUT.stat().st_size)
