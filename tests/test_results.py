"""The numbers in the README must be the numbers in results/."""

import json
import runpy
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).parents[1]


def test_readme_has_the_current_results_table():
    table = runpy.run_path(str(ROOT / "scripts/results_table.py"))["results_table"]
    tests = json.loads((ROOT / "results/auc.json").read_text())["tests"]
    assert table(tests) in (ROOT / "README.md").read_text()


def test_readme_has_the_current_exploratory_tables():
    script = runpy.run_path(str(ROOT / "scripts/results_table.py"))
    report = json.loads((ROOT / "results/ablations.json").read_text())
    readme = (ROOT / "README.md").read_text()
    assert script["ablations_table"](report) in readme
    assert script["differences_table"](report) in readme


def test_held_out_films_are_the_labelled_films_outside_the_first_run():
    rule = runpy.run_path(str(ROOT / "scripts/held_out.py"))["held_out_seconds"]
    assert rule({"a": {"seconds": 5}, "b": {"seconds": 7}}, ["a"]) == {"b": 7}


def test_held_out_result_has_no_film_of_the_first_run():
    def films(name):
        return set(pq.read_table(ROOT / f"results/{name}.parquet").column("film").to_pylist())

    assert len(films("held_out_roi_series")) == 5
    assert not films("held_out_roi_series") & films("roi_series")


def test_readme_has_the_current_held_out_table():
    table = runpy.run_path(str(ROOT / "scripts/results_table.py"))["results_table"]
    tests = json.loads((ROOT / "results/held_out_auc.json").read_text())["tests"]
    assert table(tests) in (ROOT / "README.md").read_text()


def test_report_has_the_current_tables():
    tables = runpy.run_path(str(ROOT / "scripts/results_table.py"))["latex_tables"]
    assert tables(ROOT / "results") == (ROOT / "report/tables.tex").read_text()
