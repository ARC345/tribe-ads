"""The numbers in the README must be the numbers in results/."""

import json
import runpy
from pathlib import Path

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
