"""The numbers in the README must be the numbers in results/."""

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_readme_has_the_current_results_table():
    table = runpy.run_path(str(ROOT / "scripts/results_table.py"))["results_table"]
    tests = json.loads((ROOT / "results/auc.json").read_text())["tests"]
    assert table(tests) in (ROOT / "README.md").read_text()
