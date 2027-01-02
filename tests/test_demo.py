"""The demo must show the values in results/ and say what they are."""

import json
import runpy
from pathlib import Path

ROOT = Path(__file__).parents[1]


def load():
    text = (ROOT / "demo/data.js").read_text()
    return json.loads(text.removeprefix("window.DEMO = ").removesuffix(";\n"))


def test_demo_data_is_current():
    script = runpy.run_path(str(ROOT / "scripts/make_demo.py"))
    assert script["demo_data"](ROOT / "results") == load()


def test_each_film_has_one_value_and_one_label_for_each_second():
    films = load()["films"]
    assert len(films) == 34
    assert sum(f["held_out"] for f in films) == 5
    for f in films:
        lengths = {len(x) for x in [*f["regions"].values(), *f["labels"].values()]}
        assert len(lengths) == 1, f["id"]


def test_page_says_that_the_values_are_predictions():
    page = (ROOT / "demo/index.html").read_text()
    assert "Model predictions, not brain measurements" in page
    assert "CC BY-NC 4.0" in page
