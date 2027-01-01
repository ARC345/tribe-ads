"""Tests of the parts of kaggle/tribe-predict/predict.py that need no GPU."""

import importlib.util
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).parent.parent
SPEC = importlib.util.spec_from_file_location("predict", REPO / "kaggle/tribe-predict/predict.py")
predict = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(predict)


def test_film_list_is_the_labelled_films_from_short_to_long():
    films = json.loads((REPO / "results/labels.meta.json").read_text())["per_film"]
    assert predict.FILMS == [(name, film["seconds"]) for name, film in films.items()]


def test_the_second_run_has_only_the_films_without_predictions():
    first_run = json.loads((REPO / "results/predict_v2.json").read_text())
    names = [name for name, _ in predict.FILMS[predict.FIRST:]]
    assert names == first_run["films_without_predictions"]


def test_two_workers_never_get_the_same_film(tmp_path):
    films = [("a", 10), ("b", 20), ("c", 30)]
    got = [predict.claim(films, tmp_path, lambda s: True) for _ in range(4)]
    assert got == [("a", 10), ("b", 20), ("c", 30), None]


def test_claim_stops_at_the_first_film_that_does_not_fit(tmp_path):
    films = [("a", 10), ("b", 200), ("c", 20)]
    assert predict.claim(films, tmp_path, lambda s: s < 100) == ("a", 10)
    assert predict.claim(films, tmp_path, lambda s: s < 100) is None
    assert predict.claim(films, tmp_path, lambda s: True) == ("b", 200)


def test_fits_uses_the_measured_speed_with_a_margin():
    assert predict.fits(100, rate=10, left_s=1200)
    assert not predict.fits(100, rate=10, left_s=1050)


def test_half_precision_gate():
    full = np.random.default_rng(0).normal(size=(4, 64)).astype(np.float32)
    assert predict.relative_error(full, full) == 0
    assert predict.precision_ok(full, full * 1.001)
    assert not predict.precision_ok(full, full * 1.1)
    bad = full.copy()
    bad[0, 0] = np.nan
    assert not predict.precision_ok(full, bad)


def test_each_worker_is_a_new_interpreter(tmp_path):
    # pip replaces numpy after this process imported it, so a worker must not inherit modules.
    assert "numpy" in sys.modules
    script = tmp_path / "worker.py"
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "out = Path(__file__).with_name(f'{sys.argv[2]}.json')\n"
        "out.write_text(json.dumps([sys.argv[1:], 'numpy' in sys.modules]))\n"
        "sys.exit(int(sys.argv[2]))\n"
    )
    assert predict.run_workers(script, 2, 12.5) == [0, 1]
    for gpu in range(2):
        argv, has_numpy = json.loads((tmp_path / f"{gpu}.json").read_text())
        assert argv == ["--worker", str(gpu), "12.5"]
        assert not has_numpy


class FakeStates:
    """The few tensor methods that the precision patch uses."""

    def __init__(self, values):
        self.values = np.asarray(values, np.float32)

    def __getitem__(self, i):
        return FakeStates(self.values[i])

    def mean(self, dim):
        return FakeStates(self.values.mean(axis=dim))

    def numpy(self):
        return self.values

    def float(self):
        return self

    cpu = float


@pytest.fixture
def patched_model(monkeypatch):
    """A V-JEPA 2 stand-in with the patch; `state` says what the float16 run does."""
    state = {"autocast": False, "half": "ok", "calls": []}
    full = np.random.default_rng(0).normal(size=(1, 3, 5, 8)).astype(np.float32)

    class Autocast(nullcontext):
        def __enter__(self):
            state["autocast"] = True

        def __exit__(self, *exc):
            state["autocast"] = False

    class Model:
        model_name = "facebook/vjepa2-vitg-fpc64-256"

        def predict_hidden_states(self, images, audio=None):
            state["calls"].append("half" if state["autocast"] else "full")
            if state["autocast"] and state["half"] == "error":
                raise RuntimeError("dtype mismatch")
            scale = 1.5 if state["autocast"] and state["half"] == "wrong" else 1
            return FakeStates(full * scale)

    torch = types.SimpleNamespace(autocast=lambda *a, **k: Autocast(), float16="float16")
    video = types.SimpleNamespace(_HFVideoModel=Model)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "neuralset", types.ModuleType("neuralset"))
    monkeypatch.setitem(sys.modules, "neuralset.extractors", types.ModuleType("extractors"))
    monkeypatch.setitem(sys.modules, "neuralset.extractors.video", video)
    report = {}
    predict.use_half_precision(report)
    return Model(), state, report


def test_half_precision_stops_its_checks_when_it_is_accurate(patched_model):
    model, state, report = patched_model
    for _ in range(predict.CHECK_WINDOWS + 1):
        model.predict_hidden_states(None)
    assert state["calls"] == ["half", "full"] * predict.CHECK_WINDOWS + ["half"]
    assert report["precision"]["mode"] == "float16"


@pytest.mark.parametrize("problem", ["error", "wrong"])
def test_a_bad_half_precision_run_goes_back_to_float32(patched_model, problem):
    model, state, report = patched_model
    state["half"] = problem
    for _ in range(2):
        assert model.predict_hidden_states(None) is not None
    assert state["calls"] == ["half", "full", "full"]
    assert report["precision"]["mode"] == "float32"


def test_kernel_is_private():
    meta = json.loads((REPO / "kaggle/tribe-predict/kernel-metadata.json").read_text())
    assert meta["is_private"] is True
