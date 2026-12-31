import json

import numpy as np
import pytest

from tribe_ads import preds, roi

ROIS = {
    "face": {"lh": np.array([0, 1]), "rh": np.array([roi.N_HEMI])},
    "speech": {"lh": np.array([2]), "rh": np.array([roi.N_HEMI + 1])},
}


def save(folder, film, values, start):
    x = np.zeros((len(values), 2 * roi.N_HEMI), np.float16)
    x[:, 0:2] = np.array(values)[:, None]
    np.savez_compressed(folder / f"preds_{film}.npz", preds=x, start=np.array(start, float))


def test_rows_use_the_stimulus_second_of_each_prediction(tmp_path):
    save(tmp_path, "a", [1, 2, 3], [0.0, 1.0, 3.0])  # second 2 has no prediction
    table = preds.roi_table(tmp_path, ROIS, {"a": 5})
    assert table.column("film").to_pylist() == ["a"] * 3
    assert table.column("second").to_pylist() == [0, 1, 3]
    assert table.column("face_lh").to_pylist() == [1.0, 2.0, 3.0]
    assert table.column("face").to_pylist() == pytest.approx([2 / 3, 4 / 3, 2.0])


def test_seconds_with_no_label_are_dropped(tmp_path):
    save(tmp_path, "a", [1, 2, 3], [0, 1, 2])
    assert preds.roi_table(tmp_path, ROIS, {"a": 2}).num_rows == 2


def test_two_predictions_for_one_second_are_an_error(tmp_path):
    save(tmp_path, "a", [1, 2], [0, 0])
    with pytest.raises(ValueError, match="more than one"):
        preds.roi_table(tmp_path, ROIS, {"a": 5})


def test_no_files_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        preds.roi_table(tmp_path, ROIS, {"a": 5})


def test_compare_runs():
    a = np.random.default_rng(0).normal(size=(50, 200))
    same = preds.compare_runs(a, a)
    assert same["mean_vertex_r"] == pytest.approx(1)
    assert same["relative_error"] == 0
    other = preds.compare_runs(a, np.random.default_rng(1).normal(size=(50, 200)))
    assert abs(other["mean_vertex_r"]) < 0.1


def test_summary_of_a_run_with_two_workers(tmp_path):
    def worker(n, films, error):
        return {
            "worker": n, "gpu": "T4", "torch": "2", "peak_vram_gib": 10.0 + n, "failed": [],
            "films": films, "precision": {"mode": "float16", "errors": error, "float32_windows": n},
        }

    a = {"film": "a", "video_s": 10.0, "rows": 11, "compute_s": 100.0, "rate": 10.0}
    b = {"film": "b", "video_s": 30.0, "rows": 30, "compute_s": 260.0, "rate": 8.67}
    (tmp_path / "predict_0.json").write_text(json.dumps(worker(0, [a], [0.001, 0.003])))
    (tmp_path / "predict_1.json").write_text(json.dumps(worker(1, [b], [0.002])))
    out = preds.run_summary(tmp_path, {"a": 10, "b": 30, "c": 60})
    assert out["films"] == ["a", "b"]
    assert out["films_without_predictions"] == ["c"]
    assert out["labelled_seconds"] == 40
    assert out["compute_s_per_video_s"] == 9.0
    assert out["gpu_hours"] == 0.1
    assert out["peak_vram_gib"] == 11.0
    assert out["largest_float16_feature_error"] == 0.003
    assert out["float32_windows"] == 1
    assert out["failed"] == []


def test_summary_needs_the_worker_reports(tmp_path):
    with pytest.raises(FileNotFoundError):
        preds.run_summary(tmp_path, {"a": 10})
