import nibabel.freesurfer as fs
import numpy as np
import pytest

from tribe_ads import roi

FULL = 163_842  # vertices of one fsaverage hemisphere
NAMES = ["???"] + [p for parts in roi.ROIS.values() for p in parts]


def write_annot(folder, hemi, names=NAMES):
    """An atlas file in which vertex v has the label v mod len(names)."""
    side = {"lh": "L", "rh": "R"}[hemi]
    full = [n if n == "???" else f"{side}_{n}_ROI" for n in names]
    k = len(full)
    table = np.column_stack([np.arange(k), np.arange(k), np.arange(k), np.zeros(k, int)])
    labels = np.arange(FULL) % k
    fs.write_annot(str(folder / f"{hemi}.HCPMMP1.annot"), labels, table, full, fill_ctab=True)


@pytest.fixture
def atlas(tmp_path):
    write_annot(tmp_path, "lh")
    write_annot(tmp_path, "rh")
    return tmp_path


def test_rois_index_left_then_right_vertices(atlas):
    masks = roi.load_rois(atlas)
    assert set(masks) == set(roi.ROIS)
    face = masks["face"]
    k, label = len(NAMES), NAMES.index("FFC")
    left = [v for v in range(roi.N_HEMI) if v % k == label]
    assert face["lh"].tolist() == left
    assert face["rh"].tolist() == [v + roi.N_HEMI for v in left]


def test_rois_do_not_overlap_and_split_by_hemisphere(atlas):
    masks = roi.load_rois(atlas)
    every = np.concatenate([m[h] for m in masks.values() for h in ("lh", "rh")])
    assert len(np.unique(every)) == len(every)
    for m in masks.values():
        assert m["lh"].max() < roi.N_HEMI <= m["rh"].min()
        assert m["rh"].max() < 2 * roi.N_HEMI


def test_missing_parcel_is_an_error(tmp_path):
    names = [n for n in NAMES if n != "FFC"]
    write_annot(tmp_path, "lh", names)
    write_annot(tmp_path, "rh", names)
    with pytest.raises(ValueError, match="FFC"):
        roi.load_rois(tmp_path)


def test_roi_series_averages_the_vertices_of_each_region(atlas):
    masks = roi.load_rois(atlas)
    preds = np.zeros((3, 2 * roi.N_HEMI), np.float16)
    preds[1, masks["face"]["lh"]] = 2.0
    series = roi.roi_series(preds, masks)
    assert series["face_lh"].tolist() == [0.0, 2.0, 0.0]
    assert series["face_rh"].tolist() == [0.0, 0.0, 0.0]
    assert series["face"][1] == pytest.approx(1.0)
    assert series["speech"].tolist() == [0.0, 0.0, 0.0]


def test_roi_series_rejects_a_wrong_mesh(atlas):
    with pytest.raises(ValueError, match="20484"):
        roi.roi_series(np.zeros((3, 100)), roi.load_rois(atlas))


def test_wrong_atlas_hash_is_an_error(atlas):
    with pytest.raises(ValueError, match="sha256"):
        roi.ensure_atlas(atlas)
