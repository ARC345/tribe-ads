"""Face, speech and control regions on the fsaverage5 cortex.

The regions come from the HCP-MMP1.0 atlas (Glasser et al., 2016) on fsaverage, the atlas
that the TRIBE v2 code uses. The first 10,242 vertices of an fsaverage hemisphere are the
fsaverage5 vertices. A TRIBE v2 prediction has the left hemisphere first, then the right.

The HCP Open Access Data Use Terms apply to the atlas, so this repo does not contain it.
The script downloads it from OpenNeuro ds000248 and checks the hashes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel.freesurfer as fs
import numpy as np

from tribe_ads.labels import _download, check_sha256

N_HEMI = 10_242  # vertices of one fsaverage5 hemisphere

# Fixed before any prediction on the labelled films was read.
ROIS = {
    "face": ("FFC",),  # fusiform face complex
    "speech": ("A5", "STSda", "STSdp", "STSva", "STSvp"),  # superior temporal gyrus and sulcus
    "visual_control": ("V1",),
    "auditory_control": ("A1",),
}

ATLAS_URL = (
    "https://s3.amazonaws.com/openneuro.org/ds000248/derivatives/freesurfer/"
    "subjects/fsaverage/label/{name}"
)
ATLAS_SHA256 = {
    "lh.HCPMMP1.annot": "d4da634644b4c595dbda23963e01752059f0e7714be70169eb84e25e09ba2b44",
    "rh.HCPMMP1.annot": "744eff4e57ce8121c43851eea425475baf92d9ba8686299a7435517ab972e9a2",
}


def ensure_atlas(folder: Path) -> Path:
    """Download the two atlas files if they are absent, and check their hashes."""
    folder = Path(folder)
    for name, sha in ATLAS_SHA256.items():
        path = folder / name
        if not path.exists():
            _download(ATLAS_URL.format(name=name), path)
        check_sha256(path, sha)
    return folder


def load_rois(folder: Path) -> dict[str, dict[str, np.ndarray]]:
    """For each region, the column indices of the left and right vertices in a prediction."""
    out: dict[str, dict[str, np.ndarray]] = {region: {} for region in ROIS}
    for hemi, side, offset in (("lh", "L", 0), ("rh", "R", N_HEMI)):
        labels, _, names = fs.read_annot(str(Path(folder) / f"{hemi}.HCPMMP1.annot"))
        index = {name.decode(): i for i, name in enumerate(names)}
        for region, parcels in ROIS.items():
            wanted = [f"{side}_{p}_ROI" for p in parcels]
            if missing := [w for w in wanted if w not in index]:
                raise ValueError(f"{hemi} atlas has no parcel {missing}")
            hit = np.isin(labels[:N_HEMI], [index[w] for w in wanted])
            out[region][hemi] = np.flatnonzero(hit) + offset
    return out


def roi_series(preds: np.ndarray, rois: dict[str, dict[str, np.ndarray]]) -> dict:
    """Mean prediction of each region for each row: both hemispheres, left, and right."""
    if preds.ndim != 2 or preds.shape[1] != 2 * N_HEMI:
        raise ValueError(f"predictions have shape {preds.shape}, expected (n, {2 * N_HEMI})")
    preds = preds.astype(np.float32)  # a float16 mean loses precision
    out = {}
    for region, sides in rois.items():
        out[region] = preds[:, np.concatenate([sides["lh"], sides["rh"]])].mean(axis=1)
        for hemi, vertices in sides.items():
            out[f"{region}_{hemi}"] = preds[:, vertices].mean(axis=1)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", default="data/atlas")
    parser.add_argument("--out", default="results/rois.json")
    args = parser.parse_args(argv)
    rois = load_rois(ensure_atlas(Path(args.atlas)))
    report = {
        "atlas": "HCP-MMP1.0 on fsaverage (first 10,242 vertices of each hemisphere)",
        "atlas_sha256": ATLAS_SHA256,
        "regions": {
            region: {
                "parcels": list(ROIS[region]),
                "vertices_lh": len(sides["lh"]),
                "vertices_rh": len(sides["rh"]),
            }
            for region, sides in rois.items()
        },
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["regions"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
