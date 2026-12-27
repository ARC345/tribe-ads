"""Smoke run of TRIBE v2 on one public-domain Prelinger ad (Kaggle GPU).

It records: the install route, versions, GPU, peak VRAM, time for each stage,
and the prediction shape, in /kaggle/working/smoke.json. It saves the
predictions as float16 in /kaggle/working/preds_<id>.npy.

Needs a Kaggle secret named HF_TOKEN with access to meta-llama/Llama-3.2-3B
(the TRIBE v2 text encoder is gated). The token is never printed.
"""

import json
import os
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

OUT = Path("/kaggle/working")
CLIP_ID = "Oldsmobi1941_5"  # 47 s, the shortest item in results/catalog.csv
CLIP_URL = f"https://archive.org/download/{CLIP_ID}/{CLIP_ID}.mp4"
INSTALLS = {
    "main": "tribev2[plotting] @ git+https://github.com/facebookresearch/tribev2.git",
    # Community fix for the neuralset/exca import error (tribev2 issues #65 and #69).
    "pr67": "tribev2[plotting] @ git+https://github.com/facebookresearch/tribev2.git@refs/pull/67/head",
}

report: dict = {"clip_id": CLIP_ID, "stages": {}, "errors": []}


def save() -> None:
    (OUT / "smoke.json").write_text(json.dumps(report, indent=2, default=str))


def stage(name):
    class _Stage:
        def __enter__(self):
            self.t0 = time.time()

        def __exit__(self, exc_type, exc, tb):
            report["stages"][name] = round(time.time() - self.t0, 2)
            if exc is not None:
                report["errors"].append({"stage": name, "error": "".join(
                    traceback.format_exception(exc_type, exc, tb))[-4000:]})
            save()
            return False

    return _Stage()


def pip_install(spec: str, force: bool = False) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "-q", spec]
    if force:
        cmd.append("--force-reinstall")
    return subprocess.run(cmd, check=False).returncode == 0


def can_import() -> bool:
    code = "import tribev2; from tribev2 import TribeModel"
    return subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def main() -> None:
    with stage("install"):
        route = None
        if pip_install(INSTALLS["main"]) and can_import():
            route = "main"
        elif pip_install(INSTALLS["pr67"], force=True) and can_import():
            route = "pr67"
        report["install_route"] = route
        if route is None:
            raise RuntimeError("tribev2 does not import after both install routes")

    with stage("hf_login"):
        from huggingface_hub import login
        from kaggle_secrets import UserSecretsClient

        login(token=UserSecretsClient().get_secret("HF_TOKEN"))

    import numpy as np
    import torch

    report["torch"] = torch.__version__
    report["cuda"] = torch.version.cuda
    report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    save()

    clip = OUT / f"{CLIP_ID}.mp4"
    with stage("download"):
        urllib.request.urlretrieve(CLIP_URL, clip)

    from tribev2 import TribeModel

    torch.cuda.reset_peak_memory_stats()
    with stage("load_model"):
        model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=str(OUT / "cache"))
    with stage("events"):
        df = model.get_events_dataframe(video_path=str(clip))
        report["event_types"] = df["type"].value_counts().to_dict()
        report["video_seconds"] = float(
            df.loc[df["type"] == "Video", "duration"].max()
        ) if "Video" in set(df["type"]) else None
    with stage("predict"):
        preds, segments = model.predict(events=df)
    preds = np.asarray(preds)
    report["preds_shape"] = list(preds.shape)
    report["n_segments"] = len(segments)
    report["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if report.get("video_seconds"):
        compute = report["stages"]["events"] + report["stages"]["predict"]
        report["compute_s_per_video_s"] = round(compute / report["video_seconds"], 2)
    np.save(OUT / f"preds_{CLIP_ID}.npy", preds.astype(np.float16))
    save()


if __name__ == "__main__":
    try:
        main()
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=2))
        if report["errors"]:
            print("ERRORS:", json.dumps(report["errors"], indent=2)[:4000])
