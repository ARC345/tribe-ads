"""Speed test of TRIBE v2 (video + audio) on three short public-domain Prelinger ads.

The model loads once. Clip 1 includes the one-time download and setup of the feature
models; clips 2 and 3 show the speed with everything loaded. Results: /kaggle/working/speed.json.
No gated model and no secret are needed.

Based on kaggle/tribe-smoke/smoke.py:

It records: the install route, versions, GPU, peak VRAM, time for each stage,
and the prediction shape, in /kaggle/working/smoke.json and in the log. It saves
the predictions as float16 in /kaggle/working/preds_<id>_<run>.npy.

Two runs: "av" (video + audio, no gated model) and then "avt" (with text). TRIBE v2
fills a missing modality with zeros. The "avt" run needs a Kaggle secret named HF_TOKEN
with access to meta-llama/Llama-3.2-3B. If it fails, the "av" result stays. The token
is never printed.
"""

import json
import os
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

OUT = Path("/kaggle/working")
CLIPS = ["Oldsmobi1941_5", "Oldsmobi1941_3", "FilmMyst1937"]  # 47 s, 47 s, 60 s (results/catalog.csv)
INSTALLS = {
    "main": "tribev2[plotting] @ git+https://github.com/facebookresearch/tribev2.git",
    # Community fix for the neuralset/exca import error (tribev2 issues #65 and #69).
    "pr67": "tribev2[plotting] @ git+https://github.com/facebookresearch/tribev2.git@refs/pull/67/head",
}

report: dict = {"clips": CLIPS, "stages": {}, "errors": []}


def save() -> None:
    (OUT / "speed.json").write_text(json.dumps(report, indent=2, default=str))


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


def mp4_url(identifier: str) -> str:
    """URL of the h.264 MP4 file of an archive.org item."""
    with urllib.request.urlopen(f"https://archive.org/metadata/{identifier}", timeout=60) as r:
        files = json.load(r)["files"]
    mp4 = [f for f in files if f["name"].endswith(".mp4") and f.get("format") == "h.264"]
    mp4 = mp4 or [f for f in files if f["name"].endswith(".mp4")]
    name = min(mp4, key=lambda f: int(f.get("size", 0)))["name"]
    return f"https://archive.org/download/{identifier}/{urllib.parse.quote(name)}"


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
        version = subprocess.check_output(
            [sys.executable, "-c", "import torch; print(torch.__version__.split('+')[0])"],
            text=True,
        ).strip()
        if not pip_install(f"torchaudio=={version}"):
            raise RuntimeError(f"torchaudio {version} does not install")
        subprocess.run([sys.executable, "-c", "import torchaudio"], check=True)

    import numpy as np
    import pandas as pd
    import torch
    from tribev2 import TribeModel
    from tribev2.demo_utils import get_audio_and_text_events

    report["torch"] = torch.__version__
    report["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    save()

    with stage("load_model"):
        model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=str(OUT / "cache"))

    for index, identifier in enumerate(CLIPS, start=1):
        clip = OUT / f"{identifier}.mp4"
        with stage(f"download_{index}"):
            urllib.request.urlretrieve(mp4_url(identifier), clip)
        torch.cuda.reset_peak_memory_stats()
        event = {"type": "Video", "filepath": str(clip), "start": 0,
                 "timeline": "default", "subject": "default"}
        with stage(f"events_{index}"):
            df = get_audio_and_text_events(pd.DataFrame([event]), audio_only=True)
        with stage(f"predict_{index}"):
            preds, _ = model.predict(events=df)
        seconds = float(df.loc[df["type"] == "Video", "duration"].sum())
        compute = report["stages"][f"events_{index}"] + report["stages"][f"predict_{index}"]
        report.setdefault("runs", []).append({
            "clip": identifier,
            "order": index,
            "video_seconds": round(seconds, 2),
            "preds_shape": list(np.asarray(preds).shape),
            "compute_s": round(compute, 1),
            "compute_s_per_video_s": round(compute / seconds, 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        })
        save()


if __name__ == "__main__":
    try:
        main()
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=2))
        if report["errors"]:
            print("ERRORS:", json.dumps(report["errors"], indent=2)[:4000])
