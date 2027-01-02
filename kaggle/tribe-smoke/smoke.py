"""Smoke run of TRIBE v2 on one public-domain Prelinger ad (Kaggle GPU).

It records: the install route, versions, GPU, peak VRAM, time for each stage,
and the prediction shape, in /kaggle/working/smoke.json and in the log. It saves
the predictions as float16 in /kaggle/working/preds_<id>_<run>.npy.

This version runs the ad with text ("avt"). The result with video + audio only is in
results/smoke_v6.json and results/preds/. The run needs a Kaggle secret named HF_TOKEN with
access to meta-llama/Llama-3.2-3B. The script checks this before the slow install, so a bad
secret costs seconds of GPU time. The token is never printed.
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
LLAMA_URL = "https://huggingface.co/meta-llama/Llama-3.2-3B/resolve/main/config.json"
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
    with stage("hf_secret"):
        from kaggle_secrets import UserSecretsClient

        # huggingface_hub reads this variable. Do not import it before the install.
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    with stage("llama_access"):
        headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
        with urllib.request.urlopen(urllib.request.Request(LLAMA_URL, headers=headers)) as r:
            report["llama_access"] = r.status

    with stage("install"):
        route = None
        if pip_install(INSTALLS["main"]) and can_import():
            route = "main"
        elif pip_install(INSTALLS["pr67"], force=True) and can_import():
            route = "pr67"
        report["install_route"] = route
        if route is None:
            raise RuntimeError("tribev2 does not import after both install routes")
        # tribev2 changes torch, but the torchaudio of the Kaggle image stays and does not load.
        version = subprocess.check_output(
            [sys.executable, "-c", "import torch; print(torch.__version__.split('+')[0])"],
            text=True,
        ).strip()
        if not pip_install(f"torchaudio=={version}"):
            raise RuntimeError(f"torchaudio {version} does not install")
        subprocess.run([sys.executable, "-c", "import torchaudio"], check=True)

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

    with stage("load_model"):
        model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=str(OUT / "cache"))

    def run(name, get_events):
        """Time one set of modalities and record it in report["runs"][name]."""
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with stage(f"{name}_events"):
            df = get_events()
        with stage(f"{name}_predict"):
            preds, segments = model.predict(events=df)
        preds = np.asarray(preds)
        seconds = float(df.loc[df["type"] == "Video", "duration"].sum())
        compute = report["stages"][f"{name}_events"] + report["stages"][f"{name}_predict"]
        report.setdefault("runs", {})[name] = {
            "event_types": df["type"].value_counts().to_dict(),
            "video_seconds": seconds,
            "preds_shape": list(preds.shape),
            "n_segments": len(segments),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "compute_s_per_video_s": round(compute / seconds, 2),
        }
        np.save(OUT / f"preds_{CLIP_ID}_{name}.npy", preds.astype(np.float16))
        save()

    run("avt", lambda: model.get_events_dataframe(video_path=str(clip)))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # The stage wrapper has recorded the error. Fail only if no run gave a result.
        if not report.get("runs"):
            raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=2))
        if report["errors"]:
            print("ERRORS:", json.dumps(report["errors"], indent=2)[:4000])
