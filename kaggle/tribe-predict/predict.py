"""TRIBE v2 predictions (video + audio) for the labelled films, on one or two T4 GPUs.

Order: the shortest film first. Each GPU has one worker, and a worker claims the next film
only if the measured speed says that it ends before the time budget. Text is not used,
because the Llama-3.2-3B text encoder is gated.

Speed: 99% of the time goes to V-JEPA 2, which TRIBE v2 runs in float32 (32 s of compute
for each video second on a T4, see results/speed_v1.json). This script runs only V-JEPA 2
under autocast float16. Each worker runs its first windows in both precisions; if the
features differ by more than MAX_ERROR, or if float16 raises an error, the worker goes
back to float32.

Each worker is a new interpreter. The install replaces numpy, so a fork of this process
would mix the old numpy in memory with the new numpy on disk (this stopped version 1).

Outputs in /kaggle/working: preds_<film>.npz (preds: float16, seconds x 20484 vertices;
start: the stimulus time of each row) and predict_<worker>.json.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

OUT = Path("/kaggle/working")
TMP = Path("/tmp/tribe")
TRIBE = (
    "tribev2[plotting] @ git+https://github.com/facebookresearch/tribev2.git"
    "@af58661791a351a448a489042a28f6c37e1c14b7"
)
FILM_URL = "https://archive.org/download/{id}/{id}.mp4"  # the file that was labelled
BUDGET_S = 7 * 3600  # of the 15 GPU hours of week 01
START_RATE = 33.0  # compute seconds for each video second in float32
CHECK_WINDOWS = 4  # windows that each worker runs in both precisions
MAX_ERROR = 0.02  # largest accepted relative error of the features

# (archive.org identifier, labelled seconds), the same as results/labels.meta.json
FILMS = [
    ("Oldsmobi1941_3", 50),
    ("Oldsmobi1941_4", 49),
    ("Oldsmobi1941_5", 50),
    ("TripThe1939", 50),
    ("DefenseC1941", 49),
    ("Oldsmobi1941_2", 49),
    ("Oldsmobi1941", 50),
    ("LuckyStr1948_2", 58),
    ("TimeSave1936", 60),
    ("Cheerios1960", 61),
    ("ExtraEss1938", 61),
    ("FilmMyst1937", 60),
    ("LuckyStr1948", 61),
    ("PartyMag1938", 61),
    ("Nonesuch1934", 61),
    ("SheCaugh1940", 79),
    ("TrueExpe1938", 80),
    ("RoadstoR1950", 180),
    ("RoadstoR1950_2", 180),
    ("Wonderfu1960", 182),
    ("OldsMinu1948", 209),
    ("Televisi1970", 243),
    ("ToMarket1942_2", 277),
    ("Chevrole1937_4", 379),
    ("Corvairi1960", 388),
    ("InMyMerr1932", 388),
    ("Behindth1935", 429),
    ("Adventur1948", 448),
    ("Chevrole1938", 449),
    ("SkyBillb1935", 455),
    ("DowntheG1935", 477),
    ("Chevrole1936_2", 495),
    ("OtherFel1937", 494),
    ("Chevrole1935_3", 499),
]

# The first run (kernel tribe-ads-predict, version 2) predicted the 29 shortest films. This
# version predicts the other 5. Set FIRST = 0 to predict all films.
FIRST = 29


def fits(seconds: float, rate: float, left_s: float) -> bool:
    """True if a film of this length ends in the time that is left, with a 10% margin."""
    return seconds * rate * 1.1 <= left_s


def claim(films, folder: Path, can_run):
    """The first film that no worker has claimed, or None if it does not fit or none is left."""
    for name, seconds in films:
        marker = Path(folder) / name
        if marker.exists():
            continue
        if not can_run(seconds):
            return None
        try:
            marker.touch(exist_ok=False)
        except FileExistsError:  # the other worker was faster
            continue
        return name, seconds
    return None


def relative_error(full: np.ndarray, half: np.ndarray) -> float:
    """Largest relative L2 error over the layers (rows)."""
    full, half = np.asarray(full, np.float64), np.asarray(half, np.float64)
    return float((np.linalg.norm(half - full, axis=1) / np.linalg.norm(full, axis=1)).max())


def precision_ok(full: np.ndarray, half: np.ndarray) -> bool:
    return bool(np.isfinite(half).all()) and relative_error(full, half) <= MAX_ERROR


def use_half_precision(report: dict) -> None:
    """Run V-JEPA 2 under autocast float16, with a check against float32."""
    import torch
    from neuralset.extractors.video import _HFVideoModel

    original = _HFVideoModel.predict_hidden_states
    state = report["precision"] = {"mode": "float16", "errors": [], "float32_windows": 0}

    def features(states) -> np.ndarray:
        # TRIBE v2 averages over the tokens, so compare the token mean of each layer.
        return states[0].float().mean(dim=1).cpu().numpy()

    def predict_hidden_states(self, images, audio=None):
        if "vjepa2" not in self.model_name or state["mode"] == "float32":
            return original(self, images, audio)
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                half = original(self, images, audio)
        except RuntimeError as error:  # includes out of memory
            state["mode"], state["error"] = "float32", str(error)[:500]
            half = None
        if half is None:  # outside the except block, so that the failed run frees its memory
            return original(self, images, audio)
        half_features = features(half)
        if len(state["errors"]) < CHECK_WINDOWS:
            half = half.cpu()  # free the GPU for the float32 run
            full = original(self, images, audio)
            full_features = features(full)
            state["errors"].append(relative_error(full_features, half_features))
            if not precision_ok(full_features, half_features):
                state["mode"] = "float32"
            return full
        if not np.isfinite(half_features).all():
            state["float32_windows"] += 1
            return original(self, images, audio)
        return half.float()

    _HFVideoModel.predict_hidden_states = predict_hidden_states


def predict_film(model, name: str) -> dict:
    import pandas as pd
    from tribev2.demo_utils import get_audio_and_text_events

    clip = TMP / f"{name}.mp4"
    urllib.request.urlretrieve(FILM_URL.format(id=name), clip)
    t0 = time.time()
    event = {"type": "Video", "filepath": str(clip), "start": 0,
             "timeline": "default", "subject": "default"}
    df = get_audio_and_text_events(pd.DataFrame([event]), audio_only=True)
    preds, segments = model.predict(events=df, verbose=False)
    preds = np.asarray(preds)
    if not np.isfinite(preds).all():
        raise RuntimeError(f"{name}: the predictions are not finite")
    start = np.array([s.start for s in segments], np.float64)
    np.savez_compressed(OUT / f"preds_{name}.npz", preds=preds.astype(np.float16), start=start)
    clip.unlink()
    video_s = float(df.loc[df["type"] == "Video", "duration"].sum())
    compute = time.time() - t0
    return {"film": name, "video_s": round(video_s, 2), "rows": len(preds),
            "event_types": df["type"].value_counts().to_dict(),
            "compute_s": round(compute, 1), "rate": round(compute / video_s, 2)}


def work(gpu: int, deadline: float) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)  # before the first import of torch
    report: dict = {"worker": gpu, "films": [], "failed": []}
    path = OUT / f"predict_{gpu}.json"
    try:
        import torch
        from tribev2 import TribeModel

        report["torch"] = torch.__version__
        report["gpu"] = torch.cuda.get_device_name(0)
        use_half_precision(report)
        cache = TMP / f"cache_{gpu}"
        model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=str(cache))
        rate = START_RATE
        while film := claim(FILMS[FIRST:], TMP / "claims",
                            lambda s, rate=rate: fits(s, rate, deadline - time.time())):
            try:
                done = predict_film(model, film[0])
                report["films"].append(done)
                # The first film has the float32 check windows, so its rate is an upper limit.
                rate = done["rate"]
            except Exception:  # noqa: BLE001 (one bad film must not stop the run)
                report["failed"].append({"film": film[0], "error": traceback.format_exc()[-3000:]})
                if len(report["failed"]) >= 3:
                    break
            report["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            path.write_text(json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
    except Exception:
        report["failed"].append({"film": None, "error": traceback.format_exc()[-3000:]})
        raise
    finally:
        path.write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)


def pip_install(*specs: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *specs], check=True)


def run_workers(script: Path, gpus: int, deadline: float) -> list[int]:
    """Run one worker for each GPU, each in a new interpreter. Returns the exit codes."""
    workers = [
        subprocess.Popen([sys.executable, str(script), "--worker", str(gpu), str(deadline)])
        for gpu in range(gpus)
    ]
    return [w.wait() for w in workers]


def main() -> None:
    deadline = time.time() + BUDGET_S
    (TMP / "claims").mkdir(parents=True, exist_ok=True)
    pip_install(TRIBE)
    query = "import torch; print(torch.__version__.split('+')[0], torch.cuda.device_count())"
    version, gpus = subprocess.check_output([sys.executable, "-c", query], text=True).split()
    pip_install(f"torchaudio=={version}")  # the image has a version for another torch
    script = Path(main.__code__.co_filename)  # Kaggle runs this in a notebook, maybe no __file__
    print("worker exit codes:", run_workers(script, int(gpus), deadline), flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    if not list(OUT.glob("preds_*.npz")):
        raise SystemExit("no film has predictions")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        gpu_arg, deadline_arg = sys.argv[sys.argv.index("--worker") + 1:][:2]
        work(int(gpu_arg), float(deadline_arg))
    else:
        main()
