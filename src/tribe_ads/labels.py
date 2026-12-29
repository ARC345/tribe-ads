"""Face and speech labels for each second of each film.

Face: YuNet (OpenCV) on frames sampled at 2 fps. Speech: Silero VAD on 16 kHz mono audio,
and the word times of the Whisper transcripts that archive.org publishes. Each speech
source fails on some films, so `speech_sure` marks the seconds where the two agree.
The table keeps the raw scores, so a later step can change the thresholds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
import pyarrow as pa
import pyarrow.parquet as pq

from tribe_ads.agreement import word_share
from tribe_ads.catalog import select_subset

FPS = 2
WIDTH, HEIGHT = 640, 480
RATE = 16_000
WINDOW, CONTEXT = 512, 64  # Silero VAD frame sizes at 16 kHz

FACE_SCORE_MIN = 0.7  # chosen on the check sample: see results/label_check/README.md
FACE_HEIGHT_MIN = 0.05  # smaller faces (share of the frame height) are ignored
SPEECH_PROB_MIN = 0.5  # window probability that counts as speech
SPEECH_SHARE_MIN = 0.5  # share of the second that must be speech

MODELS = {
    "yunet": (
        (
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
            "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/"
            "face_detection_yunet_2023mar.onnx"
        ),
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "silero": (
        (
            "https://raw.githubusercontent.com/snakers4/silero-vad/v6.0/"
            "src/silero_vad/data/silero_vad.onnx"
        ),
        "597d30b3ec076608d059477bb14cfeffdf951bf5cae370d38f65d33bbfe82004",
    ),
}
FILM_URL = "https://archive.org/download/{id}/{id}.mp4"
WHISPER_URL = "https://archive.org/download/{id}/{id}_whisper_asr.json"
SCHEMA = pa.schema(
    [
        ("film", pa.string()),
        ("second", pa.int32()),
        ("face_score", pa.float32()),
        ("face_height", pa.float32()),
        ("speech_share", pa.float32()),
        ("word_share", pa.float32()),
        ("face", pa.bool_()),
        ("speech", pa.bool_()),
        ("speech_words", pa.bool_()),
        ("speech_sure", pa.bool_()),
    ]
)


def ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def check_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"{path}: sha256 is {digest}, expected {expected}")


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, part)
    part.replace(path)


def ensure_models(folder: Path) -> dict[str, Path]:
    """Download the two detectors if they are absent, and check their hashes."""
    paths = {}
    for name, (url, sha) in MODELS.items():
        path = Path(folder) / f"{name}.onnx"
        if not path.exists():
            _download(url, path)
        check_sha256(path, sha)
        paths[name] = path
    return paths


def read_frames(path: Path):
    """Yield BGR frames at FPS, scaled to WIDTH x HEIGHT."""
    cmd = [ffmpeg_exe(), "-loglevel", "error", "-i", str(path), "-vf"]
    cmd += [f"fps={FPS},scale={WIDTH}:{HEIGHT}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    size = WIDTH * HEIGHT * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while len(raw := proc.stdout.read(size)) == size:
            yield np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, 3)
    if proc.returncode:
        raise RuntimeError(f"ffmpeg could not decode the video of {path}")


def read_audio(path: Path) -> np.ndarray:
    """Mono float32 audio at 16 kHz. A film with no audio track gives an empty array."""
    probe = subprocess.run(
        [ffmpeg_exe(), "-i", str(path)], check=False, capture_output=True, text=True
    )
    if "Audio:" not in probe.stderr:
        return np.zeros(0, np.float32)
    cmd = [ffmpeg_exe(), "-loglevel", "error", "-i", str(path)]
    cmd += ["-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.float32)


def detect_faces(frames, model: Path) -> list[list[tuple[float, float]]]:
    """For each frame, (score, height as a share of the frame) of each detected face."""
    detector = cv2.FaceDetectorYN.create(str(model), "", (WIDTH, HEIGHT), 0.3, 0.3, 500)
    out = []
    for frame in frames:
        found = detector.detect(frame)[1]
        out.append([] if found is None else [(float(f[14]), float(f[3]) / HEIGHT) for f in found])
    return out


def speech_probabilities(audio: np.ndarray, model: Path) -> np.ndarray:
    """Silero VAD speech probability for each 32 ms window."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    n = int(np.ceil(len(audio) / WINDOW))
    padded = np.zeros(CONTEXT + n * WINDOW, np.float32)
    padded[CONTEXT : CONTEXT + len(audio)] = audio
    state = np.zeros((2, 1, 128), np.float32)
    rate = np.array(RATE, np.int64)
    prob = np.zeros(n)
    for i in range(n):
        chunk = padded[i * WINDOW : (i + 1) * WINDOW + CONTEXT][None]
        out, state = session.run(None, {"input": chunk, "state": state, "sr": rate})
        prob[i] = out[0, 0]
    return prob


def faces_per_second(detections, fps: int, n_seconds: int) -> list[dict]:
    """The best face of each second, without the faces under FACE_HEIGHT_MIN."""
    rows = []
    for second in range(n_seconds):
        faces = [f for d in detections[second * fps : (second + 1) * fps] for f in d]
        faces = [f for f in faces if f[1] >= FACE_HEIGHT_MIN]
        score, height = max(faces, default=(0.0, 0.0))
        rows.append({"face_score": score, "face_height": height})
    return rows


def speech_per_second(prob: np.ndarray, n_seconds: int) -> np.ndarray:
    """Share of each second that lies in windows with speech."""
    is_speech = np.repeat(np.asarray(prob) >= SPEECH_PROB_MIN, WINDOW)[: n_seconds * RATE]
    padded = np.zeros(n_seconds * RATE)
    padded[: len(is_speech)] = is_speech
    return padded.reshape(n_seconds, RATE).mean(axis=1)


def label_film(path: Path, film: str, models: dict[str, Path]) -> list[dict]:
    """One row for each whole second of the film."""
    detections = detect_faces(read_frames(path), models["yunet"])
    n_seconds = len(detections) // FPS
    faces = faces_per_second(detections, FPS, n_seconds)
    share = speech_per_second(speech_probabilities(read_audio(path), models["silero"]), n_seconds)
    return [
        {
            "film": film,
            "second": s,
            **faces[s],
            "speech_share": float(share[s]),
            "face": faces[s]["face_score"] >= FACE_SCORE_MIN,
            "speech": bool(share[s] >= SPEECH_SHARE_MIN),
        }
        for s in range(n_seconds)
    ]


def transcript_words(transcript: dict) -> list[tuple[float, float]]:
    """(start, end) of each word. Whisper tokens with no letter or digit are not words."""
    return [
        (w["start"], w["end"])
        for segment in transcript["data"]["segments"]
        for w in segment.get("words", [])
        if any(c.isalnum() for c in w["word"])
    ]


def add_words(rows: list[dict], words: list[tuple[float, float]]) -> list[dict]:
    """Add the Whisper speech label and the agreement of the two speech labels."""
    share = word_share(words, len(rows))
    for row, value in zip(rows, share, strict=True):
        row["word_share"] = float(value)
        row["speech_words"] = bool(value >= SPEECH_SHARE_MIN)
        row["speech_sure"] = row["speech"] == row["speech_words"]
    return rows


def _job(args) -> list[dict]:
    film, folder, models = args
    cv2.setNumThreads(1)
    path = Path(folder) / f"{film}.mp4"
    if not path.exists():
        _download(FILM_URL.format(id=film), path)
    transcript = Path(folder) / f"{film}.whisper.json"
    if not transcript.exists():
        _download(WHISPER_URL.format(id=film), transcript)
    words = transcript_words(json.loads(transcript.read_text()))
    return add_words(label_film(path, film, models), words)


def load_subset(catalog: Path, max_seconds: float) -> list[str]:
    with Path(catalog).open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["runtime_s"] = float(row["runtime_s"]) if row["runtime_s"] else None
    return [r["identifier"] for r in select_subset(rows, max_seconds)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="results/catalog.csv")
    parser.add_argument("--max-seconds", type=float, default=7200)
    parser.add_argument("--films", default="data/films", help="cache folder for the mp4 files")
    parser.add_argument("--models", default="data/models")
    parser.add_argument("--out", default="results/labels.parquet")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    films = load_subset(args.catalog, args.max_seconds)
    models = ensure_models(Path(args.models))
    with ProcessPoolExecutor(args.workers) as pool:
        per_film = list(pool.map(_job, [(f, args.films, models) for f in films]))
    rows = [r for film_rows in per_film for r in film_rows]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out)
    meta = {
        "films": len(films),
        "seconds": len(rows),
        "face_seconds": sum(r["face"] for r in rows),
        "speech_seconds": sum(r["speech"] for r in rows),
        "speech_words_seconds": sum(r["speech_words"] for r in rows),
        "speech_sure_seconds": sum(r["speech_sure"] for r in rows),
        "speech_sure_and_speech_seconds": sum(r["speech_sure"] and r["speech"] for r in rows),
        "thresholds": {
            "face_score_min": FACE_SCORE_MIN,
            "face_height_min": FACE_HEIGHT_MIN,
            "speech_prob_min": SPEECH_PROB_MIN,
            "speech_share_min": SPEECH_SHARE_MIN,
        },
        "models": {name: {"url": u, "sha256": s} for name, (u, s) in MODELS.items()},
        "per_film": {
            f: {
                "seconds": len(r),
                "face": sum(x["face"] for x in r),
                "speech": sum(x["speech"] for x in r),
                "speech_sure": sum(x["speech_sure"] for x in r),
            }
            for f, r in zip(films, per_film, strict=True)
        },
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if isinstance(v, int)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
