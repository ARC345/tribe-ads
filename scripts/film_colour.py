"""Is each labelled film in colour or black and white? Writes results/colour.json.

It reads the key frames of each film in data/films/ (tribe_ads.labels downloads them). The
measure is the spread of the two colour channels (CIELAB a and b) inside a frame. A tinted
black-and-white print has one hue, so its spread stays low. The film value is the median
over the frames.
"""

import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from tribe_ads.labels import ffmpeg_exe

FILMS = Path("data/films")
SIZE = 160, 120
COLOUR_MIN = 3.0  # see "values" in results/colour.json: no film is near this limit


def chroma_spread(frame: np.ndarray) -> float:
    """Standard deviation of the colour (a and b together) over the pixels of a BGR frame."""
    lab = cv2.cvtColor(frame.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    return float(np.sqrt(lab[..., 1].var() + lab[..., 2].var()))


def key_frames(path: Path) -> np.ndarray:
    width, height = SIZE
    cmd = [ffmpeg_exe(), "-loglevel", "error", "-threads", "1", "-skip_frame", "nokey"]
    cmd += ["-i", str(path), "-vf", f"scale={width}:{height}", "-fps_mode", "passthrough"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def film_value(film: str) -> float:
    cv2.setNumThreads(1)
    return float(np.median([chroma_spread(f) for f in key_frames(FILMS / f"{film}.mp4")]))


def main() -> None:
    films = list(json.loads(Path("results/labels.meta.json").read_text())["per_film"])
    with ProcessPoolExecutor() as pool:
        values = dict(zip(films, pool.map(film_value, films), strict=True))
    report = {
        "measure": "median over key frames of the spread of CIELAB a and b inside a frame",
        "colour_min": COLOUR_MIN,
        "colour": [f for f in films if values[f] >= COLOUR_MIN],
        "values": {f: round(v, 2) for f, v in values.items()},
    }
    Path("results/colour.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
