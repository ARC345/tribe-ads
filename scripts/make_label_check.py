"""Draw 300 random seconds (5 min) and make contact sheets for a blind face check.

The sheets show the two frames that the detector saw in each second. They do not show
the detector output. Writes results/label_check/sample.csv and data/label_check/*.jpg.
"""

import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from tribe_ads.labels import FPS, read_frames

N, SEED, PER_SHEET, COLUMNS = 300, 0, 30, 5
SHEETS = Path("data/label_check")


def film_frames(job):
    film, seconds = job
    wanted = {s * FPS + k for s in seconds for k in range(FPS)}
    frames = {}
    for i, frame in enumerate(read_frames(Path(f"data/films/{film}.mp4"))):
        if i in wanted:
            frames[i] = cv2.resize(frame, (240, 180), interpolation=cv2.INTER_AREA)
    return film, frames


def main():
    per_film = json.loads(Path("results/labels.meta.json").read_text())["per_film"]
    population = [(f, s) for f, v in per_film.items() for s in range(v["seconds"])]
    sample = sorted(random.Random(SEED).sample(population, N))
    out = Path("results/label_check/sample.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["n", "film", "second"])
        writer.writerows([n, film, second] for n, (film, second) in enumerate(sample))

    jobs = {}
    for film, second in sample:
        jobs.setdefault(film, []).append(second)
    with ProcessPoolExecutor(4) as pool:
        frames = dict(pool.map(film_frames, jobs.items()))

    SHEETS.mkdir(parents=True, exist_ok=True)
    for start in range(0, N, PER_SHEET):
        tiles = []
        for n in range(start, min(start + PER_SHEET, N)):
            film, second = sample[n]
            pair = np.hstack([frames[film][second * FPS + k] for k in range(FPS)])
            tile = cv2.copyMakeBorder(pair, 22, 4, 3, 3, cv2.BORDER_CONSTANT, value=(255,) * 3)
            cv2.putText(tile, str(n), (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
            tiles.append(tile)
        rows = [np.hstack(tiles[i : i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
        cv2.imwrite(str(SHEETS / f"sheet_{start // PER_SHEET:02d}.jpg"), np.vstack(rows))


if __name__ == "__main__":
    main()
