"""Compare the detector labels with the visual face check and with Whisper word times.

Writes results/label_check/agreement.json from results/labels.parquet.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from tribe_ads.agreement import agreement

LEVELS = ("human", "drawn", "unclear", "none")
SWEEP = (0.5, 0.6, 0.7, 0.8, 0.9)


def main():
    rows = pq.read_table("results/labels.parquet").to_pylist()
    by_key = {(r["film"], r["second"]): r for r in rows}

    with open("results/label_check/face_visual.csv", newline="") as f:
        checked = list(csv.DictReader(f))
    checked_rows = [by_key[r["film"], int(r["second"])] for r in checked]
    detected = [r["face"] for r in checked_rows]
    seen = [r["face_visual"] for r in checked]
    clear = [i for i, v in enumerate(seen) if v != "unclear"]
    sweep = {
        str(t): {
            v: sum(r["face_score"] >= t for r, s in zip(checked_rows, seen, strict=True) if s == v)
            for v in LEVELS
        }
        for t in SWEEP
    }

    films = sorted({r["film"] for r in rows})
    vad, whisper, per_film = [], [], {}
    for film in films:
        film_rows = [r for r in rows if r["film"] == film]
        a = [r["speech"] for r in film_rows]
        b = [r["speech_words"] for r in film_rows]
        vad += a
        whisper += b
        per_film[film] = round(float(np.mean(np.array(a) == np.array(b))), 3)

    result = {
        "face": {
            "reference": "visual check by an AI agent, 300 random seconds",
            "seconds_by_visual_label": {v: seen.count(v) for v in LEVELS},
            "detected_by_score_threshold": sweep,
            "human_vs_rest_without_unclear": agreement(
                [detected[i] for i in clear], [seen[i] == "human" for i in clear]
            ),
        },
        "speech": {
            "reference": "archive.org Whisper small.en word times (a model, not ground truth)",
            "vad_vs_whisper": agreement(vad, whisper),
            "agreement_per_film": per_film,
        },
    }
    Path("results/label_check/agreement.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
