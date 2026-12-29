"""Agreement between two sets of labels for each second."""

from __future__ import annotations

import numpy as np


def _ratio(a: float, b: float) -> float | None:
    return round(float(a / b), 3) if b else None


def agreement(predicted, reference) -> dict:
    """Confusion counts, precision, recall, raw agreement and Cohen's kappa."""
    p, r = np.asarray(predicted, bool), np.asarray(reference, bool)
    tp, fp = int((p & r).sum()), int((p & ~r).sum())
    fn, tn = int((~p & r).sum()), int((~p & ~r).sum())
    n = len(p)
    same = (tp + tn) / n
    chance = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "agreement": round(same, 3),
        "kappa": _ratio(same - chance, 1 - chance),
    }


def word_share(words, n_seconds: int, step: float = 0.01) -> np.ndarray:
    """Share of each second that at least one (start, end) word interval covers."""
    per_second = round(1 / step)
    covered = np.zeros(n_seconds * per_second, bool)
    for start, end in words:
        covered[round(start * per_second) : round(end * per_second)] = True
    return covered.reshape(n_seconds, per_second).mean(axis=1)
