"""Make the figures of the README and the report from the files in results/."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from tribe_ads.analysis import load_films

OUT = Path("results/figures")
INK, MUTED, GRID, NULL = "#191919", "#666666", "#e6e6e6", "#dcdcdc"
COLOURS = {"face": "#257de0", "speech": "#f47230",
           "visual_control": "#00b894", "auditory_control": "#6a4ce2"}
NAMES = {"face": "Face region (FFC)", "speech": "Speech region (A5, STS)",
         "visual_control": "V1 (control)", "auditory_control": "A1 (control)"}
TITLES = {"face": "Seconds with a face", "speech": "Seconds with speech"}
MIN_CLASS = 20  # seconds of each class that the example film needs
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titlelocation": "left",
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def example_film(tests: dict, films: dict) -> str:
    """The film whose two AUCs are nearest to the overall values, so it is not the best case."""
    def enough(f):
        positive = (f.label & f.keep).sum()
        return min(positive, f.keep.sum() - positive) >= MIN_CLASS

    names = [n for n in films["face"] if all(enough(films[r][n]) for r in films)]
    return min(names, key=lambda n: sum(
        abs(tests[r, r]["per_film"][n] - tests[r, r]["auc"]) for r in films))


def spans(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of true seconds."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(int(a), int(b - a)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def time_course(tests: dict, films: dict) -> None:
    name = example_film(tests, films)
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, layout="constrained")
    for ax, region in zip(axes, films, strict=True):
        film = films[region][name]
        low, high = film.score.min(), film.score.max()
        margin = 0.06 * (high - low)
        ax.set_ylim(low - margin, high + margin)
        for start, length in spans(film.label):
            ax.axvspan(start, start + length, color=NULL, lw=0)
        ax.plot(np.arange(len(film.score)) + 0.5, film.score, color=COLOURS[region], lw=1.6)
        ax.set_title(f"{NAMES[region]}: AUC {tests[region, region]['per_film'][name]:.2f}"
                     f" in this film ({tests[region, region]['auc']:.2f} over all films)")
        ax.set_ylabel("Predicted response")
        ax.legend([Patch(color=NULL)], [TITLES[region]], loc="lower right",
                  bbox_to_anchor=(1, 1), frameon=False, borderaxespad=0)
    axes[-1].set_xlabel(f"Time in the film {name} (s)")
    axes[-1].set_xlim(0, len(film.score))
    fig.savefig(OUT / "time_course.png")


def auc_chart(tests: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.7), sharex=True, sharey=True,
                             layout="constrained")
    order = list(NAMES)[::-1]
    for ax, label in zip(axes, TITLES, strict=True):
        for y, region in enumerate(order):
            t = tests[region, label]
            low, high = t["null_95"]
            ax.barh(y, high - low, left=low, height=0.6, color=NULL, lw=0)
            ax.plot(t["interval_95"], [y, y], color=COLOURS[region], lw=2)
            ax.plot(t["auc"], y, "o", ms=8, color=COLOURS[region], mew=2,
                    mfc=COLOURS[region] if t["primary"] else "white")
            ax.annotate(f"{t['auc']:.2f}", (t["auc"], y), (0, 8), textcoords="offset points",
                        ha="center", fontsize=8)
        ax.axvline(0.7, color=MUTED, lw=1, ls="--")
        ax.set_yticks(range(len(order)), [NAMES[r] for r in order], color=INK)
        ax.set_ylim(-0.6, len(order) - 0.3)
        ax.set_title(TITLES[label])
        ax.set_xlabel("AUC of the predicted response")
    handles = [Line2D([], [], marker="o", ms=7, lw=2, color=MUTED),
               Line2D([], [], marker="o", ms=7, lw=2, color=MUTED, mfc="white", mew=1.5),
               Patch(color=NULL), Line2D([], [], color=MUTED, lw=1, ls="--")]
    fig.legend(handles, ["Primary test, 95% interval", "Control, 95% interval",
                         "Shift null, 95% range", "Target (0.7)"],
               loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(OUT / "auc.png")


def lag_chart(lags: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True, layout="constrained")
    for ax, label in zip(axes, TITLES, strict=True):
        ax.axhline(0.5, color=MUTED, lw=1)
        ax.axvline(0, color=GRID, lw=1, zorder=0)
        for row in lags:
            if row["label"] == label:
                x = [int(k) for k in row["auc"]]
                ax.plot(x, list(row["auc"].values()), color=COLOURS[row["region"]], lw=2,
                        marker="o", ms=4, label=NAMES[row["region"]])
        ax.set_title(TITLES[label])
        ax.set_xlabel("Response time minus label time (s)")
        ax.set_xticks(range(-5, 6))
    axes[0].set_ylabel("AUC")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4,
               frameon=False)
    fig.savefig(OUT / "lags.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tests = {(t["region"], t["label"]): t
             for t in json.loads(Path("results/auc.json").read_text())["tests"]}
    series, labels = (pq.read_table(f"results/{n}.parquet") for n in ("roi_series", "labels"))
    time_course(tests, {r: load_films(series, labels, r, r) for r in ("face", "speech")})
    auc_chart(tests)
    lag_chart(json.loads(Path("results/ablations.json").read_text())["lags"])


if __name__ == "__main__":
    main()
