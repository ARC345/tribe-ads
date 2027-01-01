"""Print the results tables of the README from results/auc.json and results/ablations.json."""

import json
from pathlib import Path


def results_table(tests: list[dict]) -> str:
    lines = [
        "| Label | Region | Test | AUC | 95% interval | Null 95% range | p | Films |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(tests, key=lambda t: (t["label"], not t["primary"])):
        low, high = t["interval_95"]
        null_low, null_high = t["null_95"]
        lines.append(
            f"| {t['label']} | {t['region'].replace('_', ' ')} "
            f"| {'primary' if t['primary'] else 'control'} | {t['auc']:.3f} "
            f"| {low:.3f} to {high:.3f} | {null_low:.3f} to {null_high:.3f} "
            f"| {t['p']:.3f} | {t['films']} |"
        )
    return "\n".join(lines)


HEMISPHERES = {"lh": "left hemisphere", "rh": "right hemisphere"}


def ablations_table(report: dict) -> str:
    lines = [
        "| Label | Region | Seconds or films | AUC | 95% interval | Films |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("face_by_speech", "face_size", "film_groups", "hemispheres"):
        for r in report[key]:
            if r["subset"] == "all seconds":  # in the first table
                continue
            low, high = r["interval_95"]
            lines.append(
                f"| {r['label']} | {r['region']} | {HEMISPHERES.get(r['subset'], r['subset'])} "
                f"| {r['auc']:.3f} | {low:.3f} to {high:.3f} | {r['films']} |"
            )
    return "\n".join(lines)


def differences_table(report: dict) -> str:
    lines = ["| Label | Difference | AUC difference | 95% interval |", "|---|---|---|---|"]
    for r in report["differences"]:
        low, high = r["interval_95"]
        name = f"{r['a']} minus {r['b']}".replace("_", " ")
        lines.append(f"| {r['label']} | {name} | {r['difference']:+.3f} | {low:+.3f} to {high:+.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(results_table(json.loads(Path("results/auc.json").read_text())["tests"]))
    ablations = json.loads(Path("results/ablations.json").read_text())
    print("", ablations_table(ablations), differences_table(ablations), sep="\n\n")
