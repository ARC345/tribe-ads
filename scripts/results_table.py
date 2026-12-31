"""Print the results table of the README from results/auc.json."""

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


if __name__ == "__main__":
    print(results_table(json.loads(Path("results/auc.json").read_text())["tests"]))
