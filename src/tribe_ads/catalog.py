"""Catalogue of public-domain Prelinger advertising films on archive.org."""

from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

SEARCH_URL = "https://archive.org/advancedsearch.php"
QUERY = "collection:prelinger AND subject:advertising"
FIELDS = ["identifier", "title", "year", "runtime", "licenseurl"]
CSV_FIELDS = ["identifier", "title", "year", "runtime", "runtime_s", "licenseurl"]


def fetch_items(rows: int = 500, timeout: float = 60.0) -> list[dict]:
    """Return the search result documents from the archive.org API."""
    params = [("q", QUERY), ("rows", str(rows)), ("output", "json")]
    params += [("fl[]", f) for f in FIELDS]
    url = f"{SEARCH_URL}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)["response"]["docs"]


def parse_runtime(value) -> float | None:
    """Seconds from an archive.org runtime string, or None if the format is unclear.

    Known formats: "M:SS", "MM:SS", ":SS", "H:MM:SS". Values such as "1 reel"
    or a bare number ("2") have no clear unit, so they give None.
    """
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    text = str(value).strip()
    if ":" not in text:
        return None
    parts = text.split(":")
    try:
        numbers = [int(p) if p else 0 for p in parts]
    except ValueError:
        return None
    seconds = 0
    for number in numbers:
        seconds = seconds * 60 + number
    return float(seconds)


def to_rows(items: list[dict]) -> list[dict]:
    """Keep the public-domain items and add runtime_s."""
    rows = []
    for item in items:
        licence = str(item.get("licenseurl") or "")
        if "publicdomain" not in licence:
            continue
        rows.append(
            {
                "identifier": item["identifier"],
                "title": item.get("title", ""),
                "year": item.get("year"),
                "runtime": item.get("runtime"),
                "runtime_s": parse_runtime(item.get("runtime")),
                "licenseurl": licence,
            }
        )
    return rows


def select_subset(rows: list[dict], max_seconds: float) -> list[dict]:
    """Shortest films first until the next film would pass max_seconds."""
    known = sorted(
        (r for r in rows if r["runtime_s"] is not None),
        key=lambda r: (r["runtime_s"], r["identifier"]),
    )
    chosen, total = [], 0.0
    for row in known:
        if total + row["runtime_s"] > max_seconds:
            break
        chosen.append(row)
        total += row["runtime_s"]
    return chosen


def write_csv(rows: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in CSV_FIELDS})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/catalog.csv")
    args = parser.parse_args(argv)
    items = fetch_items()
    rows = to_rows(items)
    out = Path(args.out)
    write_csv(rows, out)
    meta = {
        "query": QUERY,
        "fetched": date.today().isoformat(),
        "items_found": len(items),
        "public_domain_items": len(rows),
        "items_with_runtime": sum(r["runtime_s"] is not None for r in rows),
        "total_runtime_s": sum(r["runtime_s"] or 0 for r in rows),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
