import csv
import json
from pathlib import Path

import pytest

from tribe_ads.catalog import parse_runtime, select_subset, to_rows, write_csv

FIXTURE = Path(__file__).parent / "fixtures" / "prelinger_advertising.json"


def _docs():
    return json.loads(FIXTURE.read_text())["response"]["docs"]


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        ("15:15", 915.0),
        ("1:00", 60.0),
        (":47", 47.0),
        ("1:02:03", 3723.0),
        ("1 reel", None),
        ("2", None),
        (None, None),
        ("", None),
        (["0:58"], 58.0),
    ],
)
def test_parse_runtime(value, seconds):
    assert parse_runtime(value) == seconds


def test_to_rows_keeps_only_public_domain():
    rows = to_rows(_docs())
    ids = {r["identifier"] for r in rows}
    assert "1119OldsMinuteMovies" not in ids  # no licence URL
    assert "0707PassengerCarScreenAds" not in ids
    assert "Chevrole1954" in ids
    assert all("publicdomain" in r["licenseurl"] for r in rows)


def test_to_rows_adds_runtime_seconds():
    rows = {r["identifier"]: r for r in to_rows(_docs())}
    assert rows["Chevrole1954"]["runtime_s"] == 915.0
    assert rows["Chevrole1937_2"]["runtime_s"] is None


def test_select_subset_shortest_first_within_budget():
    rows = to_rows(_docs())
    chosen = select_subset(rows, max_seconds=200)
    secs = [r["runtime_s"] for r in chosen]
    assert secs == sorted(secs)
    assert sum(secs) <= 200
    assert all(s is not None for s in secs)
    # the next shortest item would pass the budget
    rest = sorted(
        (r for r in rows if r["runtime_s"] is not None and r not in chosen),
        key=lambda r: (r["runtime_s"], r["identifier"]),
    )
    assert not rest or sum(secs) + rest[0]["runtime_s"] > 200


def test_select_subset_ties_break_by_identifier():
    rows = [
        {"identifier": "b", "runtime_s": 47.0},
        {"identifier": "a", "runtime_s": 47.0},
        {"identifier": "c", "runtime_s": None},
    ]
    assert [r["identifier"] for r in select_subset(rows, 100)] == ["a", "b"]


def test_write_csv_round_trip(tmp_path):
    rows = to_rows(_docs())
    out = tmp_path / "catalog.csv"
    write_csv(rows, out)
    with out.open() as f:
        back = list(csv.DictReader(f))
    assert len(back) == len(rows)
    assert set(back[0]) == {"identifier", "title", "year", "runtime", "runtime_s", "licenseurl"}
