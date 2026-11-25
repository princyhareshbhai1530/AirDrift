"""Dashboard export: sealed-test rule, provenance, stations, dates, and no hardcoded results in the UI."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src.export_dashboard import NORTH_TO_SOUTH, Exporter
from src.utils import PROJECT_ROOT, load_config

DASH = PROJECT_ROOT / "dashboard"


@pytest.fixture(scope="module")
def sealed(tmp_path_factory):
    cfg = load_config()
    if not (PROJECT_ROOT / "results/REAL_UCI/h1_selections.csv").exists() or not list((PROJECT_ROOT / "data/raw").rglob("PRSA_Data_*.csv")):
        pytest.skip("pipeline outputs or raw data not available")
    if not (PROJECT_ROOT / "results/REAL_UCI/predictions_h2_b1.csv.gz").exists():
        pytest.skip("per-row predictions not available")
    out = tmp_path_factory.mktemp("sealed")
    ex = Exporter(cfg, out, manifest=out / "no_manifest.json", skip_pytest=True)
    read = []
    orig = ex.csv
    ex.csv = lambda n: (read.append(n), orig(n))[1]
    ex.run()
    return out, read


def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def test_sealed_export_has_no_test_period_values(sealed):
    out, read = sealed
    assert json.loads((out / "manifest.json").read_text(encoding="utf-8"))["sealed"] is True
    assert not [n for n in read if "final_test" in n]
    t = json.loads((out / "tape_daily.json").read_text(encoding="utf-8"))
    assert max(t["dates"]) < "2016-07-01" and min(t["test_dates"]) == "2016-07-01"
    assert all(len(s["mean"]) == len(t["dates"]) for s in t["stations"])
    for p in out.glob("*.json"):
        assert "Locked test" not in p.read_text(encoding="utf-8") or p.name == "audit.json", p.name


def test_values_have_sources_that_exist(sealed):
    out, _ = sealed
    n = 0
    for p in out.glob("*.json"):
        for d in _walk(json.loads(p.read_text(encoding="utf-8"))):
            if "value" in d and d["value"] is not None:
                n += 1
                assert (PROJECT_ROOT / d["source"]).exists(), d
    assert n > 100


def test_stations_and_dates(sealed):
    out, _ = sealed
    t = json.loads((out / "tape_daily.json").read_text(encoding="utf-8"))
    assert [s["station"] for s in t["stations"]] == NORTH_TO_SOUTH
    assert sorted(NORTH_TO_SOUTH) == sorted(load_config()["data"]["expected_stations"])
    d = pd.to_datetime(t["dates"] + t["test_dates"])
    assert (pd.Series(d).diff().dropna() == pd.Timedelta(days=1)).all()


def test_committed_data_under_five_megabytes():
    files = list((DASH / "public" / "data").glob("*.json"))
    if not files:
        pytest.skip("dashboard data not exported")
    assert sum(f.stat().st_size for f in files) < 5_000_000


def test_no_numeric_literal_is_displayed_as_a_result():
    """Markup text and user-facing strings in dashboard/src may not contain a decimal number, a
    thousands-separated number or a number followed by a result unit. tokens.ts holds layout constants."""
    files = [f for f in (DASH / "src").rglob("*") if f.suffix in (".svelte", ".ts") and f.name != "tokens.ts"]
    if not files:
        pytest.skip("dashboard source not present")
    pat = re.compile(r"\b\d+\.\d+\b|\b\d{1,3},\d{3}\b|\b\d+(\.\d+)?\s*(µg|%|rows|runs)")
    bad = []
    for f in files:
        s = f.read_text(encoding="utf-8")
        s = re.sub(r"<style.*?</style>", "", s, flags=re.S)
        texts = []
        if f.suffix == ".svelte":
            markup = re.sub(r"<script.*?</script>", "", s, flags=re.S)
            markup = re.sub(r"\{[^{}]*\}", "", re.sub(r"\{[^{}]*\}", "", markup))
            texts += re.findall(r">([^<>]+)<", markup)
            texts += re.findall(r'(?:aria-label|title|alt)="([^"]*)"', markup)
            s = "\n".join(re.findall(r"<script.*?>(.*?)</script>", s, flags=re.S))
        texts += [a or b for a, b in re.findall(r"'([^'\n]*)'|\"([^\"\n]*)\"", s)]
        bad += [(f.name, t.strip()[:60]) for t in texts if pat.search(t)]
    assert not bad, bad
