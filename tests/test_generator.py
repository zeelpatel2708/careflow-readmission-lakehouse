"""Tests for the hospital source-feed builder and chaos generator."""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from generator import build_feeds  # noqa: E402
from fixtures.make_synthea_fixture import make  # noqa: E402


def _cfg(**window):
    cfg = yaml.safe_load((ROOT / "generator" / "config.yml").read_text())
    cfg["window"].update({"start": "2024-01-01", "end": "2025-12-31", "live_pool_days": 30, **window})
    return cfg


def _chaos(scale=1.0):
    chaos = yaml.safe_load((ROOT / "generator" / "chaos.yml").read_text())
    for group in chaos.values():
        for k, v in group.items():
            if isinstance(v, (int, float)) and k != "max_delay_hours":
                group[k] = min(1.0, v * scale)
    return chaos


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("feeds")
    src = make(base / "synthea")
    out = base / "landing"
    summary = build_feeds.build(src, out, _cfg(), _chaos(scale=5))
    return base, out, summary


def _all_fhir_lines(base):
    lines = []
    for p in sorted(base.rglob("*.ndjson")):
        lines += p.read_text().splitlines()
    return lines


def test_every_source_produces_files(built):
    _, out, _ = built
    for src in ("fhir", "hl7", "lab_lab_a", "lab_lab_b", "claims"):
        assert any((out / src).rglob("*.*")), f"no files for {src}"


def test_provinces_stay_text(built):
    base, _, _ = built
    xref = pd.read_csv(base / "_truth" / "patient_xref.csv", dtype=str)
    assert set(xref.province) <= {"AB", "ON", "NS"}


def test_fhir_bundles_are_valid_json_with_offsets(built):
    base, _, _ = built
    for line in _all_fhir_lines(base)[:200]:
        b = json.loads(line)
        assert b["resourceType"] == "Bundle"
        encs = [e["resource"] for e in b["entry"] if e["resource"]["resourceType"] == "Encounter"]
        assert len(encs) == 1
        start = encs[0]["period"]["start"]
        assert start[-6] in "+-", "FHIR times must carry a UTC offset"


def test_hl7_messages_have_required_segments(built):
    base, _, _ = built
    for path in base.rglob("*.hl7"):
        raw = path.open(newline="").read()  # keep HL7 \r segment separators
        for msg in raw.strip().split("\n"):
            segs = {s.split("|")[0]: s.split("|") for s in msg.split("\r")}
            assert {"MSH", "EVN", "PID", "PV1"} <= set(segs)
            assert segs["MSH"][8].startswith("ADT^A0")
            assert len(segs["PV1"]) >= 45, "PV1-44 admit time must be present"
            assert len(segs["PV1"][44]) == 14


def test_lab_b_uses_si_units(built):
    base, _, _ = built
    lab_b = pd.concat(pd.read_csv(p) for p in base.rglob("LAB_B_results_*.csv"))
    glucose = lab_b[lab_b.loinc == "2339-0"].dropna(subset=["unit"])
    assert set(glucose.unit) <= {"mmol/L"}
    assert glucose[glucose.result_status == "final"].value.abs().median() < 30


def test_duplicate_count_matches_ledger(built):
    base, _, _ = built
    ledger = pd.read_csv(base / "_truth" / "chaos_ledger.csv")
    expected = int(((ledger.issue == "duplicate") & (ledger.source == "fhir")).sum())
    ids = [json.loads(line)["id"] for line in _all_fhir_lines(base)]
    actual = len(ids) - len(set(ids))
    assert actual == expected


def test_every_chaos_type_is_logged(built):
    _, _, summary = built
    for issue in ("duplicate", "late_arrival", "name_typo", "amended_result", "missing_unit"):
        assert summary["chaos"].get(issue, 0) > 0, issue


def test_build_is_deterministic(tmp_path):
    src = make(tmp_path / "synthea")

    def digest(out):
        h = hashlib.sha256()
        for p in sorted(out.rglob("*.*")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
        return h.hexdigest()

    build_feeds.build(src, tmp_path / "a" / "landing", _cfg(), _chaos())
    build_feeds.build(src, tmp_path / "b" / "landing", _cfg(), _chaos())
    assert digest(tmp_path / "a") == digest(tmp_path / "b")


def test_misspell_changes_name():
    import random
    r = random.Random(1)
    assert build_feeds.misspell("Phillipson", r) != "Phillipson"
