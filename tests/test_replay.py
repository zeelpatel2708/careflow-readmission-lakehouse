"""Tests for the hospital-feed Function's replay logic (pure Python, no Azure needed)."""
import csv
import io
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "azure" / "function_hospital_feed"))

from replay_core import ReplayState, due_records, parse_iso, render_files, replay_anchor, shift_record  # noqa: E402

UTC = timezone.utc
FHIR = {"resourceType": "Bundle", "id": "b-1", "timestamp": "2026-11-03T19:12:00Z",
        "entry": [{"resource": {"resourceType": "Patient", "id": "p1", "birthDate": "1950-04-02"}},
                  {"resource": {"resourceType": "Encounter", "id": "e1",
                                "period": {"start": "2026-11-03T09:00:00-07:00", "end": "2026-11-03T12:10:00-07:00"}}}]}
HL7 = ("MSH|^~\\&|ADT|CAL01|CAREFLOW|LAKEHOUSE|20261103121500||ADT^A03^ADT_A03|X1|P|2.5.1\r"
       "PID|1||CAL01-1234567^^^CAL01^MR||Doe^Jane^||19500402|F\r"
       "PV1|1|I|WARD^^^CAL01||||||||||||||||e1" + "|" * 25 + "20261101090000|20261103121000")
LAB = {"lab_system": "LAB_A", "accession_id": "A1", "birth_date": "1950-04-02",
       "collected_local": "2026-11-03 08:30", "reported_local": "2026-11-03 10:00", "value": 1.2}
CLAIMS = "claim_id,birth_date,service_start_date,service_end_date\nC1,1950-04-02,2026-11-01,2026-11-03\n"

POOL = [
    {"arrival": "2026-11-03T17:00:00Z", "source": "lab_lab_a", "payload": LAB},
    {"arrival": "2026-11-03T19:12:00Z", "source": "fhir", "payload": FHIR},
    {"arrival": "2026-11-03T19:15:00Z", "source": "hl7", "payload": HL7},
    {"arrival": "2026-12-01T06:00:00Z", "source": "claims", "month": "2026-11", "payload": CLAIMS},
]


def test_new_state_shifts_by_whole_days():
    now = datetime(2026, 12, 5, 13, 0, tzinfo=UTC)
    st = ReplayState.new(now, parse_iso(POOL[0]["arrival"]))
    assert st.shift_days == 32
    assert st.virtual_now(now) == datetime(2026, 11, 3, 13, 0, tzinfo=UTC)


def test_due_records_respects_window_and_never_repeats():
    start = datetime(2026, 12, 5, 16, 0, tzinfo=UTC)
    st = ReplayState.new(start, parse_iso(POOL[0]["arrival"]))
    t1 = start + timedelta(hours=1, minutes=1)        # virtual 17:01 -> lab due
    first = due_records(POOL, st, t1)
    assert [r["source"] for r in first] == ["lab_lab_a"]
    st.last_virtual = st.virtual_now(t1).isoformat()
    t2 = start + timedelta(hours=3, minutes=20)       # virtual 19:20 -> fhir + hl7
    second = due_records(POOL, st, t2)
    assert [r["source"] for r in second] == ["fhir", "hl7"]


def test_shift_moves_datetimes_but_not_birth_dates():
    out = shift_record(POOL[1], 32)
    b = out["payload"]
    assert b["timestamp"] == "2026-12-05T19:12:00Z"
    enc = b["entry"][1]["resource"]
    assert enc["period"]["start"] == "2026-12-05T09:00:00-07:00"
    assert b["entry"][0]["resource"]["birthDate"] == "1950-04-02"


def test_shift_hl7_keeps_dob_and_shifts_stamps():
    msg = shift_record(POOL[2], 32)["payload"]
    assert "20261205121500" in msg and "20261203090000" in msg and "20261205121000" in msg
    assert "19500402" in msg


def test_shift_lab_and_claims():
    lab = shift_record(POOL[0], 32)["payload"]
    assert lab["collected_local"] == "2026-12-05 08:30" and lab["birth_date"] == "1950-04-02"
    cl = shift_record(POOL[3], 32)
    row = next(csv.DictReader(io.StringIO(cl["payload"])))
    assert row["service_end_date"] == "2026-12-05" and row["birth_date"] == "1950-04-02"
    assert cl["month"] == "2026-12"


def test_render_files_matches_history_layout():
    shifted = [shift_record(r, 32) for r in POOL]
    files = render_files(shifted, datetime(2026, 12, 5, 19, 20, tzinfo=UTC))
    paths = sorted(files)
    assert any(p.startswith("fhir/arrival_date=2026-12-05/ehr_bundles_") for p in paths)
    assert any(p.startswith("hl7/arrival_date=2026-12-05/adt_") for p in paths)
    assert any(p.startswith("lab_lab_a/arrival_date=2026-12-05/LAB_A_results_") for p in paths)
    assert "claims/service_month=2026-12/claims_202612_v1.csv" in paths
    hl7 = next(v for k, v in files.items() if k.startswith("hl7/")).decode()
    assert "\r" in hl7, "HL7 segment separators must survive"


def test_real_pool_shifts_cleanly():
    """Every record in the generated pool can be shifted and rendered."""
    import gzip
    pool_file = ROOT / "data" / "live_pool" / "replay_pool.ndjson.gz"
    if not pool_file.exists():
        return
    with gzip.open(pool_file, "rt") as f:
        pool = [json.loads(next(f)) for _ in range(2000)]
    files = render_files([shift_record(r, 35) for r in pool], datetime.now(UTC))
    assert files


def test_anchor_ignores_early_outlier_and_sends_it_first():
    """Regression: one admit message from weeks earlier must not drag the replay clock back."""
    early = {"arrival": "2026-10-08T10:00:00Z", "source": "hl7", "payload": HL7}
    pool = [early] + POOL
    anchor = replay_anchor(pool)
    assert anchor == parse_iso("2026-11-03T19:12:00Z")           # first FHIR visit, not October
    now = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)
    st = ReplayState.new(now, anchor, parse_iso(pool[0]["arrival"]))
    assert st.shift_days == 38
    first_batch = due_records(pool, st, now)                       # virtual now = 3 Nov 20:00
    assert early in first_batch and len(first_batch) == 4          # catch-up + 3 Nov records


def test_real_pool_anchor_is_live_window_start():
    import gzip
    pool_file = ROOT / "data" / "live_pool" / "replay_pool.ndjson.gz"
    if not pool_file.exists():
        return
    with gzip.open(pool_file, "rt") as f:
        pool = [json.loads(line) for line in f]
    first, anchor = parse_iso(pool[0]["arrival"]), replay_anchor(pool)
    assert anchor.date().isoformat() == "2026-11-01", anchor
    assert first < anchor  # the outlier that caused the original bug
