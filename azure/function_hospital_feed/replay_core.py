"""
Replay core for the CareFlow hospital-feed Azure Function (no Azure imports, so it is unit-testable).

The generator holds back the last 30 days of hospital activity as a "replay pool".
Every few minutes the Function sends the records that are now due, with every
timestamp shifted forward by a whole number of days, so the hospital looks live:
a visit that ended at 14:10 on 3 Nov is sent as having ended at 14:10 today.

Only date-times move. Date-only values (birth dates, diagnosis onset dates) stay as they are,
except claim service dates, which are shifted explicitly.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

UTC = timezone.utc
ISO_DT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")
HL7_TS = re.compile(r"(?<!\d)\d{14}(?!\d)")
LAB_TS = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}")


def parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def iso_z(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


# --------------------------------------------------------------------------- state
@dataclass
class ReplayState:
    started_at: str           # wall-clock time the replay began (UTC)
    pool_start: str           # first arrival in the pool (UTC)
    shift_days: int           # whole days added to every timestamp
    last_virtual: str         # pool-time up to which records were already sent
    files_written: int = 0
    records_sent: int = 0
    finished: bool = False

    @classmethod
    def new(cls, now: datetime, anchor: datetime, first_arrival: datetime | None = None) -> "ReplayState":
        """anchor = start of the replay window (first EHR visit). Today is mapped onto that day.
        Records that arrived before the anchor (e.g. an admit message for a long stay that began
        weeks earlier) are sent straight away on the first run as a catch-up."""
        shift = (now.date() - anchor.date()).days
        first = min(first_arrival or anchor, anchor)
        return cls(started_at=iso_z(now), pool_start=iso_z(anchor), shift_days=shift,
                   last_virtual=iso_z(first - timedelta(seconds=1)))

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "ReplayState":
        return cls(**json.loads(text))

    def virtual_now(self, now: datetime) -> datetime:
        """Pool time that matches the wall clock now (replay runs at real-time speed)."""
        return now - timedelta(days=self.shift_days)


def replay_anchor(pool: list[dict]) -> datetime:
    """First EHR (FHIR) arrival: the real start of the live window. Using the very first record
    instead lets one long hospital stay drag the replay clock weeks into the past."""
    fhir = [parse_iso(r["arrival"]) for r in pool if r["source"] == "fhir"]
    return min(fhir) if fhir else parse_iso(pool[0]["arrival"])


def due_records(pool: list[dict], state: ReplayState, now: datetime) -> list[dict]:
    """Records whose original arrival time lies in (last_virtual, virtual_now]."""
    lo, hi = parse_iso(state.last_virtual), state.virtual_now(now)
    return [r for r in pool if lo < parse_iso(r["arrival"]) <= hi]


# --------------------------------------------------------------------------- shifting
def _shift_iso(text: str, delta: timedelta) -> str:
    def repl(m):
        s = m.group(0)
        dt = parse_iso(s) + delta
        if s.endswith("Z"):
            return iso_z(dt)
        return dt.isoformat()
    return ISO_DT.sub(repl, text)


def _shift_hl7(text: str, delta: timedelta) -> str:
    return HL7_TS.sub(lambda m: (datetime.strptime(m.group(0), "%Y%m%d%H%M%S") + delta)
                      .strftime("%Y%m%d%H%M%S"), text)


def _shift_lab_row(row: dict, delta: timedelta) -> dict:
    out = dict(row)
    for k in ("collected_local", "reported_local"):
        v = str(out.get(k, ""))
        if LAB_TS.fullmatch(v):
            out[k] = (datetime.strptime(v, "%Y-%m-%d %H:%M") + delta).strftime("%Y-%m-%d %H:%M")
    return out


def _shift_claims_csv(text: str, delta: timedelta) -> str:
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return text
    for r in rows:
        for k in ("service_start_date", "service_end_date"):
            if r.get(k):
                r[k] = (datetime.fromisoformat(r[k]) + delta).date().isoformat()
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def shift_record(rec: dict, shift_days: int) -> dict:
    """Return a copy of a pool record with all its timestamps moved forward."""
    delta = timedelta(days=shift_days)
    out = dict(rec)
    out["arrival"] = iso_z(parse_iso(rec["arrival"]) + delta)
    src, p = rec["source"], rec["payload"]
    if src == "fhir":
        out["payload"] = json.loads(_shift_iso(json.dumps(p, separators=(",", ":")), delta))
    elif src == "hl7":
        out["payload"] = _shift_hl7(p, delta)
    elif src.startswith("lab_"):
        out["payload"] = _shift_lab_row(p, delta)
    elif src == "claims":
        out["payload"] = _shift_claims_csv(p, delta)
        month = datetime.strptime(rec["month"] + "-01", "%Y-%m-%d") + delta
        out["month"] = month.strftime("%Y-%m")
    return out


# --------------------------------------------------------------------------- files
def render_files(records: list[dict], tick: datetime) -> dict[str, bytes]:
    """Group shifted records into micro-batch files, laid out exactly like the history feeds."""
    stamp = tick.strftime("%Y%m%d_%H%M%S")
    groups: dict[tuple, list] = {}
    for r in records:
        day = parse_iso(r["arrival"]).strftime("%Y-%m-%d")
        key = (r["source"], r.get("month") if r["source"] == "claims" else day)
        groups.setdefault(key, []).append(r)
    files: dict[str, bytes] = {}
    for (src, part), rs in groups.items():
        if src == "fhir":
            path = f"fhir/arrival_date={part}/ehr_bundles_{stamp}.ndjson"
            body = "".join(json.dumps(r["payload"], separators=(",", ":")) + "\n" for r in rs)
        elif src == "hl7":
            path = f"hl7/arrival_date={part}/adt_{stamp}.hl7"
            body = "\n".join(r["payload"] for r in rs) + "\n"
        elif src.startswith("lab_"):
            lab = src.split("_", 1)[1].upper()
            path = f"{src}/arrival_date={part}/{lab}_results_{stamp}.csv"
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(rs[0]["payload"].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(r["payload"] for r in rs)
            body = buf.getvalue()
        elif src == "claims":
            path = f"claims/service_month={part}/claims_{part.replace('-', '')}_v1.csv"
            body = rs[0]["payload"]
        else:
            continue
        files[path] = body.encode("utf-8")
    return files
