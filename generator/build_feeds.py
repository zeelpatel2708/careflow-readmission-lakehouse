"""
CareFlow source-feed builder
============================

Turns clean Synthea output into four messy hospital source systems:

  EHR             -> FHIR R4 JSON bundles (NDJSON, one bundle per finished visit)
  Admissions      -> HL7 v2.5.1 ADT messages (A01 admit / A03 discharge)
  Lab systems     -> CSV, two labs with different unit conventions
  Insurance       -> monthly claims CSV (health card number, no hospital MRN)

Every patient is re-homed to one of three fictional Canadian hospitals
(Calgary, Toronto, Halifax), with real time zones and real postal-code areas.
The chaos generator (chaos.yml) then injects real-world problems and writes
every injection to an answer key, so the pipeline's catch rate can be measured.

Usage:
    python generator/build_feeds.py --synthea-csv <synthea output/csv> [--out data/landing]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
UTC = timezone.utc

FHIR_CLASS = {
    "inpatient": ("IMP", "inpatient encounter"),
    "emergency": ("EMER", "emergency"),
    "urgentcare": ("AMB", "ambulatory"),
    "ambulatory": ("AMB", "ambulatory"),
    "outpatient": ("AMB", "ambulatory"),
    "wellness": ("AMB", "ambulatory"),
}
HL7_CLASS = {"inpatient": "I", "emergency": "E"}

# Lab B reports SI units. factor converts the conventional value to SI.
SI_CONVERSION = {
    "mg/dL|Glucose": ("mmol/L", 1 / 18.016),
    "mg/dL|Creatinine": ("umol/L", 88.42),
    "mg/dL|Urea nitrogen": ("mmol/L", 0.357),
    "mg/dL|Calcium": ("mmol/L", 1 / 4.008),
    "mg/dL|Cholesterol": ("mmol/L", 1 / 38.67),
    "mg/dL|Triglycerides": ("mmol/L", 1 / 88.57),
    "mg/dL|Cholesterol in HDL": ("mmol/L", 1 / 38.67),
    "mg/dL|Low Density Lipoprotein Cholesterol": ("mmol/L", 1 / 38.67),
    "g/dL|Hemoglobin": ("g/L", 10.0),
}

TYPO_SWAPS = [("ph", "f"), ("ie", "ei"), ("th", "t"), ("ck", "k"), ("y", "i"),
              ("ll", "l"), ("nn", "n"), ("ss", "s"), ("ou", "o")]
NICKNAMES = {"John": "Jon", "Michael": "Mike", "William": "Bill", "Robert": "Bob",
             "Elizabeth": "Liz", "Katherine": "Kathy", "Christopher": "Chris",
             "Jennifer": "Jen", "Daniel": "Dan", "Margaret": "Peggy"}


# --------------------------------------------------------------------------- helpers
def strip_digits(name: str) -> str:
    """Synthea appends numbers to names (Wilfredo622) - remove them."""
    return re.sub(r"\d+", "", name or "").strip()


def stable_rng(*parts: str) -> random.Random:
    """Deterministic RNG per key, so re-runs give identical feeds."""
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(UTC)


def hl7_ts(dt_local: datetime) -> str:
    """HL7 timestamps are local wall-clock time with no offset - as most hospitals send them."""
    return dt_local.strftime("%Y%m%d%H%M%S")


def misspell(name: str, rng: random.Random) -> str:
    if name in NICKNAMES and rng.random() < 0.5:
        return NICKNAMES[name]
    for a, b in rng.sample(TYPO_SWAPS, len(TYPO_SWAPS)):
        if a in name.lower():
            i = name.lower().index(a)
            out = name[:i] + b + name[i + len(a):]
            return out[:1].upper() + out[1:]
    if len(name) > 3:  # drop one inner letter
        i = rng.randrange(1, len(name) - 1)
        return name[:i] + name[i + 1:]
    return name


@dataclass
class Ledger:
    """Answer key for every injected (or naturally occurring) data problem."""
    rows: list = field(default_factory=list)

    def add(self, issue: str, source: str, key: str, detail: str = ""):
        self.rows.append({"issue": issue, "source": source, "record_key": key, "detail": detail})

    def write(self, path: Path):
        pd.DataFrame(self.rows, columns=["issue", "source", "record_key", "detail"]).to_csv(path, index=False)


# --------------------------------------------------------------------------- patients
def build_patients(patients: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    facs = cfg["facilities"]
    weights = [f["weight"] for f in facs]
    rows = []
    for p in patients.itertuples(index=False):
        rng = stable_rng(cfg_seed(cfg), "patient", p.Id)
        fac = rng.choices(facs, weights=weights)[0]
        fsa = rng.choice(fac["fsa"])
        postal = f"{fsa} {rng.randint(0, 9)}{rng.choice('ABCEGHJKLMNPRSTVWXYZ')}{rng.randint(0, 9)}"
        prov = fac["province"]
        if prov == "ON":
            hcn = f"{rng.randint(10**9, 10**10 - 1)}{rng.choice('ABCDEFGHJKLMNP')}{rng.choice('ABCDEFGHJKLMNP')}"
        elif prov == "AB":
            hcn = f"{rng.randint(10**8, 10**9 - 1)}"
        else:
            hcn = f"{rng.randint(10**9, 10**10 - 1)}"
        rows.append({
            "synthea_id": p.Id,
            "mrn": f"{fac['id']}-{rng.randint(10**6, 10**7 - 1)}",
            "health_card": hcn,
            "province": prov,
            "facility_id": fac["id"],
            "facility_name": fac["name"],
            "city": fac["city"],
            "timezone": fac["timezone"],
            "fsa": fsa,
            "postal_code": postal,
            "first": strip_digits(p.FIRST),
            "middle": strip_digits(p.MIDDLE) if isinstance(p.MIDDLE, str) else "",
            "last": strip_digits(p.LAST),
            "gender": p.GENDER,
            "birthdate": p.BIRTHDATE,
            "deathdate": p.DEATHDATE if isinstance(p.DEATHDATE, str) else "",
            "address": re.sub(r"\s+", " ", str(p.ADDRESS)),
        })
    return pd.DataFrame(rows)


def cfg_seed(cfg: dict) -> str:
    return str(cfg.get("seed", 42))


# --------------------------------------------------------------------------- FHIR
def fhir_patient(pt: dict) -> dict:
    res = {
        "resourceType": "Patient",
        "id": pt["synthea_id"],
        "meta": {"versionId": "1"},
        "identifier": [
            {"type": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v2-0203", "code": "MR"}]},
             "system": f"urn:careflow:facility:{pt['facility_id']}:mrn", "value": pt["mrn"]},
            {"type": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v2-0203", "code": "JHN"}]},
             "system": f"urn:careflow:healthcard:{pt['province']}", "value": pt["health_card"]},
        ],
        "name": [{"use": "official", "family": pt["last"],
                  "given": [g for g in (pt["first"], pt["middle"]) if g]}],
        "gender": "male" if pt["gender"] == "M" else "female",
        "birthDate": pt["birthdate"],
        "address": [{"line": [pt["address"]], "city": pt["city"], "state": pt["province"],
                     "postalCode": pt["postal_code"], "country": "CA"}],
    }
    if pt["deathdate"]:
        res["deceasedDateTime"] = pt["deathdate"]
    return res


def fhir_encounter(enc, pt: dict, tz: ZoneInfo, status: str = "finished", version: str = "1") -> dict:
    code, display = FHIR_CLASS[enc.ENCOUNTERCLASS]
    start = parse_utc(enc.START).astimezone(tz)
    stop = parse_utc(enc.STOP).astimezone(tz)
    res = {
        "resourceType": "Encounter",
        "id": enc.Id,
        "meta": {"versionId": version},
        "status": status,
        "class": {"system": "http://terminology.hl7.org/CodeSystem/v3-ActCode", "code": code, "display": display},
        "type": [{"coding": [{"system": "http://snomed.info/sct", "code": str(enc.CODE), "display": enc.DESCRIPTION}]}],
        "subject": {"reference": f"Patient/{pt['synthea_id']}"},
        "period": {"start": start.isoformat(), "end": stop.isoformat()},
        "serviceProvider": {"identifier": {"value": pt["facility_id"]}, "display": pt["facility_name"]},
        "extension": [{"url": "urn:careflow:encounter-class-detail", "valueString": enc.ENCOUNTERCLASS}],
    }
    if isinstance(enc.REASONCODE, str) or (enc.REASONCODE == enc.REASONCODE and enc.REASONCODE is not None):
        rc = str(enc.REASONCODE).split(".")[0]
        if rc and rc != "nan":
            res["reasonCode"] = [{"coding": [{"system": "http://snomed.info/sct", "code": rc,
                                              "display": enc.REASONDESCRIPTION}]}]
    return res


def fhir_condition(c, pid: str, cid: str) -> dict:
    return {
        "resourceType": "Condition",
        "id": cid,
        "meta": {"versionId": "1"},
        "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                                       "code": "resolved" if isinstance(c.STOP, str) else "active"}]},
        "code": {"coding": [{"system": "http://snomed.info/sct", "code": str(c.CODE), "display": c.DESCRIPTION}]},
        "subject": {"reference": f"Patient/{pid}"},
        "encounter": {"reference": f"Encounter/{c.ENCOUNTER}"},
        "onsetDateTime": c.START,
        **({"abatementDateTime": c.STOP} if isinstance(c.STOP, str) else {}),
    }


def fhir_medication(m, pid: str, mid: str) -> dict:
    return {
        "resourceType": "MedicationRequest",
        "id": mid,
        "meta": {"versionId": "1"},
        "status": "stopped" if isinstance(m.STOP, str) and m.STOP <= m.START else "active",
        "intent": "order",
        "medicationCodeableConcept": {"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm",
                                                  "code": str(m.CODE), "display": m.DESCRIPTION}]},
        "subject": {"reference": f"Patient/{pid}"},
        "encounter": {"reference": f"Encounter/{m.ENCOUNTER}"},
        "authoredOn": m.START,
    }


def bundle(entries: list[dict], sent: datetime, bundle_id: str) -> dict:
    return {"resourceType": "Bundle", "id": bundle_id, "type": "collection",
            "timestamp": sent.isoformat().replace("+00:00", "Z"),
            "entry": [{"fullUrl": f"urn:uuid:{e['id']}", "resource": e} for e in entries]}


# --------------------------------------------------------------------------- HL7 v2
def hl7_message(event: str, enc, pt: dict, tz: ZoneInfo, sent_local: datetime, msg_id: str,
                first: str, last: str, postal: str, dob: str) -> str:
    start = parse_utc(enc.START).astimezone(tz)
    stop = parse_utc(enc.STOP).astimezone(tz)
    cls = HL7_CLASS[enc.ENCOUNTERCLASS]
    segs = [
        f"MSH|^~\\&|ADT|{pt['facility_id']}|CAREFLOW|LAKEHOUSE|{hl7_ts(sent_local)}||ADT^{event}^ADT_{event}|{msg_id}|P|2.5.1",
        f"EVN|{event}|{hl7_ts(start if event == 'A01' else stop)}",
        f"PID|1||{pt['mrn']}^^^{pt['facility_id']}^MR||{last}^{first}^{pt['middle']}||{dob.replace('-', '')}|{pt['gender']}"
        f"|||{pt['address']}^^{pt['city']}^{pt['province']}^{postal}^CA",
        f"PV1|1|{cls}|{'WARD' if cls == 'I' else 'ED'}^^^{pt['facility_id']}||||||||||||||||{enc.Id}"
        + "|" * 25 + f"{hl7_ts(start)}|{hl7_ts(stop) if event == 'A03' else ''}",
    ]
    return "\r".join(segs)


# --------------------------------------------------------------------------- main build
class FeedWriter:
    """Collects records keyed by arrival time, then writes one file per source per day."""

    def __init__(self, out: Path, live_from: datetime):
        self.out = out
        self.live_from = live_from
        self.buffers: dict[tuple, list] = {}
        self.pool: list[dict] = []  # live records with arrival times, for the Azure Function replay

    def add(self, source: str, arrival_utc: datetime, payload, event_utc: datetime):
        zone = "live_pool" if event_utc >= self.live_from else "history"
        day = arrival_utc.strftime("%Y-%m-%d")
        self.buffers.setdefault((zone, source, day), []).append((arrival_utc, payload))
        if zone == "live_pool":
            self.pool.append({"arrival": arrival_utc.isoformat().replace("+00:00", "Z"),
                              "source": source, "payload": payload})

    def write_pool(self, path: Path, extra: list[dict]):
        """One gzip NDJSON file, sorted by arrival time, that the hospital-feed Function replays."""
        import gzip
        rows = sorted(self.pool + extra, key=lambda r: r["arrival"])
        path.parent.mkdir(parents=True, exist_ok=True)
        body = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")
        with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
            f.write(body)  # mtime=0 keeps the file byte-identical across re-runs
        return len(rows)

    def flush(self):
        counts = {}
        for (zone, source, day), items in sorted(self.buffers.items()):
            items.sort(key=lambda x: x[0])
            base = self.out if zone == "history" else self.out.parent / "live_pool"
            folder = base / source / f"arrival_date={day}"
            folder.mkdir(parents=True, exist_ok=True)
            if source == "fhir":
                path = folder / f"ehr_bundles_{day.replace('-', '')}.ndjson"
                with path.open("w") as f:
                    for arr, b in items:
                        f.write(json.dumps(b, separators=(",", ":")) + "\n")
            elif source == "hl7":
                path = folder / f"adt_{day.replace('-', '')}.hl7"
                with path.open("w", newline="") as f:
                    f.write("\n".join(m for _, m in items) + "\n")
            elif source.startswith("lab"):
                lab = source.split("_", 1)[1].upper()
                path = folder / f"{lab}_results_{day.replace('-', '')}.csv"
                pd.DataFrame([r for _, r in items]).to_csv(path, index=False)
            counts[(zone, source)] = counts.get((zone, source), 0) + len(items)
        return counts


def build(synthea_csv: Path, out: Path, cfg: dict, chaos: dict) -> dict:
    seed = cfg_seed(cfg)
    rng = random.Random(int(seed))
    ledger = Ledger()
    w_start = datetime.fromisoformat(cfg["window"]["start"]).replace(tzinfo=UTC)
    w_end = datetime.fromisoformat(cfg["window"]["end"]).replace(tzinfo=UTC) + timedelta(days=1)
    live_from = w_end - timedelta(days=cfg["window"]["live_pool_days"])

    print("Loading Synthea CSVs ...")
    patients = pd.read_csv(synthea_csv / "patients.csv", dtype=str, keep_default_na=False, na_values=[""])
    encounters = pd.read_csv(synthea_csv / "encounters.csv", dtype={"CODE": str, "REASONCODE": str})
    enc_classes = set(cfg["encounter_classes"]["ehr"])
    encounters = encounters[encounters.ENCOUNTERCLASS.isin(enc_classes)]
    stop_utc = pd.to_datetime(encounters.STOP, utc=True)
    encounters = encounters[(stop_utc >= w_start) & (stop_utc < w_end)
                            & encounters.PATIENT.isin(set(patients.Id))].copy()
    enc_ids = set(encounters.Id)
    conditions = pd.read_csv(synthea_csv / "conditions.csv", dtype=str)
    conditions = conditions[conditions.ENCOUNTER.isin(enc_ids)]
    meds = pd.read_csv(synthea_csv / "medications.csv", dtype=str)
    meds = meds[meds.ENCOUNTER.isin(enc_ids)]
    obs = pd.read_csv(synthea_csv / "observations.csv", dtype=str)
    obs = obs[(obs.CATEGORY == "laboratory") & (obs.ENCOUNTER.isin(enc_ids)) & (obs.TYPE == "numeric")]

    active_ids = set(encounters.PATIENT)
    pts = build_patients(patients[patients.Id.isin(active_ids)], cfg)
    pt_by_id = {r["synthea_id"]: r for r in pts.to_dict("records")}
    print(f"  {len(pts):,} patients, {len(encounters):,} visits, {len(conditions):,} diagnoses, "
          f"{len(meds):,} medication orders, {len(obs):,} lab results in window")

    cond_by_enc = {k: g for k, g in conditions.groupby("ENCOUNTER")}
    med_by_enc = {k: g for k, g in meds.groupby("ENCOUNTER")}
    writer = FeedWriter(out, live_from)
    adt_classes = set(cfg["encounter_classes"]["adt"])
    sent_patient: set[str] = set()
    ch_dup, ch_late = chaos["duplicates"], chaos["late_arrival"]
    ch_id, ch_enc = chaos["identity_noise"], chaos["encounters"]

    def arrival(event: datetime, key: str, source: str) -> datetime:
        r = stable_rng(seed, "arrival", source, key)
        base = event + timedelta(seconds=r.randint(5, 240))
        if r.random() < ch_late["rate"]:
            delay = timedelta(hours=r.uniform(1, ch_late["max_delay_hours"]))
            ledger.add("late_arrival", source, key, f"{delay.total_seconds() / 3600:.1f}h late")
            return base + delay
        return base

    print("Building EHR (FHIR) and admissions (HL7 v2) feeds ...")
    for enc in encounters.sort_values("STOP").itertuples(index=False):
        pt = pt_by_id[enc.PATIENT]
        tz = ZoneInfo(pt["timezone"])
        r = stable_rng(seed, "enc", enc.Id)
        start_utc, stop_utc_ = parse_utc(enc.START), parse_utc(enc.STOP)

        # ---------- FHIR bundle at end of visit
        entries = []
        patient_res = fhir_patient(pt)
        orphan = r.random() < ch_enc["orphan_patient_ref"]
        if orphan:
            patient_res = None
            ledger.add("orphan_patient_ref", "fhir", enc.Id, "Patient resource never sent")
        elif pt["synthea_id"] not in sent_patient or r.random() < 0.3:
            entries.append(patient_res)
            sent_patient.add(pt["synthea_id"])
        e_res = fhir_encounter(enc, pt, tz)
        if orphan:
            e_res["subject"]["reference"] = f"Patient/{hashlib.md5(enc.Id.encode()).hexdigest()}"
        if r.random() < ch_enc["stop_before_start"]:
            e_res["period"]["start"], e_res["period"]["end"] = e_res["period"]["end"], e_res["period"]["start"]
            ledger.add("stop_before_start", "fhir", enc.Id)
        entries.append(e_res)
        for i, c in enumerate((cond_by_enc.get(enc.Id, pd.DataFrame())).itertuples(index=False)):
            entries.append(fhir_condition(c, pt["synthea_id"], f"{enc.Id}-c{i}"))
        for i, m in enumerate((med_by_enc.get(enc.Id, pd.DataFrame())).itertuples(index=False)):
            entries.append(fhir_medication(m, pt["synthea_id"], f"{enc.Id}-m{i}"))
        arr = arrival(stop_utc_, enc.Id, "fhir")
        b = bundle(entries, arr, f"b-{enc.Id}")
        writer.add("fhir", arr, b, stop_utc_)
        if r.random() < ch_dup["fhir_resend"]:
            writer.add("fhir", arr + timedelta(minutes=r.randint(1, 30)), b, stop_utc_)
            ledger.add("duplicate", "fhir", b["id"])
        if r.random() < ch_enc["entered_in_error"]:
            fix = fhir_encounter(enc, pt, tz, status="entered-in-error", version="2")
            fix_arr = arr + timedelta(hours=r.uniform(2, 96))
            writer.add("fhir", fix_arr, bundle([fix], fix_arr, f"b-{enc.Id}-v2"), stop_utc_)
            ledger.add("entered_in_error", "fhir", enc.Id, "cancelled by version 2")

        # ---------- HL7 v2 ADT for stays
        if enc.ENCOUNTERCLASS in adt_classes:
            first, last, postal, dob = pt["first"], pt["last"], pt["postal_code"], pt["birthdate"]
            if r.random() < ch_id["name_typo"]:
                if r.random() < 0.5:
                    first = misspell(first, r)
                else:
                    last = misspell(last, r)
                ledger.add("name_typo", "hl7", enc.Id, f"{pt['first']} {pt['last']} -> {first} {last}")
            if r.random() < ch_id["postal_code_typo"]:
                postal = postal[:-1] + str((int(postal[-1]) + 1) % 10)
                ledger.add("postal_code_typo", "hl7", enc.Id, f"{pt['postal_code']} -> {postal}")
            if r.random() < ch_id["dob_swap_day_month"] and int(dob[8:10]) <= 12 and dob[5:7] != dob[8:10]:
                dob = f"{dob[:4]}-{dob[8:10]}-{dob[5:7]}"
                ledger.add("dob_swap", "hl7", enc.Id, f"{pt['birthdate']} -> {dob}")
            a01_arr = arrival(start_utc, enc.Id + "-A01", "hl7")
            a03_arr = arrival(stop_utc_, enc.Id + "-A03", "hl7")
            if r.random() < chaos["out_of_order"]["discharge_before_admit_msg"]:
                a01_arr = a03_arr + timedelta(minutes=r.randint(5, 180))
                ledger.add("out_of_order", "hl7", enc.Id, "A03 arrived before A01")
            for ev, ar in (("A01", a01_arr), ("A03", a03_arr)):
                msg_id = f"{pt['facility_id']}-{enc.Id[-12:]}-{ev}"
                msg = hl7_message(ev, enc, pt, tz, ar.astimezone(tz), msg_id, first, last, postal, dob)
                writer.add("hl7", ar, msg, stop_utc_)
                if r.random() < ch_dup["hl7_resend"]:
                    writer.add("hl7", ar + timedelta(minutes=r.randint(1, 20)), msg, stop_utc_)
                    ledger.add("duplicate", "hl7", msg_id)
            # natural daylight-saving ambiguity (fall-back hour happens twice)
            for label, t in (("start", start_utc), ("stop", stop_utc_)):
                loc = t.astimezone(tz).replace(tzinfo=None)
                if loc.replace(tzinfo=tz, fold=0).utcoffset() != loc.replace(tzinfo=tz, fold=1).utcoffset():
                    ledger.add("dst_ambiguous_local_time", "hl7", enc.Id, f"{label} {loc} {pt['timezone']}")

    print("Building lab feeds ...")
    ch_lab = chaos["lab"]
    lab_names = list(cfg["labs"].keys())
    for o in obs.itertuples(index=False):
        pt = pt_by_id[o.PATIENT]
        tz = ZoneInfo(pt["timezone"])
        acc = hashlib.sha1(f"{o.ENCOUNTER}|{o.CODE}|{o.DATE}".encode()).hexdigest()[:14].upper()
        r = stable_rng(seed, "lab", acc)
        lab = lab_names[0] if stable_rng(seed, "labsys", o.ENCOUNTER).random() < cfg["labs"][lab_names[0]]["share"] else lab_names[1]
        value, unit = float(o.VALUE), o.UNITS
        if cfg["labs"][lab]["units"] == "si":
            conv = SI_CONVERSION.get(f"{unit}|{o.DESCRIPTION.split(' [')[0]}")
            if conv:
                unit, value = conv[0], value * conv[1]
        collected = parse_utc(o.DATE)
        reported = collected + timedelta(minutes=r.randint(30, 600))
        row = {"lab_system": lab, "accession_id": acc, "mrn": pt["mrn"], "patient_last": pt["last"],
               "patient_first": pt["first"], "birth_date": pt["birthdate"], "facility_id": pt["facility_id"],
               "encounter_ref": o.ENCOUNTER, "collected_local": collected.astimezone(tz).strftime("%Y-%m-%d %H:%M"),
               "reported_local": reported.astimezone(tz).strftime("%Y-%m-%d %H:%M"), "loinc": o.CODE,
               "test_name": o.DESCRIPTION, "value": round(value, 3), "unit": unit, "result_status": "final"}
        if r.random() < ch_lab["missing_unit"]:
            row["unit"] = ""
            ledger.add("missing_unit", f"lab_{lab}", acc)
        if r.random() < ch_lab["impossible_value"]:
            row["value"] = round(-abs(value), 3) if r.random() < 0.5 else round(value * 100, 3)
            ledger.add("impossible_value", f"lab_{lab}", acc, f"{round(value, 3)} -> {row['value']}")
        src = f"lab_{lab.lower()}"
        writer.add(src, reported, row, collected)
        if r.random() < chaos["duplicates"]["lab_row_repeat"]:
            writer.add(src, reported + timedelta(hours=r.randint(1, 30)), dict(row), collected)
            ledger.add("duplicate", src, acc)
        if r.random() < ch_lab["amended_result"] and row["unit"]:
            fixed = dict(row, value=round(float(row["value"]) * r.uniform(0.85, 1.15), 3), result_status="corrected")
            fix_time = reported + timedelta(hours=r.uniform(3, 48))
            fixed["reported_local"] = fix_time.astimezone(tz).strftime("%Y-%m-%d %H:%M")
            writer.add(src, fix_time, fixed, collected)
            ledger.add("amended_result", src, acc)

    counts = writer.flush()

    print("Building monthly claims files ...")
    ch_cl = chaos["claims"]
    claims_dir = out / "claims"
    claim_rows = []
    for enc in encounters.itertuples(index=False):
        pt = pt_by_id[enc.PATIENT]
        r = stable_rng(seed, "claim", enc.Id)
        hcn = pt["health_card"]
        if r.random() < ch_cl["missing_health_card"]:
            hcn = ""
            ledger.add("missing_health_card", "claims", f"CLM-{enc.Id[-12:]}")
        cost = round(float(enc.TOTAL_CLAIM_COST), 2)
        if r.random() < ch_cl["cost_negative"]:
            cost = -cost
            ledger.add("cost_negative", "claims", f"CLM-{enc.Id[-12:]}")
        tz = ZoneInfo(pt["timezone"])
        start_l, stop_l = parse_utc(enc.START).astimezone(tz), parse_utc(enc.STOP).astimezone(tz)
        claim_rows.append({
            "claim_id": f"CLM-{enc.Id[-12:]}", "health_card_number": hcn, "province": pt["province"],
            "last_name": pt["last"].upper(), "first_name": pt["first"].upper(), "birth_date": pt["birthdate"],
            "postal_code": pt["postal_code"].replace(" ", ""), "facility_id": pt["facility_id"],
            "service_start_date": start_l.date().isoformat(), "service_end_date": stop_l.date().isoformat(),
            "care_setting": enc.ENCOUNTERCLASS, "diagnosis_snomed": (enc.REASONCODE or "") if isinstance(enc.REASONCODE, str) else "",
            "total_cost_cad": cost, "payer_paid_cad": round(float(enc.PAYER_COVERAGE), 2),
            "service_month": stop_l.strftime("%Y-%m"),
        })
    claims = pd.DataFrame(claim_rows)
    live_month = live_from.strftime("%Y-%m")
    for month, g in claims.groupby("service_month"):
        base = claims_dir if month < live_month else out.parent / "live_pool" / "claims"
        folder = base / f"service_month={month}"
        folder.mkdir(parents=True, exist_ok=True)
        g.drop(columns="service_month").to_csv(folder / f"claims_{month.replace('-', '')}_v1.csv", index=False)
    counts[("history", "claims")] = int((claims.service_month < live_month).sum())
    counts[("live_pool", "claims")] = int((claims.service_month >= live_month).sum())

    # live claims arrive as one monthly file at the end of the replay window
    claim_pool = []
    for month, g in claims[claims.service_month >= live_month].groupby("service_month"):
        claim_pool.append({"arrival": (w_end + timedelta(hours=6)).isoformat().replace("+00:00", "Z"),
                           "source": "claims", "month": month,
                           "payload": g.drop(columns="service_month").to_csv(index=False)})
    pool_rows = writer.write_pool(out.parent / "live_pool" / "replay_pool.ndjson.gz", claim_pool)

    # answer keys (never ingested by the pipeline - evaluation only)
    truth = out.parent / "_truth"
    truth.mkdir(parents=True, exist_ok=True)
    ledger.write(truth / "chaos_ledger.csv")
    pts.to_csv(truth / "patient_xref.csv", index=False)
    summary = {
        "patients": len(pts), "visits": len(encounters),
        "adt_stays": int(encounters.ENCOUNTERCLASS.isin(adt_classes).sum()),
        "lab_results": len(obs),
        "files": {f"{z}/{s}": n for (z, s), n in sorted(counts.items())},
        "chaos": pd.Series([x["issue"] for x in ledger.rows]).value_counts().to_dict(),
        "live_pool_from": live_from.isoformat(),
        "replay_pool_records": pool_rows,
    }
    (truth / "build_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthea-csv", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=HERE / "config.yml")
    ap.add_argument("--chaos", type=Path, default=HERE / "chaos.yml")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    chaos = yaml.safe_load(a.chaos.read_text())
    out = a.out or (HERE.parent / cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    summary = build(a.synthea_csv, out, cfg, chaos)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
