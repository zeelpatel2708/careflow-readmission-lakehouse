"""Tiny Synthea-shaped CSV set for fast, offline tests."""
from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

CLASSES = ["inpatient", "emergency", "ambulatory", "wellness", "urgentcare"]


def make(folder: Path, n_patients: int = 40, seed: int = 7) -> Path:
    rng = random.Random(seed)
    folder.mkdir(parents=True, exist_ok=True)
    pats, encs, conds, meds, obs = [], [], [], [], []
    for i in range(n_patients):
        pid = f"p{i:04d}-0000-0000-0000-000000000000"
        pats.append({"Id": pid, "BIRTHDATE": f"19{rng.randint(30, 99)}-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}",
                     "DEATHDATE": "", "FIRST": f"Christopher{i}", "MIDDLE": "", "LAST": f"Phillipson{i}",
                     "GENDER": rng.choice("MF"), "ADDRESS": f"{i} Main St"})
        t = datetime(2024, 1, 5, tzinfo=timezone.utc) + timedelta(days=rng.randint(0, 20))
        for j in range(12):
            cls = CLASSES[(i + j) % len(CLASSES)]
            start = t + timedelta(days=j * 60, hours=rng.randint(0, 23))
            stop = start + timedelta(days=rng.randint(1, 6)) if cls == "inpatient" else start + timedelta(hours=2)
            eid = f"e{i:04d}{j:02d}-0000-0000-0000-000000000000"
            encs.append({"Id": eid, "START": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "STOP": stop.strftime("%Y-%m-%dT%H:%M:%SZ"), "PATIENT": pid, "ENCOUNTERCLASS": cls,
                         "CODE": "185345009", "DESCRIPTION": "Encounter for symptom", "TOTAL_CLAIM_COST": "1234.5",
                         "PAYER_COVERAGE": "1000.0", "REASONCODE": "88805009" if cls == "inpatient" else "",
                         "REASONDESCRIPTION": "Chronic congestive heart failure" if cls == "inpatient" else ""})
            conds.append({"START": start.date().isoformat(), "STOP": "", "PATIENT": pid, "ENCOUNTER": eid,
                          "SYSTEM": "SNOMED-CT", "CODE": "88805009", "DESCRIPTION": "Chronic congestive heart failure"})
            meds.append({"START": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "STOP": "", "PATIENT": pid, "ENCOUNTER": eid,
                         "CODE": "197361", "DESCRIPTION": "Amlodipine 5 MG Oral Tablet"})
            for code, desc, val, unit in (("2339-0", "Glucose [Mass/volume] in Blood", 105.0, "mg/dL"),
                                          ("2160-0", "Creatinine [Mass/volume] in Serum or Plasma", 1.1, "mg/dL")):
                obs.append({"DATE": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "PATIENT": pid, "ENCOUNTER": eid,
                            "CATEGORY": "laboratory", "CODE": code, "DESCRIPTION": desc, "VALUE": val,
                            "UNITS": unit, "TYPE": "numeric"})
    for name, rows in (("patients", pats), ("encounters", encs), ("conditions", conds),
                       ("medications", meds), ("observations", obs)):
        with (folder / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return folder
