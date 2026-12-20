"""The weekly call list: window, already-readmitted patients, one row per patient, capacity, call-by date."""
from pathlib import Path

import numpy as np
import pandas as pd

SRC = (Path(__file__).resolve().parents[1] / "notebooks" / "12_ml_lib.py").read_text()
ns = {"np": np, "pd": pd}
exec(SRC[SRC.index("def build_call_queue"):], ns)
build_call_queue = ns["build_call_queue"]

AS_OF = pd.Timestamp("2026-12-14 12:00")


def make():
    stays = pd.DataFrame({
        "patient_key": ["a", "a", "b", "c", "d", "e"],
        "discharge_utc": pd.to_datetime(["2026-12-13 00:00", "2026-12-10 00:00", "2026-12-12 00:00",
                                         "2026-12-01 00:00", "2026-12-14 11:00", "2026-12-11 00:00"]),
        "days_to_readmission": [None, 1.0, None, None, None, 5.0]})
    return build_call_queue(stays, [0.9, 0.8, 0.5, 0.99, 0.1, 0.7], [["r"]] * 6, AS_OF, 0.6, 0.3,
                            {"High": 3, "Medium": 7, "Low": 7}, calls_per_week=2)


def test_only_last_seven_days():
    assert "c" not in set(make()["patient_key"])


def test_one_row_per_patient_and_capacity():
    q = make()
    ranked = q[q["priority"].notna()]
    assert ranked["patient_key"].is_unique
    assert q["on_call_list"].sum() == 2
    assert list(q.loc[q["on_call_list"], "patient_key"]) == ["a", "e"]


def test_readmission_after_as_of_is_not_known_yet():
    q = make()
    assert not q.loc[q["patient_key"] == "e", "already_readmitted"].item()


def test_call_by_uses_band_window():
    q = make()
    row = q[q["priority"] == 1].iloc[0]
    assert row["call_by_utc"] == pd.Timestamp("2026-12-16 00:00", tz="UTC")
