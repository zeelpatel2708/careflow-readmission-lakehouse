# Databricks notebook source
# MAGIC %md
# MAGIC # 18 · Publish the public live snapshot
# MAGIC The Databricks App is private (only workspace users can sign in). For the **public demo page**, this
# MAGIC notebook writes a small, fully **de-identified** JSON snapshot to the private Azure container `demo`.
# MAGIC The Azure Function serves it at `/api/live` together with the feed's own heartbeat, and the GitHub
# MAGIC Pages site shows it.
# MAGIC
# MAGIC **What is published:** pipeline health, files arriving per hour, data-quality score, model scores, and this
# MAGIC week's call list as hospital + age band + risk + reasons. **Never published:** names, MRNs, health cards,
# MAGIC postal codes, birth dates, patient or encounter keys, or call notes. A test below fails if any of those appear.
# MAGIC
# MAGIC Run it last in the pipeline (after 17).

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import json
import re

started = datetime.now(timezone.utc)
DEMO_CONTAINER, SNAPSHOT_BLOB = "demo", "live/snapshot.json"
HOSPITAL = {"CAL01": "Bow River General · Calgary", "TOR01": "Lakeshore Regional · Toronto",
            "HAL01": "Harbourview Health · Halifax"}


def iso(t):
    return None if t is None else t.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


one = lambda q: spark.sql(q).collect()[0]

status = one(f"""SELECT
    (SELECT max(last_modified) FROM {OPS}.file_manifest) AS newest_file,
    (SELECT max(copied_at) FROM {OPS}.file_manifest) AS last_ingest,
    (SELECT count(*) FROM {OPS}.file_manifest WHERE last_modified >= current_timestamp() - INTERVAL 24 HOURS) AS files_24h,
    (SELECT round(100 * sum(caught) / sum(injected), 2) FROM {OPS}.chaos_scorecard WHERE status = 'checked') AS catch_rate_pct,
    (SELECT sum(injected) FROM {OPS}.chaos_scorecard WHERE status = 'checked') AS injected,
    (SELECT count(*) FROM {OPS}.quarantine) AS quarantined,
    (SELECT count(*) FROM {GOLD}.fact_encounter) AS visits,
    (SELECT count(*) FROM {GOLD}.fact_lab_result) AS lab_results,
    (SELECT count(DISTINCT patient_key) FROM {GOLD}.fact_encounter) AS patients,
    (SELECT max(as_of_utc) FROM {GOLD}.call_queue) AS data_as_of,
    (SELECT max(model_version) FROM {GOLD}.call_queue) AS model_version""")

arrivals = spark.sql(f"""
    SELECT date_trunc('HOUR', last_modified) AS hour, source, count(*) AS files
    FROM {OPS}.file_manifest WHERE last_modified >= current_timestamp() - INTERVAL 48 HOURS
    GROUP BY ALL ORDER BY hour""").collect()

runs = spark.sql(f"""SELECT step, max_by(status, ended_at) AS status, max(ended_at) AS last_run,
                            max_by(rows_written, ended_at) AS rows_written
                     FROM {OPS}.pipeline_runs GROUP BY step ORDER BY last_run DESC""").collect()

model = {r.split: r for r in spark.table(f"{CATALOG}.careflow_ml.model_comparison")
         .filter("model = 'xgboost'").collect()}
cap_rows = spark.sql(f"""SELECT notes FROM {OPS}.pipeline_runs WHERE step = 'train_readmission'
                         ORDER BY ended_at DESC LIMIT 1""").collect()
cap = (cap_rows[0].notes or "") if cap_rows else ""

calls = spark.sql(f"""
    SELECT q.priority, q.facility_id, q.encounter_class, q.age_band_at_visit, q.risk, q.risk_band,
           q.discharge_utc, q.call_by_utc, q.top_reasons,
           (SELECT max_by(outcome, logged_at) FROM {OPS}.call_log c WHERE c.encounter_key = q.encounter_key) AS outcome
    FROM {GOLD}.call_queue q WHERE q.on_call_list ORDER BY q.priority""").collect()

snapshot = {
    "generated_at": iso(started.replace(tzinfo=None)),
    "notice": "Synthetic patients (Synthea) at fictional hospitals. Portfolio demo, not a clinical tool.",
    "pipeline": {
        "newest_file": iso(status.newest_file), "last_ingest": iso(status.last_ingest),
        "files_24h": status.files_24h, "data_as_of": iso(status.data_as_of),
        "runs": [{"step": r.step, "status": r.status, "last_run": iso(r.last_run), "rows": r.rows_written} for r in runs]},
    "quality": {"catch_rate_pct": float(status.catch_rate_pct or 0), "injected_problems": int(status.injected or 0),
                "quarantined": status.quarantined},
    "volume": {"patients": status.patients, "visits": status.visits, "lab_results": status.lab_results},
    "arrivals": [{"hour": iso(r.hour), "source": r.source, "files": r.files} for r in arrivals],
    "model": {"version": status.model_version, "name": "XGBoost + isotonic calibration",
              "test_roc_auc": round(float(model["test"].roc_auc), 3) if "test" in model else None,
              "test_pr_auc": round(float(model["test"].pr_auc), 3) if "test" in model else None,
              "weekly_capacity_note": next(iter(re.findall(r"reached=([\d.]+%)", cap)), None)},
    "call_list": [{"priority": r.priority, "hospital": HOSPITAL.get(r.facility_id, r.facility_id),
                   "stay": r.encounter_class, "age_band": r.age_band_at_visit, "risk": round(float(r.risk), 3),
                   "band": r.risk_band, "discharged": iso(r.discharge_utc), "call_by": iso(r.call_by_utc),
                   "reasons": (r.top_reasons or "").split("; ") if r.top_reasons else [],
                   "called": r.outcome is not None} for r in calls]}

# privacy test: nothing identifying may leave the platform
body = json.dumps(snapshot, default=str)
forbidden = ["patient_key", "encounter_key", "mrn", "health_card", "given_name", "family_name", "birth_date",
             "postal", "note"]
leaks = [k for k in forbidden if f'"{k}' in body]
hashes = re.findall(r"\b[0-9a-f]{32,}\b", body)
assert not leaks and not hashes, f"Snapshot would publish identifiers: {leaks or hashes[:3]}"

svc = blob_service()
container = svc.get_container_client(DEMO_CONTAINER)
if not container.exists():
    container.create_container()          # private: only the Function's managed identity reads it
from azure.storage.blob import ContentSettings
container.upload_blob(SNAPSHOT_BLOB, body.encode(), overwrite=True,
                      content_settings=ContentSettings(content_type="application/json", cache_control="no-cache"))
print(f"Published {len(body) / 1024:.1f} KB: {len(snapshot['call_list'])} call-list rows, "
      f"{len(snapshot['arrivals'])} hourly arrival points, privacy check passed.")
log_run(new_run_id("publish"), "publish_snapshot", started, "success", rows_written=len(snapshot["call_list"]),
        notes=f"{len(body)} bytes")
