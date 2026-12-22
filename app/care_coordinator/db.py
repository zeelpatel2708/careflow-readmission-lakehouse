"""Data access for the care coordinator app.

The app runs as its own service principal and talks to a Databricks SQL warehouse. Unity Catalog applies the
same row filter and column masks to the app as to any user (see notebook 11), so the app can only show what
its identity is entitled to see.
"""
import os

import pandas as pd
from databricks import sql
from databricks.sdk.core import Config

CATALOG = os.getenv("CAREFLOW_CATALOG", "workspace")
GOLD, OPS = f"{CATALOG}.careflow_gold", f"{CATALOG}.careflow_ops"

_cfg = Config()          # picks up the app's own credentials automatically inside Databricks Apps
_conn = None


def _connect():
    return sql.connect(server_hostname=_cfg.host,
                       http_path=f"/sql/1.0/warehouses/{os.environ['DATABRICKS_WAREHOUSE_ID']}",
                       credentials_provider=lambda: _cfg.authenticate)


def query(statement: str, params: dict | None = None) -> pd.DataFrame:
    """Run a query with named parameters (:name). Reconnects once if the connection went stale."""
    global _conn
    for attempt in (1, 2):
        try:
            if _conn is None:
                _conn = _connect()
            with _conn.cursor() as cur:
                cur.execute(statement, params or {})
                if cur.description is None:
                    return pd.DataFrame()
                return cur.fetchall_arrow().to_pandas()
        except Exception:
            _conn = None
            if attempt == 2:
                raise


def call_list() -> pd.DataFrame:
    """Recent discharges with risk, joined to the governed patient directory (names only if entitled)."""
    return query(f"""
        SELECT q.*, d.given_name, d.family_name, d.mrn, d.city, d.province, d.birth_date,
               c.last_outcome, c.last_call_at, c.calls
        FROM {GOLD}.call_queue q
        LEFT JOIN {GOLD}.clinical_patient_directory d ON d.patient_key = q.patient_key
        LEFT JOIN (SELECT encounter_key, max_by(outcome, logged_at) AS last_outcome,
                          max(logged_at) AS last_call_at, count(*) AS calls
                   FROM {OPS}.call_log GROUP BY encounter_key) c ON c.encounter_key = q.encounter_key
        ORDER BY q.priority NULLS LAST, q.risk DESC""")


def call_history(encounter_key: str) -> pd.DataFrame:
    return query(f"""SELECT logged_at, outcome, note, logged_by FROM {OPS}.call_log
                     WHERE encounter_key = :ek ORDER BY logged_at DESC""", {"ek": encounter_key})


def call_script(encounter_key: str) -> pd.DataFrame:
    """AI-drafted call script for this discharge (notebook 21). Empty if not drafted yet."""
    try:
        return query(f"""SELECT script, guardrail_status, guardrail_notes, model_attempts, sources, topics,
                                chat_endpoint, retrieval_method, generated_at
                         FROM {GOLD}.call_scripts WHERE encounter_key = :ek""", {"ek": encounter_key})
    except Exception:                      # table not created yet
        return pd.DataFrame()


def recent_calls(limit: int = 50) -> pd.DataFrame:
    return query(f"""SELECT logged_at, outcome, note, logged_by, encounter_key FROM {OPS}.call_log
                     ORDER BY logged_at DESC LIMIT {int(limit)}""")


def log_call(encounter_key: str, patient_key: str, outcome: str, note: str, logged_by: str) -> None:
    query(f"""INSERT INTO {OPS}.call_log
              VALUES (:ek, :pk, :outcome, :note, :by, current_timestamp())""",
          {"ek": encounter_key, "pk": patient_key, "outcome": outcome, "note": note, "by": logged_by})


def live_status() -> dict:
    """Is the pipeline alive? Newest file from the Azure feed, last runs, data quality."""
    s = query(f"""SELECT
        (SELECT max(last_modified) FROM {OPS}.file_manifest) AS newest_file,
        (SELECT count(*) FROM {OPS}.file_manifest
          WHERE last_modified >= current_timestamp() - INTERVAL 24 HOURS) AS files_24h,
        (SELECT max(copied_at) FROM {OPS}.file_manifest) AS last_ingest,
        (SELECT round(100 * sum(caught) / sum(injected), 2) FROM {OPS}.chaos_scorecard
          WHERE status = 'checked') AS catch_rate_pct,
        (SELECT count(*) FROM {OPS}.quarantine) AS quarantined,
        (SELECT max(built_at) FROM {GOLD}.call_queue) AS queue_built,
        (SELECT max(as_of_utc) FROM {GOLD}.call_queue) AS data_as_of,
        (SELECT max(model_version) FROM {GOLD}.call_queue) AS model_version,
        current_timestamp() AS now_utc""").iloc[0].to_dict()
    s["runs"] = query(f"""SELECT step, max_by(status, ended_at) AS status, max(ended_at) AS last_run,
                                 max_by(rows_written, ended_at) AS rows_written
                          FROM {OPS}.pipeline_runs GROUP BY step ORDER BY last_run DESC""")
    return s
