# Databricks notebook source
# MAGIC %md
# MAGIC # CareFlow · shared configuration
# MAGIC Loaded by every other notebook with `%run ./00_config`. Change names here only.

# COMMAND ----------

import json
import uuid
from datetime import datetime, timezone

CATALOG = "workspace"                       # Free Edition's default catalog
OPS = f"{CATALOG}.careflow_ops"             # manifest, audit log, volumes
BRONZE = f"{CATALOG}.careflow_bronze"
SILVER = f"{CATALOG}.careflow_silver"
GOLD = f"{CATALOG}.careflow_gold"

spark.conf.set("spark.sql.session.timeZone", "UTC")   # all timestamps are stored and shown in UTC

STORAGE_ACCOUNT = "stcareflowzp01"
LANDING_CONTAINER = "landing"
SECRET_SCOPE, SECRET_KEY = "careflow", "storage-account-key"

VOLUME_LANDING = f"/Volumes/{CATALOG}/careflow_ops/landing"        # raw copies of Azure files
VOLUME_CHECKPOINTS = f"/Volumes/{CATALOG}/careflow_ops/checkpoints"

# source folder in landing -> bronze table
SOURCES = {
    "fhir": "bronze_fhir_bundles",
    "hl7": "bronze_hl7_messages",
    "lab_lab_a": "bronze_lab_results",
    "lab_lab_b": "bronze_lab_results",
    "claims": "bronze_claims",
}

# COMMAND ----------

def blob_service():
    """Azure Blob client. The key comes from the Databricks secret scope, never from code."""
    from azure.storage.blob import BlobServiceClient
    key = dbutils.secrets.get(SECRET_SCOPE, SECRET_KEY)
    return BlobServiceClient(f"https://{STORAGE_ACCOUNT}.blob.core.windows.net", credential=key)


def new_run_id(step: str) -> str:
    return f"{step}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"


def log_run(run_id: str, step: str, started: datetime, status: str, files_found=0, files_processed=0,
            rows_written=0, notes: str = ""):
    """One row per pipeline step in the audit table."""
    row = [(run_id, step, started, datetime.now(timezone.utc), status, int(files_found),
            int(files_processed), int(rows_written), notes)]
    schema = ("run_id string, step string, started_at timestamp, ended_at timestamp, status string, "
              "files_found long, files_processed long, rows_written long, notes string")
    spark.createDataFrame(row, schema).write.mode("append").saveAsTable(f"{OPS}.pipeline_runs")
    print(f"[{step}] {status}: found={files_found} processed={files_processed} rows={rows_written} {notes}")
