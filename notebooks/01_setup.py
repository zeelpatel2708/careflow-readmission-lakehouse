# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Setup
# MAGIC Creates the schemas, volumes and operations tables, then checks the connection to Azure.
# MAGIC Safe to run more than once.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

for schema in ("careflow_ops", "careflow_bronze", "careflow_silver", "careflow_gold"):
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{schema}")
for vol in ("landing", "checkpoints"):
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {OPS}.{vol}")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {OPS}.file_manifest (
  blob_path      STRING    COMMENT 'Path inside the Azure landing container',
  source         STRING    COMMENT 'fhir | hl7 | lab_lab_a | lab_lab_b | claims',
  etag           STRING    COMMENT 'Azure version tag; a changed file gets a new etag',
  size_bytes     BIGINT,
  last_modified  TIMESTAMP COMMENT 'When the file landed in Azure',
  copied_at      TIMESTAMP COMMENT 'When Databricks copied it to the volume',
  run_id         STRING
) COMMENT 'Every Azure file Databricks has taken in. Re-runs skip files already listed here.'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {OPS}.pipeline_runs (
  run_id STRING, step STRING, started_at TIMESTAMP, ended_at TIMESTAMP, status STRING,
  files_found BIGINT, files_processed BIGINT, rows_written BIGINT, notes STRING
) COMMENT 'Audit log: one row per pipeline step run'
""")
print("Schemas, volumes and ops tables are ready.")

# COMMAND ----------

# Connection check: the secret exists and Azure answers
svc = blob_service()
containers = [c.name for c in svc.list_containers()]
print("Azure containers:", containers)
assert "landing" in containers and "replay" in containers, "Expected landing and replay containers"
print("Connection to Azure works.")
