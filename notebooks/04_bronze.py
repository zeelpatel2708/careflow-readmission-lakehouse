# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Bronze: raw data into Delta tables (Auto Loader)
# MAGIC Bronze keeps every record **exactly as it arrived**, plus where and when it came from.
# MAGIC No cleaning happens here: duplicates, typos and broken values are kept, so any day can be
# MAGIC replayed and every Silver decision can be traced back to the raw record.
# MAGIC
# MAGIC Auto Loader remembers which files it has read (checkpoints), so each run only reads new files.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F

def with_lineage(df, source):
    path = F.col("_metadata.file_path")
    arrival = F.regexp_extract(path, r"arrival_date=(\d{4}-\d{2}-\d{2})", 1)
    month = F.regexp_extract(path, r"service_month=(\d{4}-\d{2})", 1)
    return (df.withColumn("_source", F.lit(source))
              .withColumn("_source_file", path)
              .withColumn("_file_modified", F.col("_metadata.file_modification_time"))
              # empty string -> NULL instead of a failed cast (serverless runs in strict ANSI mode)
              .withColumn("_arrival_date", F.when(arrival != "", F.to_date(arrival)))
              .withColumn("_service_month", F.when(month != "", month))
              .withColumn("_ingested_at", F.current_timestamp()))

def run_stream(df, table, name):
    """Run one Auto Loader stream to completion; return how many rows it added."""
    full = f"{BRONZE}.{table}"
    before = spark.table(full).count() if spark.catalog.tableExists(full) else 0
    q = (df.writeStream
           .option("checkpointLocation", f"{VOLUME_CHECKPOINTS}/{name}")
           .option("mergeSchema", "true")
           .trigger(availableNow=True)
           .toTable(full))
    q.awaitTermination()
    return spark.table(full).count() - before   # progress counts can be empty on serverless

# COMMAND ----------

def fhir_stream():
    raw = (spark.readStream.format("cloudFiles").option("cloudFiles.format", "text")
           .option("cloudFiles.schemaLocation", f"{VOLUME_CHECKPOINTS}/bronze_fhir_schema")
           .load(f"{VOLUME_LANDING}/fhir"))
    return (with_lineage(raw, "fhir")
            .withColumnRenamed("value", "raw_bundle")
            .withColumn("bundle_id", F.get_json_object("raw_bundle", "$.id"))
            .withColumn("bundle_sent_at", F.to_timestamp(F.get_json_object("raw_bundle", "$.timestamp"))))

def hl7_stream():
    # one message per line; HL7 segments inside a message are separated by \r, so split lines on \n only
    raw = (spark.readStream.format("cloudFiles").option("cloudFiles.format", "text")
           .option("cloudFiles.schemaLocation", f"{VOLUME_CHECKPOINTS}/bronze_hl7_schema")
           .option("lineSep", "\n").load(f"{VOLUME_LANDING}/hl7"))
    msh = F.split(F.split("raw_message", "\r").getItem(0), r"\|")
    return (with_lineage(raw.withColumnRenamed("value", "raw_message"), "hl7")
            .filter(F.length("raw_message") > 0)
            .withColumn("message_control_id", msh.getItem(9))
            .withColumn("message_type", msh.getItem(8)))

def csv_stream(folder, name):
    raw = (spark.readStream.format("cloudFiles").option("cloudFiles.format", "csv")
           .option("header", "true")
           .option("cloudFiles.inferColumnTypes", "false")          # bronze keeps everything as text
           .option("cloudFiles.schemaLocation", f"{VOLUME_CHECKPOINTS}/{name}_schema")
           .option("cloudFiles.schemaEvolutionMode", "addNewColumns")
           .load(f"{VOLUME_LANDING}/{folder}"))
    return with_lineage(raw, folder)

# COMMAND ----------

started = datetime.now(timezone.utc)
run_id = new_run_id("bronze")
counts = {
    "fhir": run_stream(fhir_stream(), "bronze_fhir_bundles", "bronze_fhir"),
    "hl7": run_stream(hl7_stream(), "bronze_hl7_messages", "bronze_hl7"),
    "lab_lab_a": run_stream(csv_stream("lab_lab_a", "bronze_lab_a"), "bronze_lab_results", "bronze_lab_a"),
    "lab_lab_b": run_stream(csv_stream("lab_lab_b", "bronze_lab_b"), "bronze_lab_results", "bronze_lab_b"),
    "claims": run_stream(csv_stream("claims", "bronze_claims"), "bronze_claims", "bronze_claims"),
}
log_run(run_id, "bronze", started, "success", rows_written=sum(counts.values()), notes=json.dumps(counts))

# COMMAND ----------

# MAGIC %md ## Check: row counts per Bronze table

# COMMAND ----------

display(spark.sql(f"""
SELECT 'bronze_fhir_bundles' AS table_name, COUNT(*) AS rows FROM {BRONZE}.bronze_fhir_bundles
UNION ALL SELECT 'bronze_hl7_messages', COUNT(*) FROM {BRONZE}.bronze_hl7_messages
UNION ALL SELECT 'bronze_lab_results',  COUNT(*) FROM {BRONZE}.bronze_lab_results
UNION ALL SELECT 'bronze_claims',       COUNT(*) FROM {BRONZE}.bronze_claims
"""))
