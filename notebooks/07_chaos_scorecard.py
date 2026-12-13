# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Chaos scorecard
# MAGIC The generator injected realistic problems into the hospital feeds and wrote every one to an
# MAGIC **answer key** (`chaos_ledger.csv`). The pipeline never reads that file; this notebook only uses it
# MAGIC afterwards to measure how many problems the pipeline caught.
# MAGIC
# MAGIC * **injected**: problems on records that reached the lakehouse
# MAGIC * **caught**: the pipeline flagged, fixed or quarantined that exact record
# MAGIC * **false_alarms**: flagged records with no injected problem at all
# MAGIC * **flagged_due_to_other_issue**: flagged because of a *different* injected problem on the same record
# MAGIC   (for example an admit message pushed after its discharge is both "late" and "out of order")
# MAGIC
# MAGIC Note: Synthea's own lab data already contains identical rows, so some lab "false alarms" are
# MAGIC real duplicates the pipeline correctly removed.
# MAGIC
# MAGIC Before running: upload `chaos_ledger.csv` to the volume `careflow_ops.answer_key`.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./05_silver_lib

# COMMAND ----------

spark.conf.set("spark.sql.session.timeZone", "UTC")
started = datetime.now(timezone.utc)
ledger = spark.read.option("header", True).csv(f"/Volumes/{CATALOG}/careflow_ops/answer_key/chaos_ledger.csv")

bronze_fhir = spark.table(f"{BRONZE}.bronze_fhir_bundles")
res = fhir_resources(bronze_fhir)
# recompute encounters incl. cancelled ones (the Silver table no longer holds deleted visits)
enc_all, _ = silver_encounters(res, spark.table(f"{SILVER}.silver_patient"))

card = chaos_scorecard(spark, ledger, {
    "bronze_fhir": bronze_fhir,
    "bronze_hl7": spark.table(f"{BRONZE}.bronze_hl7_messages"),
    "bronze_lab": spark.table(f"{BRONZE}.bronze_lab_results"),
    "bronze_claims": spark.table(f"{BRONZE}.bronze_claims"),
    "resources": res,
    "encounters": enc_all,
    "hl7_events": spark.table(f"{SILVER}.silver_adt_event"),
    "stays": spark.table(f"{SILVER}.silver_adt_stay"),
    "labs": spark.table(f"{SILVER}.silver_lab_result"),
    "claims": spark.table(f"{SILVER}.silver_claim"),
    "quarantine": spark.table(f"{OPS}.quarantine"),
    "mpi": spark.table(f"{SILVER}.mpi_xref") if spark.catalog.tableExists(f"{SILVER}.mpi_xref") else None,
})
card.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{OPS}.chaos_scorecard")
display(spark.table(f"{OPS}.chaos_scorecard"))

# COMMAND ----------

# MAGIC %md ## Headline number

# COMMAND ----------

tot = spark.sql(f"""
SELECT SUM(injected) AS injected, SUM(caught) AS caught, SUM(false_alarms) AS false_alarms,
       ROUND(100 * SUM(caught) / SUM(injected), 2) AS catch_rate_pct
FROM {OPS}.chaos_scorecard WHERE status = 'checked'
""").collect()[0]
print(f"Caught {tot.caught:,} of {tot.injected:,} injected data problems ({tot.catch_rate_pct}%), "
      f"{tot.false_alarms:,} unexplained flags.")
log_run(new_run_id("scorecard"), "chaos_scorecard", started, "success",
        notes=f"catch_rate={tot.catch_rate_pct}% injected={tot.injected} caught={tot.caught}")
