# Databricks notebook source
# MAGIC %md
# MAGIC # 13 · Patient 360 feature table
# MAGIC One row per index stay (inpatient or emergency, excluding scheduled weekly visits) with everything known **at the moment of discharge**:
# MAGIC visit history, chronic conditions, medications, latest key labs, recent care cost, and the
# MAGIC 30-day readmission label. Output: `careflow_gold.patient_360_features`.
# MAGIC
# MAGIC **Leakage test ("time travel")**: features are rebuilt after deleting every event from a cutoff date
# MAGIC onwards. For stays that ended before the cutoff the features must be identical. If any feature
# MAGIC peeked into the future, this test fails.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./12_ml_lib

# COMMAND ----------

started = datetime.now(timezone.utc)
T = lambda name: spark.table(f"{GOLD}.{name}")
features = patient_360(T("fact_encounter"), T("dim_patient"), T("fact_diagnosis"), T("fact_medication"),
                       T("fact_lab_result"), T("fact_claim"))
features.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.patient_360_features")
f = spark.table(f"{GOLD}.patient_360_features")
display(f.groupBy("encounter_class").agg(
    F.count("*").alias("stays"), F.sum(F.col("label_observable").cast("int")).alias("labelled"),
    F.round(100 * F.avg(F.when(F.col("label_observable"), F.col("readmit_30d").cast("int"))), 1).alias("readmit_pct")))

# COMMAND ----------

# MAGIC %md ## How do readmitted and not-readmitted stays differ? (labelled stays only)

# COMMAND ----------

display(f.filter("label_observable").groupBy("readmit_30d").agg(
    *[F.round(F.avg(c), 2).alias(c) for c in ["inpatient_365d", "emergency_365d", "prior_readmissions_365d",
                                               "active_conditions", "distinct_meds_365d", "abnormal_key_labs",
                                               "age_band_ordinal", "length_of_stay_days"]]))

# COMMAND ----------

# MAGIC %md ## Leakage test: delete the future, rebuild, compare

# COMMAND ----------

# The scheduled job skips this (it passes run_leakage_test=false); run it by hand after changing features.
dbutils.widgets.text("run_leakage_test", "true")
if dbutils.widgets.get("run_leakage_test").lower() != "true":
    log_run(new_run_id("features"), "patient_360", started, "success", rows_written=f.count(),
            notes="leakage_test=skipped (scheduled run)")
    dbutils.notebook.exit("features rebuilt; leakage test skipped")

cutoff = "2026-01-01"
c = F.lit(cutoff).cast("timestamp")
cut = patient_360(
    T("fact_encounter").filter(F.col("start_utc") < c),
    T("dim_patient"),
    T("fact_diagnosis").filter(F.col("onset_date") < F.lit(cutoff).cast("date")),
    T("fact_medication").filter(F.col("authored_at") < c),
    T("fact_lab_result").filter(F.col("collected_utc") < c),
    T("fact_claim").filter(F.to_date(F.col("service_end_date_key").cast("string"), "yyyyMMdd") < F.lit(cutoff).cast("date")))
cols = ["encounter_key"] + FEATURES
before = f.filter(F.col("end_utc") < c).select(cols)
after = cut.filter(F.col("end_utc") < c).select(cols)
diff = before.exceptAll(after).count() + after.exceptAll(before).count()
print(f"Stays before {cutoff}: {before.count():,} | rows that changed when the future was deleted: {diff}")
assert diff == 0, "Feature leakage: some features use information from after discharge"
print("Leakage test passed: every feature uses only information available at discharge.")
log_run(new_run_id("features"), "patient_360", started, "success", rows_written=f.count(), notes="leakage_test=passed")
