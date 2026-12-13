# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · Master Patient Index
# MAGIC The same person appears in four systems with different IDs and sometimes different spellings.
# MAGIC This notebook links every admission, lab and claim to one EHR patient:
# MAGIC
# MAGIC | Step | How | Used for |
# MAGIC |---|---|---|
# MAGIC | 1. Deterministic | exact hospital MRN, or provincial health card + province | admissions, labs, most claims |
# MAGIC | 2. Probabilistic | blocking on birth date (or postal + soundex), then a weighted score on name, birth date and postal code | claims with no health card |
# MAGIC | 3. Steward flags | field-by-field comparison with the golden record | typos, postal errors, day/month swaps |
# MAGIC
# MAGIC Output: `careflow_silver.mpi_xref`, one row per identity mention.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./08_gold_lib

# COMMAND ----------

started = datetime.now(timezone.utc)
golden = golden_patients(spark.table(f"{SILVER}.silver_patient"))
mentions = identity_mentions(spark.table(f"{SILVER}.silver_adt_stay"),
                             spark.table(f"{SILVER}.silver_lab_result"),
                             spark.table(f"{SILVER}.silver_claim"))
xref = master_patient_index(golden, mentions)
xref.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{SILVER}.mpi_xref")

summary = spark.sql(f"""
SELECT source, match_method, COUNT(*) AS mentions,
       SUM(CAST(name_mismatch AS INT)) AS name_mismatches,
       SUM(CAST(postal_mismatch AS INT)) AS postal_mismatches,
       SUM(CAST(dob_swapped AS INT)) AS dob_day_month_swaps
FROM {SILVER}.mpi_xref GROUP BY ALL ORDER BY source, mentions DESC""")
display(summary)

# COMMAND ----------

# MAGIC %md ## How accurate is the probabilistic matching?
# MAGIC Claims carry no MRN, but each claim belongs to a known visit, so the true patient is known.
# MAGIC Precision = correct links / links made; recall = correct links / claims that should be linked.

# COMMAND ----------

truth = (spark.table(f"{SILVER}.silver_encounter")
         .select(F.concat(F.lit("CLM-"), F.substring("encounter_id", -12, 12)).alias("record_key"),
                 F.col("patient_id").alias("true_patient_id")))
prob = (spark.table(f"{SILVER}.mpi_xref").filter("source = 'claims' AND match_method <> 'health_card'")
        .join(truth, "record_key"))
acc = prob.agg(
    F.count("*").alias("claims_without_health_card"),
    F.sum(F.when(F.col("patient_id").isNotNull(), 1).otherwise(0)).alias("linked"),
    F.sum(F.when(F.col("patient_id") == F.col("true_patient_id"), 1).otherwise(0)).alias("linked_correctly"),
    F.sum(F.when(F.col("match_method") == "needs_review", 1).otherwise(0)).alias("sent_to_review"),
).withColumn("precision_pct", F.round(100 * F.col("linked_correctly") / F.col("linked"), 2)) \
 .withColumn("recall_pct", F.round(100 * F.col("linked_correctly") / F.col("claims_without_health_card"), 2))
display(acc)
r = acc.collect()[0]
log_run(new_run_id("mpi"), "master_patient_index", started, "success", rows_written=spark.table(f"{SILVER}.mpi_xref").count(),
        notes=f"probabilistic precision={r.precision_pct}% recall={r.recall_pct}%")
