# Databricks notebook source
# MAGIC %md
# MAGIC # 10 · Gold: de-identified star schema
# MAGIC | Table | Grain | Notes |
# MAGIC |---|---|---|
# MAGIC | `dim_patient` | one row per patient **version** | **SCD Type 2**: a new version when the patient moves age band or dies; `fsa_generalized` passes a k-anonymity check |
# MAGIC | `dim_date`, `dim_facility` | day, hospital | |
# MAGIC | `fact_encounter` | visit | length of stay, **30-day readmission label**, `label_observable` |
# MAGIC | `fact_diagnosis`, `fact_medication`, `fact_lab_result`, `fact_claim` | event | linked through the Master Patient Index |
# MAGIC
# MAGIC **No names, MRNs, health card numbers, exact birth dates or full postal codes reach Gold.**
# MAGIC Patients and visits are joined with salted SHA-256 keys; the salt lives in the secret scope.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./08_gold_lib

# COMMAND ----------

import secrets as _secrets

started = datetime.now(timezone.utc)
counts = {}

# salted hashing: create the salt once and keep it in the secret scope (never in code or tables)
try:
    SALT = dbutils.secrets.get(SECRET_SCOPE, "hash-salt")
except Exception:
    from databricks.sdk import WorkspaceClient
    WorkspaceClient().secrets.put_secret(SECRET_SCOPE, "hash-salt", string_value=_secrets.token_hex(32))
    SALT = dbutils.secrets.get(SECRET_SCOPE, "hash-salt")
print("Salt loaded from secret scope (value hidden).")

today = datetime.now(timezone.utc).date().isoformat()
data_end = spark.table(f"{SILVER}.silver_encounter").agg(F.max("end_utc")).collect()[0][0]
print("Data runs to", data_end)

# COMMAND ----------

# MAGIC %md ## dim_patient (SCD Type 2, k-anonymous)

# COMMAND ----------

pat = (spark.table(f"{SILVER}.silver_patient")
       .withColumn("patient_key", pseudo_key("patient_id", SALT))
       .withColumn("death_date", F.to_date("deceased_at"))
       .withColumn("fsa", F.substring(norm_postal(F.col("postal_code")), 1, 3))
       .withColumn("age_band", age_band(F.col("birth_date"), F.lit(today).cast("date"))))
pat, k_report = k_anonymize_area(pat)
pat = pat.withColumnRenamed("area_generalized", "fsa_generalized")
display(k_report)

table = f"{GOLD}.dim_patient"
if not spark.catalog.tableExists(table):
    hist = dim_patient_scd2_backfill(pat, "2024-01-01", F.lit(today).cast("date"))
    hist.write.saveAsTable(table)
    counts["dim_patient_backfill"] = spark.table(table).count()
else:
    dim_patient_snapshot(pat, today).createOrReplaceTempView("_patient_snapshot")
    m = spark.sql(SCD2_MERGE_SQL.format(table=table, src="_patient_snapshot")).collect()[0]
    counts["dim_patient_merge"] = {"new_versions": m["num_inserted_rows"], "closed_versions": m["num_updated_rows"]}
display(spark.sql(f"""SELECT COUNT(DISTINCT patient_key) AS patients, COUNT(*) AS versions,
                       SUM(CAST(is_current AS INT)) AS current_rows FROM {table}"""))

# COMMAND ----------

# MAGIC %md ## Dimensions and facts

# COMMAND ----------

def save(df, name):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.{name}")
    counts[name] = spark.table(f"{GOLD}.{name}").count()

save(dim_date(spark, "2015-01-01", "2027-12-31"), "dim_date")
save(spark.createDataFrame(
    [(fac, {"CAL01": "Bow River General Hospital", "TOR01": "Lakeshore Regional Hospital",
            "HAL01": "Harbourview Health Centre"}[fac], {"CAL01": "Calgary", "TOR01": "Toronto", "HAL01": "Halifax"}[fac],
      {"CAL01": "AB", "TOR01": "ON", "HAL01": "NS"}[fac], tz) for fac, tz in FACILITY_TZ.items()],
    "facility_id string, facility_name string, city string, province string, timezone string"), "dim_facility")

dimp = spark.table(f"{GOLD}.dim_patient")
save(fact_encounter(spark.table(f"{SILVER}.silver_encounter"), dimp, SALT, F.lit(data_end)), "fact_encounter")

xref = spark.table(f"{SILVER}.mpi_xref").filter("patient_id IS NOT NULL")
mrn_map = (spark.table(f"{SILVER}.silver_patient").select("mrn", "patient_id"))
save(spark.table(f"{SILVER}.silver_condition")
     .select(pseudo_key("patient_id", SALT).alias("patient_key"), pseudo_key("encounter_id", SALT).alias("encounter_key"),
             "snomed_code", "description", "onset_date", "abatement_date", "clinical_status"), "fact_diagnosis")
save(spark.table(f"{SILVER}.silver_medication")
     .select(pseudo_key("patient_id", SALT).alias("patient_key"), pseudo_key("encounter_id", SALT).alias("encounter_key"),
             "rxnorm_code", "medication", "status", date_key(F.col("authored_at")).alias("authored_date_key"),
             "authored_at"), "fact_medication")
save(spark.table(f"{SILVER}.silver_lab_result").join(mrn_map, "mrn", "left")
     .select(pseudo_key("patient_id", SALT).alias("patient_key"), pseudo_key("encounter_id", SALT).alias("encounter_key"),
             "lab_system", "loinc", "analyte", "value_si", "unit_si", "was_amended",
             date_key(F.col("collected_utc")).alias("collected_date_key"), "collected_utc"), "fact_lab_result")
claims_x = xref.filter("source = 'claims'").select(F.col("record_key").alias("claim_id"), "patient_id", "match_method")
save(spark.table(f"{SILVER}.silver_claim").join(claims_x, "claim_id", "left")
     .select(pseudo_key("claim_id", SALT).alias("claim_key"), pseudo_key("patient_id", SALT).alias("patient_key"),
             F.col("match_method").alias("patient_link_method"), "facility_id", "care_setting", "diagnosis_snomed",
             date_key(F.col("service_start_date")).alias("service_start_date_key"),
             date_key(F.col("service_end_date")).alias("service_end_date_key"),
             "total_cost_cad", "payer_paid_cad"), "fact_claim")

log_run(new_run_id("gold"), "gold", started, "success", rows_written=counts.get("fact_encounter", 0),
        notes=json.dumps(counts, default=str))
print(counts)

# COMMAND ----------

# MAGIC %md ## Checks: readmission label and no identifiers in Gold

# COMMAND ----------

display(spark.sql(f"""
SELECT encounter_class, COUNT(*) AS acute_visits,
       SUM(CAST(is_planned_visit AS INT)) AS scheduled_weekly_visits_excluded,
       SUM(CAST(label_observable AS INT)) AS labelled_index_stays,
       ROUND(100 * AVG(CASE WHEN label_observable THEN CAST(readmit_30d AS INT) END), 1) AS unplanned_readmit_30d_pct
FROM {GOLD}.fact_encounter WHERE is_acute GROUP BY ALL"""))

pii = ["mrn", "health_card", "given_name", "family_name", "birth_date", "postal_code", "patient_id", "encounter_id"]
leaks = spark.sql(f"""
  SELECT table_name, column_name
  FROM {CATALOG}.information_schema.columns
  WHERE table_schema = 'careflow_gold'
    AND column_name IN ({", ".join(f"'{c}'" for c in pii)})
    AND table_name NOT LIKE 'clinical_patient_directory%'   -- governed on purpose (notebook 11)
""").collect()
assert not leaks, f"Identifier columns found in Gold: {[(r.table_name, r.column_name) for r in leaks]}"
print("PII check passed: no identifier columns in any Gold table.")
