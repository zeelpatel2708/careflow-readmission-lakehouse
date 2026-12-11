# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Silver: clean, conformed, trustworthy tables
# MAGIC | Silver table | Built from | Key rules |
# MAGIC |---|---|---|
# MAGIC | `silver_patient` | FHIR Patient | latest version per patient |
# MAGIC | `silver_encounter` | FHIR Encounter | **MERGE**: newer versions update, *entered-in-error* deletes |
# MAGIC | `silver_condition`, `silver_medication` | FHIR | latest per resource id |
# MAGIC | `silver_adt_event`, `silver_adt_stay` | HL7 v2 | duplicates removed, local time → UTC, DST flag, A01/A03 paired in any order |
# MAGIC | `silver_lab_result` | Lab A + Lab B | **MERGE**: SI units, exact repeats removed, corrected results win |
# MAGIC | `silver_claim` | Claims | costs and dates typed, missing health card flagged |
# MAGIC | `careflow_ops.quarantine` | all | every rejected record with the rule it failed |
# MAGIC
# MAGIC Re-running is safe: every table is rebuilt or merged from Bronze, so the result is the same.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./05_silver_lib

# COMMAND ----------

spark.conf.set("spark.sql.session.timeZone", "UTC")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {OPS}.answer_key")
started = datetime.now(timezone.utc)
run_id = new_run_id("silver")

bronze_fhir = spark.table(f"{BRONZE}.bronze_fhir_bundles")
bronze_hl7 = spark.table(f"{BRONZE}.bronze_hl7_messages")
bronze_lab = spark.table(f"{BRONZE}.bronze_lab_results")
bronze_claims = spark.table(f"{BRONZE}.bronze_claims")


def overwrite(df, table):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
    return spark.table(table).count()


def merge(df, table, key, matched_delete=None, matched_update_if=None, insert_if=None):
    """Upsert df into a Delta table. Creates the table on the first run."""
    if not spark.catalog.tableExists(table):
        first = df.filter(insert_if.replace("s.", "")) if insert_if else df   # same rule as the MERGE insert
        first.write.saveAsTable(table)
        return {"inserted": spark.table(table).count(), "updated": 0, "deleted": 0}
    df.createOrReplaceTempView("_merge_src")
    clauses = []
    if matched_delete:
        clauses.append(f"WHEN MATCHED AND {matched_delete} THEN DELETE")
    clauses.append(f"WHEN MATCHED{' AND ' + matched_update_if if matched_update_if else ''} THEN UPDATE SET *")
    clauses.append(f"WHEN NOT MATCHED{' AND ' + insert_if if insert_if else ''} THEN INSERT *")
    m = spark.sql(f"MERGE INTO {table} t USING _merge_src s ON t.{key} = s.{key} " + " ".join(clauses)).collect()[0]
    return {"inserted": m["num_inserted_rows"], "updated": m["num_updated_rows"], "deleted": m["num_deleted_rows"]}

counts = {}

# COMMAND ----------

# MAGIC %md ## FHIR → patients, encounters, conditions, medications

# COMMAND ----------

res = fhir_resources(bronze_fhir)
counts["silver_patient"] = overwrite(silver_patients(res), f"{SILVER}.silver_patient")
patients = spark.table(f"{SILVER}.silver_patient")

enc, q_enc = silver_encounters(res, patients)
counts["silver_encounter_merge"] = merge(
    enc, f"{SILVER}.silver_encounter", "encounter_id",
    matched_delete="s.status = 'entered-in-error'",                 # cancelled visits are removed
    matched_update_if="s.version > t.version OR s.bundle_sent_at > t.bundle_sent_at",
    insert_if="s.status <> 'entered-in-error'")
counts["silver_condition"] = overwrite(silver_conditions(res), f"{SILVER}.silver_condition")
counts["silver_medication"] = overwrite(silver_medications(res), f"{SILVER}.silver_medication")
print(counts)

# COMMAND ----------

# MAGIC %md ## HL7 v2 → admission events and stays

# COMMAND ----------

events, q_hl7 = hl7_split(hl7_events(bronze_hl7))
counts["silver_adt_event"] = overwrite(events.drop("raw_message"), f"{SILVER}.silver_adt_event")
counts["silver_adt_stay"] = overwrite(adt_stays(spark.table(f"{SILVER}.silver_adt_event")),
                                      f"{SILVER}.silver_adt_stay")
print(counts)

# COMMAND ----------

# MAGIC %md ## Labs and claims

# COMMAND ----------

labs, q_lab = silver_labs(bronze_lab, spark)
counts["silver_lab_result_merge"] = merge(
    labs, f"{SILVER}.silver_lab_result", "accession_id",
    matched_update_if="s.reported_utc > t.reported_utc OR (s.was_amended AND NOT t.was_amended)")
claims, q_cl = silver_claims(bronze_claims)
counts["silver_claim"] = overwrite(claims, f"{SILVER}.silver_claim")

# COMMAND ----------

# MAGIC %md ## Quarantine

# COMMAND ----------

q_all = q_enc.unionByName(q_hl7).unionByName(q_lab).unionByName(q_cl)
counts["quarantine"] = overwrite(q_all, f"{OPS}.quarantine")
log_run(run_id, "silver", started, "success", rows_written=counts["quarantine"],
        notes=json.dumps(counts, default=str))
display(spark.sql(f"SELECT source, rule, COUNT(*) AS records FROM {OPS}.quarantine GROUP BY ALL ORDER BY source, records DESC"))

# COMMAND ----------

# MAGIC %md ## Check: Silver row counts

# COMMAND ----------

display(spark.sql(f"""
SELECT 'silver_patient' AS table_name, COUNT(*) AS rows FROM {SILVER}.silver_patient
UNION ALL SELECT 'silver_encounter',  COUNT(*) FROM {SILVER}.silver_encounter
UNION ALL SELECT 'silver_condition',  COUNT(*) FROM {SILVER}.silver_condition
UNION ALL SELECT 'silver_medication', COUNT(*) FROM {SILVER}.silver_medication
UNION ALL SELECT 'silver_adt_event',  COUNT(*) FROM {SILVER}.silver_adt_event
UNION ALL SELECT 'silver_adt_stay',   COUNT(*) FROM {SILVER}.silver_adt_stay
UNION ALL SELECT 'silver_lab_result', COUNT(*) FROM {SILVER}.silver_lab_result
UNION ALL SELECT 'silver_claim',      COUNT(*) FROM {SILVER}.silver_claim
UNION ALL SELECT 'quarantine',        COUNT(*) FROM {OPS}.quarantine
"""))
