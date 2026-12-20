# Databricks notebook source
# MAGIC %md
# MAGIC # 17 · This week's call list (for the care coordinator app)
# MAGIC Training (notebook 14) and scoring are separate, as in production: this notebook **loads the champion
# MAGIC model from the Unity Catalog registry** and scores every patient discharged in the last 7 days,
# MAGIC including the newest stays that arrived from the live Azure feed.
# MAGIC
# MAGIC * Patients already back in hospital are removed; each patient appears once.
# MAGIC * The 20 highest-risk patients go on the call list (the care team's weekly capacity).
# MAGIC * **Call-by date** = discharge + the window recommended by the survival analysis (notebook 15).
# MAGIC * Output: `careflow_gold.call_queue` (de-identified) and the empty log `careflow_ops.call_log`,
# MAGIC   where the app saves each call. Names are looked up only inside the app, through the governed directory.
# MAGIC
# MAGIC Run order for fresh data: 03 → 04 → 06 → 09 → 10 → 11 → 13 → **17**.

# COMMAND ----------

# MAGIC %pip install -q xgboost shap

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./12_ml_lib

# COMMAND ----------

import mlflow
import shap

CALLS_PER_WEEK, WINDOW_DAYS = 20, 7
MODEL_NAME = f"{CATALOG}.careflow_ml.readmission_risk"
started = datetime.now(timezone.utc)

mlflow.set_registry_uri("databricks-uc")
champion = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
inner = champion.unwrap_python_model()          # champion model + isotonic calibrator
print(f"Loaded {MODEL_NAME} version {version}")

# data clock: the newest discharge that has arrived (the live feed keeps this close to "now")
as_of = spark.table(f"{GOLD}.fact_encounter").filter(F.col("end_utc") <= F.current_timestamp()) \
             .agg(F.max("end_utc")).collect()[0][0]
print("Newest discharge in the data:", as_of)

feat = spark.table(f"{GOLD}.patient_360_features")
recent = (feat.filter(F.col("end_utc") > F.lit(as_of) - F.expr(f"INTERVAL {WINDOW_DAYS + 1} DAYS"))
              .join(spark.table(f"{GOLD}.fact_encounter").select("encounter_key", "days_to_readmission"),
                    "encounter_key", "left")
              .withColumnRenamed("end_utc", "discharge_utc"))
pdf = recent.toPandas()
print(f"{len(pdf):,} stays discharged in the last {WINDOW_DAYS} days")

# COMMAND ----------

# MAGIC %md ## Score, explain, rank

# COMMAND ----------

X = pdf[FEATURES].astype(float)
risk = np.asarray(champion.predict(X)) if len(pdf) else np.array([])

model = inner.model
if len(pdf) and model.__class__.__name__.startswith("XGB"):
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = (sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv))[:, :len(FEATURES)]
elif len(pdf):
    bg = X.sample(min(len(X), 100), random_state=1)
    sv = shap.Explainer(lambda A: model.predict_proba(pd.DataFrame(A, columns=FEATURES))[:, 1], bg)(X).values
reasons = top_reasons(sv, X, k=3) if len(pdf) else []

cuts = spark.sql(f"""SELECT MIN(CASE WHEN risk_band = 'High' THEN risk END) AS high,
                            MIN(CASE WHEN risk_band = 'Medium' THEN risk END) AS med
                     FROM {GOLD}.readmission_predictions""").collect()[0]
# One call window for everyone on the list: the High band's survival-analysis recommendation (notebook 15).
# Medium and Low bands have too few readmissions for a reliable timing estimate of their own.
try:
    high_days = int(spark.table(f"{GOLD}.readmission_timing").filter("risk_band = 'High'")
                         .collect()[0].recommended_call_within_days)
except Exception:
    high_days = 7
call_within = {"High": high_days, "Medium": high_days, "Low": high_days}
print("Risk band cut-offs:", round(cuts.high, 4), round(cuts.med, 4), "| call within (days):", call_within)

queue = build_call_queue(pdf, risk, reasons, as_of, cuts.high, cuts.med, call_within,
                         calls_per_week=CALLS_PER_WEEK, window_days=WINDOW_DAYS)
keep = ["priority", "on_call_list", "encounter_key", "patient_key", "facility_id", "encounter_class",
        "age_band_at_visit", "gender", "discharge_utc", "days_since_discharge", "call_by_utc", "risk", "risk_band",
        "top_reasons", "prior_readmissions_365d", "inpatient_365d", "emergency_365d", "active_conditions",
        "distinct_meds_365d", "abnormal_key_labs", "already_readmitted", "as_of_utc"]
queue = queue[keep].assign(model_version=str(version), built_at=pd.Timestamp.now(tz="UTC"))
queue["priority"] = queue["priority"].astype("Int64")           # empty for patients not ranked
counts = ["prior_readmissions_365d", "inpatient_365d", "emergency_365d", "active_conditions",
          "distinct_meds_365d", "abnormal_key_labs"]
queue[counts] = queue[counts].fillna(0).astype("int64")
schema = ("priority long, on_call_list boolean, encounter_key string, patient_key string, facility_id string, "
          "encounter_class string, age_band_at_visit string, gender string, discharge_utc timestamp, "
          "days_since_discharge double, call_by_utc timestamp, risk double, risk_band string, top_reasons string, "
          "prior_readmissions_365d long, inpatient_365d long, emergency_365d long, active_conditions long, "
          "distinct_meds_365d long, abnormal_key_labs long, already_readmitted boolean, as_of_utc timestamp, "
          "model_version string, built_at timestamp")
(spark.createDataFrame(queue, schema)
      .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.call_queue"))

spark.sql(f"""CREATE TABLE IF NOT EXISTS {OPS}.call_log (
  encounter_key STRING, patient_key STRING, outcome STRING, note STRING,
  logged_by STRING, logged_at TIMESTAMP) COMMENT 'One row per call made from the care coordinator app'""")

q = spark.table(f"{GOLD}.call_queue")
on_list = q.filter("on_call_list").count()
display(q.groupBy("risk_band").agg(F.count("*").alias("recent_stays"),
                                   F.sum(F.col("on_call_list").cast("int")).alias("on_call_list"),
                                   F.sum(F.col("already_readmitted").cast("int")).alias("already_back"),
                                   F.round(F.avg("risk"), 3).alias("avg_risk")).orderBy(F.desc("avg_risk")))
display(q.filter("on_call_list").orderBy("priority")
         .select("priority", "facility_id", "encounter_class", "age_band_at_visit", "risk", "risk_band",
                 "call_by_utc", "top_reasons"))
log_run(new_run_id("queue"), "call_queue", started, "success", rows_written=len(queue),
        notes=f"on_list={on_list} model_version={version} as_of={as_of}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Give the app access (run once, after you create the app)
# MAGIC A Databricks App runs as its own **service principal**. Paste its **application ID** (from the app's
# MAGIC *Authorization* tab) into the widget at the top, then run this cell. It grants read access to the call list and
# MAGIC status tables, write access to the call log only, and adds the app to the entitlement table as a
# MAGIC `clinician` for all provinces, so the governed directory (notebook 11) shows it real names.
# MAGIC Who can open the app is then controlled by the app's own **Can use** permission.

# COMMAND ----------

dbutils.widgets.text("app_service_principal", "", "App service principal (application ID)")
sp = dbutils.widgets.get("app_service_principal").strip()
if not sp:
    print("No service principal given yet: create the app first, then paste its application ID above and re-run this cell.")
else:
    grants = [f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{sp}`"]
    grants += [f"GRANT USE SCHEMA ON SCHEMA {s} TO `{sp}`" for s in (GOLD, OPS)]
    grants += [f"GRANT SELECT ON TABLE {t} TO `{sp}`" for t in (
        f"{GOLD}.call_queue", f"{GOLD}.clinical_patient_directory", f"{OPS}.pipeline_runs",
        f"{OPS}.file_manifest", f"{OPS}.chaos_scorecard", f"{OPS}.quarantine", f"{OPS}.access_entitlements")]
    grants += [f"GRANT SELECT, MODIFY ON TABLE {OPS}.call_log TO `{sp}`"]
    grants += [f"GRANT EXECUTE ON FUNCTION {OPS}.{fn} TO `{sp}`" for fn in ("rf_province", "mask_identifier")]
    for g in grants:
        spark.sql(g)
    spark.sql(f"DELETE FROM {OPS}.access_entitlements WHERE user_email = '{sp}'")
    spark.sql(f"INSERT INTO {OPS}.access_entitlements VALUES ('{sp}', '*', 'clinician')")
    print(f"{len(grants)} grants applied; the app is entitled as clinician for all provinces.")
