# Databricks notebook source
# MAGIC %md
# MAGIC # 14 · Train, calibrate and explain the readmission model
# MAGIC 1. **Time-based split**: train on stays before Jul 2025, tune on Jul–Dec 2025, test on 2026 (never seen).
# MAGIC 2. **Three models**: Logistic Regression (baseline), Random Forest, XGBoost, all tracked in **MLflow**.
# MAGIC 3. **Champion** = best PR-AUC on validation (readmissions are the rare class, so PR-AUC beats accuracy).
# MAGIC 4. **Calibration** (isotonic): "30% risk" should mean about 30% are readmitted.
# MAGIC 5. **Capacity metric**: the care team can call 20 patients a week. How many readmissions do they reach?
# MAGIC 6. **SHAP**: top 3 reasons per patient, written with every prediction.
# MAGIC 7. **Unity Catalog registry**: `careflow_ml.readmission_risk`, alias `champion`.

# COMMAND ----------

# MAGIC %pip install -q xgboost shap

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./12_ml_lib

# COMMAND ----------

import matplotlib.pyplot as plt
import mlflow
import shap
from mlflow.models import infer_signature
from sklearn.isotonic import IsotonicRegression

VALID_FROM, TEST_FROM, CALLS_PER_WEEK = "2025-07-01", "2026-01-01", 20
ML_SCHEMA = f"{CATALOG}.careflow_ml"
MODEL_NAME = f"{ML_SCHEMA}.readmission_risk"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {ML_SCHEMA}")
me = spark.sql("SELECT current_user() AS u").collect()[0].u
mlflow.set_experiment(f"/Users/{me}/careflow-readmission")

pdf = spark.table(f"{GOLD}.patient_360_features").toPandas()
lab = pdf[pdf["label_observable"] == True].copy()
lab["readmit_30d"] = lab["readmit_30d"].astype(int)
train, valid, test = temporal_split(lab, VALID_FROM, TEST_FROM)
Xtr, ytr = train[FEATURES].astype(float), train["readmit_30d"]
Xva, yva = valid[FEATURES].astype(float), valid["readmit_30d"]
Xte, yte = test[FEATURES].astype(float), test["readmit_30d"]
print(f"train {len(train):,} ({ytr.mean():.1%} readmitted) | valid {len(valid):,} ({yva.mean():.1%}) | test {len(test):,} ({yte.mean():.1%})")

# COMMAND ----------

# MAGIC %md ## Train and compare three models

# COMMAND ----------

pos_weight = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
models, rows = build_models(pos_weight), []
with mlflow.start_run(run_name="readmission-model-comparison") as parent:
    for name, model in models.items():
        with mlflow.start_run(run_name=name, nested=True):
            model.fit(Xtr, ytr)
            pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
            mva, mte = metrics(yva, pva), metrics(yte, pte)
            mlflow.log_params({"model": name, "features": len(FEATURES), "valid_from": VALID_FROM, "test_from": TEST_FROM})
            mlflow.log_metrics({f"valid_{k}": v for k, v in mva.items()} | {f"test_{k}": v for k, v in mte.items()})
            rows += [{"model": name, "split": "valid", **mva}, {"model": name, "split": "test", **mte}]
    comparison = pd.DataFrame(rows)
    champion_name = comparison[comparison.split == "valid"].sort_values("pr_auc", ascending=False).iloc[0]["model"]
    mlflow.log_param("champion", champion_name)
display(comparison.round(4))
print("Champion (best validation PR-AUC):", champion_name)
spark.createDataFrame(comparison).write.mode("overwrite").option("overwriteSchema", "true") \
     .saveAsTable(f"{ML_SCHEMA}.model_comparison")

# COMMAND ----------

# MAGIC %md ## Calibrate the champion and measure it the way the care team will use it

# COMMAND ----------

champ = models[champion_name]
iso = IsotonicRegression(out_of_bounds="clip").fit(champ.predict_proba(Xva)[:, 1], yva)
raw_te = champ.predict_proba(Xte)[:, 1]
cal_te = iso.predict(raw_te)
cal_metrics = metrics(yte, cal_te)
print(f"Test Brier score: raw {metrics(yte, raw_te)['brier']:.4f} -> calibrated {cal_metrics['brier']:.4f} (lower is better)")

calib = calibration_table(yte, cal_te)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
ax.plot(calib["predicted"], calib["actual"], "o-", label=champion_name)
ax.set_xlabel("Predicted risk"); ax.set_ylabel("Actual readmission rate"); ax.set_title("Calibration on 2026 test data")
ax.legend(); plt.tight_layout(); display(fig)

cap = capacity_eval(test.assign(risk=cal_te), "risk", CALLS_PER_WEEK)
print(f"Calling the {CALLS_PER_WEEK} highest-risk patients each week reaches {cap['readmissions_reached']} of "
      f"{cap['readmissions_total']} readmissions ({cap['share_reached_pct']}%), "
      f"{cap['lift_vs_random']}x more than calling {CALLS_PER_WEEK} patients at random.")
display(pd.DataFrame([cap]))

# COMMAND ----------

# MAGIC %md ## Explain: what drives the risk? (SHAP)

# COMMAND ----------

Xall = pdf[FEATURES].astype(float)
if champion_name in ("xgboost", "random_forest"):
    est = champ if champion_name == "xgboost" else champ[-1]
    Xe = Xall if champion_name == "xgboost" else pd.DataFrame(champ[:-1].transform(Xall),
                                                             columns=champ[:-1].get_feature_names_out())
    sv = shap.TreeExplainer(est).shap_values(Xe)
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
    sv = sv[:, :len(FEATURES)]                       # drop missing-value indicator columns
else:
    expl = shap.Explainer(lambda X: champ.predict_proba(pd.DataFrame(X, columns=FEATURES))[:, 1], Xtr.sample(200, random_state=1))
    sv = expl(Xall).values
shap.summary_plot(sv, Xall, show=False, max_display=15)
fig = plt.gcf(); plt.tight_layout(); display(fig)

# COMMAND ----------

# MAGIC %md ## Register the calibrated model in Unity Catalog

# COMMAND ----------

class CalibratedReadmissionRisk(mlflow.pyfunc.PythonModel):
    """Champion model + isotonic calibration, served as one model that returns a 0-1 risk."""
    def __init__(self, model, calibrator, features):
        self.model, self.calibrator, self.features = model, calibrator, features

    def predict(self, context, model_input):
        X = model_input[self.features].astype(float)
        return self.calibrator.predict(self.model.predict_proba(X)[:, 1])

version = None
with mlflow.start_run(run_id=parent.info.run_id):
    mlflow.log_metrics({f"champion_test_{k}": v for k, v in cal_metrics.items()}
                       | {"capacity_share_reached_pct": cap["share_reached_pct"], "capacity_lift": cap["lift_vs_random"]})
    mlflow.log_figure(fig, "shap_summary.png")
    pyfunc = CalibratedReadmissionRisk(champ, iso, FEATURES)
    sig = infer_signature(Xte.head(50), pyfunc.predict(None, Xte.head(50)))
    try:
        mlflow.set_registry_uri("databricks-uc")
        info = mlflow.pyfunc.log_model(artifact_path="readmission_model", python_model=pyfunc, signature=sig,
                                       input_example=Xte.head(5), registered_model_name=MODEL_NAME,
                                       pip_requirements=["xgboost", "scikit-learn", "pandas", "numpy"])
        version = info.registered_model_version
        mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
        print(f"Registered {MODEL_NAME} version {version} with alias 'champion'.")
    except Exception as e:
        info = mlflow.pyfunc.log_model(artifact_path="readmission_model", python_model=pyfunc, signature=sig)
        print("Model logged to MLflow (registry step skipped):", str(e)[:200])

# COMMAND ----------

# MAGIC %md ## Score every stay and save the predictions (with reasons)

# COMMAND ----------

risk = iso.predict(champ.predict_proba(Xall)[:, 1])
reasons = top_reasons(sv, Xall, k=3)
high_cut, med_cut = np.quantile(risk, 0.90), np.quantile(risk, 0.70)
t = pd.to_datetime(pdf["end_utc"], utc=True)
preds = pd.DataFrame({
    "encounter_key": pdf["encounter_key"], "patient_key": pdf["patient_key"], "facility_id": pdf["facility_id"],
    "encounter_class": pdf["encounter_class"], "discharge_utc": pdf["end_utc"],
    "risk": np.round(risk, 4),
    "risk_band": np.where(risk >= high_cut, "High", np.where(risk >= med_cut, "Medium", "Low")),
    "top_reasons": ["; ".join(r) for r in reasons],
    "split": np.where(t < pd.Timestamp(VALID_FROM, tz="UTC"), "train",
                      np.where(t < pd.Timestamp(TEST_FROM, tz="UTC"), "valid", "test")),
    "readmit_30d": pdf["readmit_30d"], "label_observable": pdf["label_observable"],
    "model_name": champion_name, "model_version": str(version) if version else "unregistered",
    "scored_at": pd.Timestamp.now(tz="UTC")})
spark.createDataFrame(preds).write.mode("overwrite").option("overwriteSchema", "true") \
     .saveAsTable(f"{GOLD}.readmission_predictions")
display(spark.sql(f"""SELECT risk_band, COUNT(*) AS stays, ROUND(AVG(risk), 3) AS avg_risk,
       ROUND(AVG(CASE WHEN label_observable THEN CAST(readmit_30d AS INT) END), 3) AS actual_rate
FROM {GOLD}.readmission_predictions GROUP BY risk_band ORDER BY avg_risk DESC"""))
display(spark.table(f"{GOLD}.readmission_predictions").orderBy(F.col("risk").desc()).limit(5))
log_run(new_run_id("train"), "train_readmission", datetime.now(timezone.utc), "success", rows_written=len(preds),
        notes=f"champion={champion_name} test_pr_auc={cal_metrics['pr_auc']:.3f} reached={cap['share_reached_pct']}%")
