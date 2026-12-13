# Databricks notebook source
# MAGIC %md
# MAGIC # 15 · Survival analysis: *when* do patients come back?
# MAGIC The risk model says **who** is likely to be readmitted. The care team also needs **when**: if most
# MAGIC high-risk patients return within a week, a call on day 10 is too late.
# MAGIC
# MAGIC * **Censoring**: a stay without a readmission is not thrown away. It counts as "no readmission
# MAGIC   for as long as we watched", which also lets recent stays (30 days not yet over) contribute.
# MAGIC * **Kaplan-Meier** curves: share of patients not yet readmitted, day by day, per risk band.
# MAGIC * **Cox model**: how much each factor speeds up readmission (hazard ratios).
# MAGIC * Output: `careflow_gold.readmission_timing`, the recommended call window per risk band.

# COMMAND ----------

# MAGIC %pip install -q lifelines

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./12_ml_lib

# COMMAND ----------

import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter

data_end = spark.table(f"{GOLD}.fact_encounter").agg(F.max("end_utc")).collect()[0][0]
preds = spark.table(f"{GOLD}.readmission_predictions").select(
    "encounter_key", "risk", "risk_band", "discharge_utc", "readmit_30d")
feats = spark.table(f"{GOLD}.patient_360_features").select(
    "encounter_key", "is_inpatient", "age_band_ordinal", "prior_readmissions_365d", "active_conditions")
timing = spark.table(f"{GOLD}.fact_encounter").select("encounter_key", "days_to_readmission")
pdf = preds.join(feats, "encounter_key").join(timing, "encounter_key").toPandas()
sf = survival_frame(pdf, data_end, horizon_days=30)
print(f"{len(sf):,} stays | {sf.event.sum():,} readmissions within 30 days | {(sf.event == 0).sum():,} censored")

# COMMAND ----------

# MAGIC %md ## Kaplan-Meier: share not yet readmitted, by risk band

# COMMAND ----------

fig, ax = plt.subplots(figsize=(7, 4.5))
rows = []
for band in ["High", "Medium", "Low"]:
    g = sf[sf.risk_band == band]
    if g.empty:
        continue
    km = KaplanMeierFitter(label=f"{band} risk ({len(g):,} stays)").fit(g.duration_days, g.event)
    km.plot_survival_function(ax=ax, ci_show=True)
    ev = g.loc[g.event == 1, "duration_days"]
    rows.append({"risk_band": band, "stays": len(g), "readmissions_30d": int(g.event.sum()),
                 "readmitted_by_day_7_pct": round(100 * (1 - km.predict(7)), 1),
                 "readmitted_by_day_30_pct": round(100 * (1 - km.predict(30)), 1),
                 "median_days_to_readmission": round(call_window(ev, 0.5), 1),
                 "day_25pct_of_readmissions": round(call_window(ev, 0.25), 1)})
ax.set_xlabel("Days after discharge"); ax.set_ylabel("Share not yet readmitted")
ax.set_title("Time to readmission by risk band"); ax.set_xlim(0, 30); plt.tight_layout(); display(fig)

tbl = pd.DataFrame(rows)
# call before a quarter of the band's readmissions have happened (at least 1 day, at most 7)
tbl["recommended_call_within_days"] = tbl["day_25pct_of_readmissions"].clip(lower=1, upper=7).round(0).astype(int)
display(tbl)
spark.createDataFrame(tbl).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.readmission_timing")
hi = tbl[tbl.risk_band == "High"].iloc[0]
print(f"High-risk patients: {hi.readmitted_by_day_7_pct}% are back within 7 days; half of their readmissions happen by "
      f"day {hi.median_days_to_readmission}. Recommendation: call within {hi.recommended_call_within_days} days of discharge.")

# COMMAND ----------

# MAGIC %md ## Cox proportional hazards: what speeds up readmission?

# COMMAND ----------

cox_df = sf[["duration_days", "event", "is_inpatient", "age_band_ordinal", "prior_readmissions_365d",
             "active_conditions"]].copy()
cox_df["log_prior_readmissions"] = np.log1p(cox_df.pop("prior_readmissions_365d"))
cox_df = cox_df.dropna()
cph = CoxPHFitter(penalizer=0.05).fit(cox_df, duration_col="duration_days", event_col="event")
summary = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(3)
summary.columns = ["hazard_ratio", "hr_lower_95", "hr_upper_95", "p_value"]
display(summary.reset_index().rename(columns={"covariate": "factor"}))
print(f"Concordance (C-index): {cph.concordance_index_:.3f}  (0.5 = random, 1.0 = perfect ordering of who returns first)")
log_run(new_run_id("survival"), "survival_analysis", datetime.now(timezone.utc), "success", rows_written=len(sf),
        notes=f"high_band_call_within={hi.recommended_call_within_days}d c_index={cph.concordance_index_:.3f}")
