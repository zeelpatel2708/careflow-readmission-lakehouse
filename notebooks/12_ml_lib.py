# Databricks notebook source
# MAGIC %md
# MAGIC # 12 · ML library (functions only)
# MAGIC * `patient_360`: one feature row per acute stay (inpatient or emergency), built **only from events
# MAGIC   known at discharge**. Every join has an explicit time condition, and the notebooks prove it with a
# MAGIC   "time-travel" test (features are identical when all later data is deleted).
# MAGIC * pandas helpers for training, calibration, capacity-based evaluation and SHAP reasons.

# COMMAND ----------

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

LOOKBACK_DAYS = 365
# key labs (LOINC) and the SI range outside which a result counts as abnormal
KEY_LABS = {
    "2160-0": ("creatinine", None, 110.0),     # umol/L, high = kidney strain
    "718-7": ("hemoglobin", 120.0, None),      # g/L, low = anaemia
    "2339-0": ("glucose", None, 11.1),         # mmol/L, high = poor glucose control
    "2951-2": ("sodium", 135.0, 145.0),        # mmol/L
    "2823-3": ("potassium", 3.5, 5.1),         # mmol/L
    "33914-3": ("egfr", 60.0, None),           # mL/min/1.73m2, low = chronic kidney disease
}
CHRONIC = {
    "heart_failure": "heart failure",
    "diabetes": "diabetes",
    "copd": "chronic obstructive",
    "ckd": "chronic kidney",
    "hypertension": "hypertension",
    "ischemic_heart": "ischemic heart",
}
AGE_ORDER = {"0-17": 0, "18-39": 1, "40-64": 2, "65-74": 3, "75-84": 4, "85+": 5}


def _days(a, b):
    return (F.col(a).cast("long") - F.col(b).cast("long")) / 86400.0


def patient_360(enc: DataFrame, dim_patient: DataFrame, dx: DataFrame, meds: DataFrame,
                labs: DataFrame, claims: DataFrame, dim_date: DataFrame = None) -> DataFrame:
    """One row per index stay (acute, not a scheduled weekly visit). Point-in-time correct."""
    idx = (enc.filter("is_index_stay")
              .select("encounter_key", "patient_key", "patient_sk", "facility_id", "encounter_class",
                      "start_utc", "end_utc", "length_of_stay_hours", "reason_code", "age_band_at_visit",
                      "readmit_30d", "label_observable"))
    pat = dim_patient.select("patient_sk", "gender")
    idx = idx.join(pat, "patient_sk", "left")
    i = idx.select(F.col("encounter_key").alias("ik"), F.col("patient_key").alias("ip"),
                   F.col("start_utc").alias("i_start"), F.col("end_utc").alias("i_end"))

    # 1. visit history in the year before this stay started
    h = enc.select(F.col("patient_key").alias("hp"), F.col("start_utc").alias("h_start"),
                   F.col("end_utc").alias("h_end"), F.col("encounter_class").alias("h_class"),
                   F.col("readmit_30d").alias("h_readmit"), "is_acute")
    hist = (i.join(h, (F.col("ip") == F.col("hp")) & (F.col("h_end") < F.col("i_start"))
                   & (F.col("h_start") >= F.col("i_start") - F.expr(f"INTERVAL {LOOKBACK_DAYS} DAYS")), "left")
             .groupBy("ik").agg(
                 F.count("h_start").alias("visits_365d"),
                 F.sum((F.col("h_class") == "inpatient").cast("int")).alias("inpatient_365d"),
                 F.sum((F.col("h_class") == "emergency").cast("int")).alias("emergency_365d"),
                 F.sum((F.col("is_acute") & F.col("h_readmit")).cast("int")).alias("prior_readmissions_365d"),
                 F.min(F.when(F.col("is_acute"), _days("i_start", "h_end"))).alias("days_since_last_acute")))

    # 2. chronic conditions active at discharge
    d = dx.select(F.col("patient_key").alias("dp"), "onset_date", "abatement_date", F.lower("description").alias("desc"))
    cond = i.join(d, (F.col("ip") == F.col("dp")) & (F.col("onset_date") <= F.to_date("i_end"))
                  & (F.col("abatement_date").isNull() | (F.col("abatement_date") > F.to_date("i_end"))), "left")
    cond_aggs = [F.countDistinct("desc").alias("active_conditions")]
    cond_aggs += [F.max(F.coalesce(F.col("desc").contains(k), F.lit(False)).cast("int")).alias(f"has_{n}")
                  for n, k in CHRONIC.items()]
    conds = cond.groupBy("ik").agg(*cond_aggs)

    # 3. medications ordered in the year up to discharge
    m = meds.select(F.col("patient_key").alias("mp"), "rxnorm_code", "authored_at")
    med = (i.join(m, (F.col("ip") == F.col("mp")) & (F.col("authored_at") <= F.col("i_end"))
                  & (F.col("authored_at") >= F.col("i_end") - F.expr(f"INTERVAL {LOOKBACK_DAYS} DAYS")), "left")
             .groupBy("ik").agg(F.countDistinct("rxnorm_code").alias("distinct_meds_365d")))

    # 4. latest key lab values up to discharge (+ abnormal flags)
    lab_names = {k: v[0] for k, v in KEY_LABS.items()}
    lb = (labs.filter(F.col("loinc").isin(list(KEY_LABS)))
              .select(F.col("patient_key").alias("lp"), "loinc", "value_si", "collected_utc"))
    lj = i.join(lb, (F.col("ip") == F.col("lp")) & (F.col("collected_utc") <= F.col("i_end"))
                & (F.col("collected_utc") >= F.col("i_end") - F.expr(f"INTERVAL {LOOKBACK_DAYS} DAYS")), "inner")
    w = Window.partitionBy("ik", "loinc").orderBy(F.col("collected_utc").desc())
    last = lj.withColumn("_r", F.row_number().over(w)).filter("_r = 1")
    pivot = last.groupBy("ik").pivot("loinc", list(KEY_LABS)).agg(F.first("value_si"))
    for code, name in lab_names.items():
        pivot = pivot.withColumnRenamed(code, f"last_{name}")
    abn = F.lit(0)
    for code, (name, lo, hi) in KEY_LABS.items():
        c = F.col(f"last_{name}")
        flag = F.lit(False)
        if lo is not None:
            flag = flag | (c < lo)
        if hi is not None:
            flag = flag | (c > hi)
        abn = abn + F.coalesce(flag.cast("int"), F.lit(0))
    pivot = pivot.withColumn("abnormal_key_labs", abn)

    # 5. healthcare cost in the year before the stay (claims ended before admission)
    c = claims.select(F.col("patient_key").alias("cp"), "total_cost_cad",
                      F.to_date(F.col("service_end_date_key").cast("string"), "yyyyMMdd").alias("svc_end"))
    cost = (i.join(c, (F.col("ip") == F.col("cp")) & (F.col("svc_end") < F.to_date("i_start"))
                   & (F.col("svc_end") >= F.date_sub(F.to_date("i_start"), LOOKBACK_DAYS)), "left")
              .groupBy("ik").agg(F.round(F.coalesce(F.sum("total_cost_cad"), F.lit(0.0)), 2).alias("cost_365d_cad")))

    out = (idx.join(hist, idx.encounter_key == hist.ik, "left").drop("ik")
              .join(conds, idx.encounter_key == conds.ik, "left").drop("ik")
              .join(med, idx.encounter_key == med.ik, "left").drop("ik")
              .join(pivot, idx.encounter_key == pivot.ik, "left").drop("ik")
              .join(cost, idx.encounter_key == cost.ik, "left").drop("ik"))
    age = F.lit(None).cast("int")
    for band, v in AGE_ORDER.items():
        age = F.when(F.col("age_band_at_visit") == band, F.lit(v)).otherwise(age)
    return (out.withColumn("age_band_ordinal", age)
               .withColumn("is_inpatient", (F.col("encounter_class") == "inpatient").cast("int"))
               .withColumn("is_female", (F.col("gender") == "female").cast("int"))
               .withColumn("discharge_dow", F.dayofweek("end_utc"))
               .withColumn("discharge_month", F.month("end_utc"))
               .withColumn("length_of_stay_days", F.round(F.col("length_of_stay_hours") / 24, 2))
               .fillna(0, subset=["visits_365d", "inpatient_365d", "emergency_365d", "prior_readmissions_365d",
                                  "active_conditions", "distinct_meds_365d", "abnormal_key_labs"]
                       + [f"has_{n}" for n in CHRONIC]))


FEATURES = (["age_band_ordinal", "is_female", "is_inpatient", "length_of_stay_days", "discharge_dow",
             "visits_365d", "inpatient_365d", "emergency_365d", "prior_readmissions_365d", "days_since_last_acute",
             "active_conditions", "distinct_meds_365d", "abnormal_key_labs", "cost_365d_cad"]
            + [f"has_{n}" for n in CHRONIC]
            + [f"last_{v[0]}" for v in KEY_LABS.values()])

# COMMAND ----------

# MAGIC %md ## Training helpers (pandas / scikit-learn)

# COMMAND ----------

import numpy as np
import pandas as pd


def temporal_split(df: pd.DataFrame, valid_from: str, test_from: str):
    """Train on the past, tune on the middle, test on the most recent period: no future information."""
    t = pd.to_datetime(df["end_utc"], utc=True)
    vf, tf = pd.Timestamp(valid_from, tz="UTC"), pd.Timestamp(test_from, tz="UTC")
    return df[t < vf], df[(t >= vf) & (t < tf)], df[t >= tf]


def build_models(pos_weight: float, seed: int = 42):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
    return {
        "logistic_regression": make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(),
                                             LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                       RandomForestClassifier(n_estimators=400, min_samples_leaf=20, max_features="sqrt",
                                                              class_weight="balanced_subsample", n_jobs=-1, random_state=seed)),
        "xgboost": XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                                 min_child_weight=5, scale_pos_weight=pos_weight, eval_metric="aucpr",
                                 random_state=seed, n_jobs=-1),
    }


def metrics(y, p, threshold: float = 0.5) -> dict:
    from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
    yhat = (p >= threshold).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "f1": f1_score(y, yhat, zero_division=0), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0)}


def capacity_eval(df: pd.DataFrame, risk_col: str, calls_per_week: int = 20, seed: int = 42) -> dict:
    """The care team can call N patients a week. Pick the N highest-risk discharges each week and count
    how many of that week's readmissions they reach, compared with calling N patients at random."""
    d = df.assign(week=pd.to_datetime(df["end_utc"], utc=True).dt.tz_localize(None).dt.to_period("W"))
    rng = np.random.default_rng(seed)
    reached = random_reached = total = called = 0
    for _, g in d.groupby("week"):
        n = min(calls_per_week, len(g))
        top = g.nlargest(n, risk_col)
        reached += int(top["readmit_30d"].sum())
        random_reached += float(g["readmit_30d"].mean()) * n
        total += int(g["readmit_30d"].sum())
        called += n
    return {"calls_per_week": calls_per_week, "patients_called": called, "readmissions_total": total,
            "readmissions_reached": reached, "share_reached_pct": round(100 * reached / max(total, 1), 1),
            "random_reached": round(random_reached, 1),
            "lift_vs_random": round(reached / max(random_reached, 1e-9), 2),
            "precision_of_calls_pct": round(100 * reached / max(called, 1), 1)}


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(pd.Series(p), bins, duplicates="drop")
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "bin": q.values}).groupby("bin", observed=True)
    return t.agg(predicted=("p", "mean"), actual=("y", "mean"), n=("y", "size")).reset_index(drop=True)


def top_reasons(shap_values: np.ndarray, X: pd.DataFrame, k: int = 3) -> list:
    """Per patient: the k features pushing risk up the most, in plain words."""
    labels = {"prior_readmissions_365d": "readmitted before in the last year", "inpatient_365d": "hospital stays in the last year",
              "emergency_365d": "emergency visits in the last year", "visits_365d": "many visits in the last year",
              "days_since_last_acute": "recent previous stay", "active_conditions": "many active conditions",
              "distinct_meds_365d": "many medications", "abnormal_key_labs": "abnormal lab results",
              "length_of_stay_days": "long stay", "age_band_ordinal": "older age group", "cost_365d_cad": "high recent care cost",
              "is_inpatient": "admitted as inpatient"}
    labels |= {f"has_{n}": n.replace("_", " ").replace("copd", "COPD").replace("ckd", "chronic kidney disease")
               for n in CHRONIC}
    labels |= {f"last_{v[0]}": f"{v[0].replace('egfr', 'kidney function (eGFR)')} result" for v in KEY_LABS.values()}
    not_actionable = {"discharge_dow", "discharge_month", "is_female"}   # true signal, but nothing a nurse can act on
    out = []
    cols = list(X.columns)
    for row in shap_values:
        order = [j for j in np.argsort(-row) if cols[j] not in not_actionable and row[j] > 0][:k]
        out.append([labels.get(cols[j], cols[j].replace("_", " ")) for j in order])
    return out

# COMMAND ----------

# MAGIC %md ## Survival analysis helpers

# COMMAND ----------

def survival_frame(df: pd.DataFrame, data_end, horizon_days: int = 30) -> pd.DataFrame:
    """Time-to-readmission with censoring. A stay is an *event* if readmitted within the horizon.
    Otherwise it is *censored*: at the horizon if we watched long enough, or at the last day of data
    if the 30 days have not passed yet (survival analysis can still use those recent stays)."""
    end = pd.to_datetime(df["discharge_utc"] if "discharge_utc" in df else df["end_utc"], utc=True)
    observed_days = (pd.Timestamp(data_end, tz="UTC") - end).dt.total_seconds() / 86400
    nxt = pd.to_numeric(df["days_to_readmission"] if "days_to_readmission" in df else df["days_to_next_acute"],
                        errors="coerce")
    event = nxt.notna() & (nxt >= 0) & (nxt <= horizon_days) & (nxt <= observed_days)
    duration = np.where(event, nxt, np.minimum(horizon_days, observed_days))
    out = df.copy()
    out["event"] = event.astype(int)
    out["duration_days"] = np.clip(duration, 0.01, horizon_days)
    return out[out["duration_days"] > 0]


def call_window(kmf_events_days: pd.Series, share: float = 0.5) -> float:
    """Day by which `share` of the 30-day readmissions in a group have already happened."""
    s = kmf_events_days.dropna()
    return float(np.quantile(s, share)) if len(s) else float("nan")

# COMMAND ----------

# MAGIC %md ## Fairness helpers

# COMMAND ----------

def fairness_table(df: pd.DataFrame, group_col: str, risk_col: str = "risk", label_col: str = "readmit_30d",
                   calls_per_week: int = 20) -> pd.DataFrame:
    """Per group: size, readmission rate, ranking quality (AUC), calibration gap, and the share of the
    group's readmissions the weekly call list reaches (equal opportunity)."""
    from sklearn.metrics import roc_auc_score
    d = df.copy()
    d["week"] = pd.to_datetime(d["discharge_utc"], utc=True).dt.tz_localize(None).dt.to_period("W")
    d["called"] = d.groupby("week")[risk_col].rank(ascending=False, method="first") <= calls_per_week
    rows = []
    for g, x in d.groupby(group_col, dropna=False):
        y, p = x[label_col].astype(int), x[risk_col]
        rows.append({
            group_col: g, "stays": len(x), "readmit_rate": round(y.mean(), 3),
            "mean_predicted": round(p.mean(), 3), "calibration_gap": round(p.mean() - y.mean(), 3),
            "auc": round(roc_auc_score(y, p), 3) if y.nunique() == 2 else None,
            "share_of_readmissions_called": round(x.loc[y == 1, "called"].mean(), 3) if y.sum() else None,
            "share_called": round(x["called"].mean(), 3)})
    t = pd.DataFrame(rows)
    best = t["share_of_readmissions_called"].max()
    t["equal_opportunity_ratio"] = (t["share_of_readmissions_called"] / best).round(3)
    return t


def assign_deprivation(patients, cimd, cd_by_facility: dict, seed: int = 7):
    """Give each synthetic patient a real dissemination area (DA) in their hospital's census division,
    with that DA's real CIMD quintiles. The choice of DA is random (seeded), because synthetic patients
    have no real address: deprivation is realistically distributed but not causally linked to outcomes."""
    from pyspark.sql import functions as F, Window
    cd_map = F.create_map(*[x for k, v in cd_by_facility.items() for x in (F.lit(k), F.lit(v))])
    das = cimd.withColumn("cd", F.substring("dauid", 1, 4))
    das = das.withColumn("_i", F.row_number().over(Window.partitionBy("cd").orderBy("dauid")) - 1)
    n = das.groupBy("cd").agg(F.count("*").alias("_n"))
    p = (patients.withColumn("cd", cd_map[F.col("facility_id")])
                 .join(n, "cd", "left")
                 .withColumn("_i", F.pmod(F.xxhash64(F.col("patient_key"), F.lit(seed)), F.col("_n"))))
    return p.join(das, ["cd", "_i"], "left").drop("_i", "_n")

# COMMAND ----------

# MAGIC %md ## Care-team call list helper

# COMMAND ----------

def build_call_queue(stays: pd.DataFrame, risk, reasons: list, as_of, high_cut: float, med_cut: float,
                     call_within: dict, calls_per_week: int = 20, window_days: int = 7) -> pd.DataFrame:
    """This week's call list. `stays` = index stays with discharge_utc and days_to_readmission.
    Keeps stays discharged in the last `window_days` before `as_of`, scores them, removes patients who
    are already back in hospital, keeps each patient's latest stay only, and ranks by risk.
    The top `calls_per_week` are on the list. Call-by date = discharge + the survival-analysis window
    for the risk band (notebook 15)."""
    d = stays.copy()
    d["risk"] = np.asarray(risk, dtype=float)              # compare unrounded; round only for display
    d["top_reasons"] = ["; ".join(r) for r in reasons]
    as_of = pd.Timestamp(as_of)
    as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    t = pd.to_datetime(d["discharge_utc"], utc=True)
    d = d[(t > as_of - pd.Timedelta(days=window_days)) & (t <= as_of)].copy()
    t = pd.to_datetime(d["discharge_utc"], utc=True)
    back = pd.to_numeric(d["days_to_readmission"], errors="coerce")
    d["already_readmitted"] = back.notna() & (t + pd.to_timedelta(back.fillna(0), unit="D") <= as_of)
    d["risk_band"] = np.where(d["risk"] >= high_cut, "High", np.where(d["risk"] >= med_cut, "Medium", "Low"))
    days = d["risk_band"].map(call_within).fillna(7).astype(int)
    d["call_by_utc"] = t + pd.to_timedelta(days, unit="D")
    d["days_since_discharge"] = ((as_of - t).dt.total_seconds() / 86400).round(1)
    d = d.sort_values(["risk", "discharge_utc"], ascending=[False, False])
    eligible = ~d["already_readmitted"] & ~d.duplicated("patient_key")   # one call per patient
    d["priority"] = np.where(eligible, eligible.cumsum(), np.nan)
    d["on_call_list"] = d["priority"] <= calls_per_week
    d["as_of_utc"] = as_of
    d["risk"] = d["risk"].round(4)
    return d.reset_index(drop=True)
