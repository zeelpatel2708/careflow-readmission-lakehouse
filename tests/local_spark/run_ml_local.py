"""
Local end-to-end check of the ML notebooks' logic on a slice of the generated data:
Silver -> MPI -> Gold -> Patient 360 -> leakage test -> 3 models -> calibration -> capacity -> SHAP reasons.

    python tests/local_spark/run_ml_local.py --days 180 --valid-from 2024-04-15 --test-from 2024-05-15
"""
import argparse
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_silver_local import ROOT, bronze_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--valid-from", default="2024-04-15")
    ap.add_argument("--test-from", default="2024-05-15")
    a = ap.parse_args()
    spark = (SparkSession.builder.master("local[2]").config("spark.sql.ansi.enabled", "true")
             .config("spark.sql.session.timeZone", "UTC").config("spark.driver.memory", "3g")
             .config("spark.sql.shuffle.partitions", "8").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    ns = {"spark": spark}
    for nb in ("05_silver_lib.py", "08_gold_lib.py", "12_ml_lib.py"):
        exec(compile((ROOT / "notebooks" / nb).read_text(), nb, "exec"), ns)
    g = ns

    fhir, hl7, labs, claims = bronze_frames(spark, ROOT / "data" / "landing", a.days)
    res = g["fhir_resources"](fhir)
    patients = g["silver_patients"](res).cache()
    enc, _ = g["silver_encounters"](res, patients)
    enc = enc.cache()
    lab_cur, _ = g["silver_labs"](labs, spark)
    lab_cur = lab_cur.cache()
    cl, _ = g["silver_claims"](claims)
    ev, _ = g["hl7_split"](g["hl7_events"](hl7))
    xref = g["master_patient_index"](g["golden_patients"](patients),
                                     g["identity_mentions"](g["adt_stays"](ev), lab_cur, cl)).cache()

    salt = "local-test-salt"
    pk = g["pseudo_key"]
    pat = (patients.withColumn("patient_key", pk("patient_id", salt)).withColumn("death_date", F.to_date("deceased_at"))
           .withColumn("fsa", F.substring(g["norm_postal"](F.col("postal_code")), 1, 3))
           .withColumn("age_band", g["age_band"](F.col("birth_date"), F.current_date())))
    pat, _ = g["k_anonymize_area"](pat)
    pat = pat.withColumnRenamed("area_generalized", "fsa_generalized")
    dimp = g["dim_patient_scd2_backfill"](pat, "2024-01-01", F.lit("2026-12-13").cast("date")).cache()
    data_end = enc.agg(F.max("end_utc")).collect()[0][0]
    fe = g["fact_encounter"](enc, dimp, salt, F.lit(data_end)).cache()
    dk = g["date_key"]
    dx = g["silver_conditions"](res).select(pk("patient_id", salt).alias("patient_key"), "onset_date", "abatement_date", "description")
    meds = g["silver_medications"](res).select(pk("patient_id", salt).alias("patient_key"), "rxnorm_code", "authored_at")
    flab = lab_cur.join(patients.select("mrn", "patient_id"), "mrn", "left") \
        .select(pk("patient_id", salt).alias("patient_key"), "loinc", "value_si", "collected_utc")
    fclaim = cl.join(xref.filter("source = 'claims'").select(F.col("record_key").alias("claim_id"), "patient_id"), "claim_id", "left") \
        .select(pk("patient_id", salt).alias("patient_key"), "total_cost_cad",
                dk(F.col("service_end_date")).alias("service_end_date_key"))
    for d in (dx, meds, flab, fclaim):
        d.cache()

    feats = g["patient_360"](fe, dimp, dx, meds, flab, fclaim).cache()
    print("\nfeature rows:", feats.count(), "| columns:", len(feats.columns))

    # time-travel leakage test
    cutoff = a.test_from
    c = F.lit(cutoff).cast("timestamp")
    cut = g["patient_360"](fe.filter(F.col("start_utc") < c), dimp, dx.filter(F.col("onset_date") < F.lit(cutoff).cast("date")),
                           meds.filter(F.col("authored_at") < c), flab.filter(F.col("collected_utc") < c),
                           fclaim.filter(F.to_date(F.col("service_end_date_key").cast("string"), "yyyyMMdd") < F.lit(cutoff).cast("date")))
    cols = ["encounter_key"] + g["FEATURES"]
    b, af = feats.filter(F.col("end_utc") < c).select(cols), cut.filter(F.col("end_utc") < c).select(cols)
    diff = b.exceptAll(af).count() + af.exceptAll(b).count()
    print(f"leakage test: {b.count()} stays before {cutoff}, changed rows = {diff}")
    assert diff == 0

    # training helpers
    import numpy as np
    pdf = feats.toPandas()
    labd = pdf[pdf["label_observable"] == True].copy()
    labd["readmit_30d"] = labd["readmit_30d"].astype(int)
    tr, va, te = g["temporal_split"](labd, a.valid_from, a.test_from)
    F_ = g["FEATURES"]
    print(f"train {len(tr)} ({tr.readmit_30d.mean():.1%}) valid {len(va)} ({va.readmit_30d.mean():.1%}) test {len(te)} ({te.readmit_30d.mean():.1%})")
    pw = float((tr.readmit_30d == 0).sum() / max((tr.readmit_30d == 1).sum(), 1))
    models = g["build_models"](pw)
    for name, m in models.items():
        m.fit(tr[F_].astype(float), tr.readmit_30d)
        mv = g["metrics"](va.readmit_30d, m.predict_proba(va[F_].astype(float))[:, 1])
        mt = g["metrics"](te.readmit_30d, m.predict_proba(te[F_].astype(float))[:, 1])
        print(f"{name:20s} valid PR-AUC {mv['pr_auc']:.3f} AUC {mv['roc_auc']:.3f} | test PR-AUC {mt['pr_auc']:.3f} AUC {mt['roc_auc']:.3f}")
    from sklearn.isotonic import IsotonicRegression
    import shap
    x = models["xgboost"]
    iso = IsotonicRegression(out_of_bounds="clip").fit(x.predict_proba(va[F_].astype(float))[:, 1], va.readmit_30d)
    cal = iso.predict(x.predict_proba(te[F_].astype(float))[:, 1])
    print("calibrated brier:", round(g["metrics"](te.readmit_30d, cal)["brier"], 4))
    print(g["calibration_table"](te.readmit_30d, cal, 5))
    print(g["capacity_eval"](te.assign(risk=cal), "risk", 20))
    sv = shap.TreeExplainer(x).shap_values(pdf[F_].astype(float).head(200))
    print("example reasons:", g["top_reasons"](sv, pdf[F_].astype(float).head(200))[:3])
    # RF SHAP path (pipeline with imputer indicators)
    rf = models["random_forest"]
    Xe = rf[:-1].transform(pdf[F_].astype(float).head(50))
    s2 = shap.TreeExplainer(rf[-1]).shap_values(Xe)
    s2 = s2[1] if isinstance(s2, list) else (s2[..., 1] if s2.ndim == 3 else s2)
    assert s2[:, :len(F_)].shape == (50, len(F_))
    print("RF SHAP shape ok")


if __name__ == "__main__":
    main()
