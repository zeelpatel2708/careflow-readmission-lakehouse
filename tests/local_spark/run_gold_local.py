"""
Local check of the identity, privacy and Gold library (notebook 08) on the generated data:
Silver (in memory) -> Master Patient Index -> k-anonymity -> SCD2 dim_patient -> fact_encounter.

    python tests/local_spark/run_gold_local.py --days 120
"""
import argparse
import sys
from pathlib import Path

from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_silver_local import ROOT, bronze_frames  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402


def load(nb, ns):
    exec(compile((ROOT / "notebooks" / nb).read_text(), nb, "exec"), ns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120)
    a = ap.parse_args()
    spark = (SparkSession.builder.master("local[2]").config("spark.sql.ansi.enabled", "true")
             .config("spark.sql.session.timeZone", "UTC").config("spark.driver.memory", "3g")
             .config("spark.sql.shuffle.partitions", "8").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    ns = {"spark": spark}
    load("05_silver_lib.py", ns)
    load("08_gold_lib.py", ns)

    fhir, hl7, labs, claims = bronze_frames(spark, ROOT / "data" / "landing", a.days)
    res = ns["fhir_resources"](fhir)
    patients = ns["silver_patients"](res).cache()
    enc, _ = ns["silver_encounters"](res, patients)
    enc = enc.cache()
    ev, _ = ns["hl7_split"](ns["hl7_events"](hl7))
    stays = ns["adt_stays"](ev).cache()
    lab_cur, _ = ns["silver_labs"](labs, spark)
    cl, _ = ns["silver_claims"](claims)
    cl = cl.cache()

    # ---- Master Patient Index
    xref = ns["master_patient_index"](ns["golden_patients"](patients),
                                      ns["identity_mentions"](stays, lab_cur, cl)).cache()
    print("\n--- MPI ---")
    xref.groupBy("source", "match_method").agg(
        F.count("*").alias("n"), F.sum(F.col("name_mismatch").cast("int")).alias("name_mm"),
        F.sum(F.col("postal_mismatch").cast("int")).alias("postal_mm"),
        F.sum(F.col("dob_swapped").cast("int")).alias("dob_swap")).orderBy("source", "match_method").show()
    truth = enc.select(F.concat(F.lit("CLM-"), F.substring("encounter_id", -12, 12)).alias("record_key"),
                       F.col("patient_id").alias("true_pid"))
    prob = xref.filter("source = 'claims' AND match_method <> 'health_card'").join(truth, "record_key")
    prob.agg(F.count("*").alias("no_health_card"),
             F.sum(F.col("patient_id").isNotNull().cast("int")).alias("linked"),
             F.sum((F.col("patient_id") == F.col("true_pid")).cast("int")).alias("correct"),
             F.sum((F.col("match_method") == "needs_review").cast("int")).alias("review")).show()

    # scorecard identity rows
    ledger = spark.read.option("header", True).csv(str(ROOT / "data" / "_truth" / "chaos_ledger.csv"))
    adt = xref.filter("source = 'adt'")
    for issue, col in (("name_typo", "name_mismatch"), ("postal_code_typo", "postal_mismatch"), ("dob_swap", "dob_swapped")):
        inj = ledger.filter((F.col("issue") == issue) & (F.col("source") == "hl7")).select("record_key") \
                    .join(adt.select("record_key"), "record_key", "left_semi")
        det = adt.filter(col).select("record_key")
        n, c = inj.count(), inj.join(det, "record_key", "left_semi").count()
        fa = det.join(inj, "record_key", "left_anti").count()
        print(f"{issue:18s} injected={n:5d} caught={c:5d} false_alarms={fa}")

    # ---- privacy + SCD2
    salt = "local-test-salt"
    pat = (patients.withColumn("patient_key", ns["pseudo_key"]("patient_id", salt))
           .withColumn("death_date", F.to_date("deceased_at"))
           .withColumn("fsa", F.substring(ns["norm_postal"](F.col("postal_code")), 1, 3))
           .withColumn("age_band", ns["age_band"](F.col("birth_date"), F.current_date())))
    pat, rep = ns["k_anonymize_area"](pat)
    pat = pat.withColumnRenamed("area_generalized", "fsa_generalized").cache()
    print("\n--- k-anonymity ---")
    rep.show()
    dimp = ns["dim_patient_scd2_backfill"](pat, "2024-01-01", F.lit("2026-12-13").cast("date")).cache()
    print("--- dim_patient SCD2 ---")
    dimp.agg(F.countDistinct("patient_key").alias("patients"), F.count("*").alias("versions"),
             F.sum(F.col("is_current").cast("int")).alias("current")).show()
    multi = dimp.groupBy("patient_key").count().filter("count > 1").limit(1).join(dimp, "patient_key")
    multi.select("patient_key", "age_band", "is_deceased", "valid_from", "valid_to", "is_current") \
         .orderBy("valid_from").show(truncate=20)
    assert dimp.groupBy("patient_key").agg(F.sum(F.col("is_current").cast("int")).alias("c")).filter("c != 1").count() == 0

    # snapshot + SCD2 logic sanity (no Delta locally: simulate the MERGE rule)
    snap = ns["dim_patient_snapshot"](pat, "2026-12-13")
    cur = dimp.filter("is_current").select("patient_key", F.col("attr_hash").alias("h"))
    changed = snap.join(cur, "patient_key").filter("attr_hash <> h").count()
    print("patients whose current version differs from today's snapshot (should be 0):", changed)

    # ---- fact_encounter + readmission label
    data_end = enc.agg(F.max("end_utc")).collect()[0][0]
    fe = ns["fact_encounter"](enc, dimp, salt, F.lit(data_end)).cache()
    print("\n--- fact_encounter ---")
    fe.filter("is_acute").groupBy("encounter_class").agg(
        F.count("*").alias("visits"), F.sum(F.col("label_observable").cast("int")).alias("labelled"),
        F.round(100 * F.avg(F.when(F.col("label_observable"), F.col("readmit_30d").cast("int"))), 1).alias("readmit_pct"),
        F.sum(F.col("patient_sk").isNull().cast("int")).alias("no_patient_version")).show()
    print("total visits:", fe.count(), "| visits:", enc.filter("status <> 'entered-in-error'").count())


if __name__ == "__main__":
    main()
