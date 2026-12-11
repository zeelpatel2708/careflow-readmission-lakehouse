"""
Run the Silver library locally (plain PySpark, strict ANSI mode like Databricks serverless)
against the generated landing files, and print counts plus the chaos scorecard.

    python tests/local_spark/run_silver_local.py [--landing data/landing] [--days N]

--days limits the run to the first N arrival dates for a quick check.
"""
import argparse
import sys
import time
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parents[2]


def load_lib(spark):
    """Execute the Databricks library notebook as plain Python."""
    src = (ROOT / "notebooks" / "05_silver_lib.py").read_text()
    ns = {"spark": spark}
    exec(compile(src, "05_silver_lib.py", "exec"), ns)
    return ns


def bronze_frames(spark, landing: Path, days: int | None):
    def glob(src, ext):
        dates = sorted(p.name for p in (landing / src).iterdir())
        if days:
            dates = dates[:days]
        return [str(landing / src / d / f"*.{ext}") for d in dates]

    lineage = lambda df: (df.withColumn("_source_file", F.col("_metadata.file_path"))
                            .withColumn("_ingested_at", F.col("_metadata.file_modification_time")))
    fhir = lineage(spark.read.text(glob("fhir", "ndjson"))).withColumnRenamed("value", "raw_bundle") \
        .withColumn("bundle_id", F.get_json_object("raw_bundle", "$.id")) \
        .withColumn("bundle_sent_at", F.to_timestamp(F.get_json_object("raw_bundle", "$.timestamp")))
    hl7 = lineage(spark.read.option("lineSep", "\n").text(glob("hl7", "hl7"))) \
        .withColumnRenamed("value", "raw_message").filter(F.length("raw_message") > 0) \
        .withColumn("message_control_id", F.split(F.split("raw_message", "\r").getItem(0), r"\|").getItem(9))
    labs = lineage(spark.read.option("header", True).option("inferSchema", False)
                   .csv(glob("lab_lab_a", "csv") + glob("lab_lab_b", "csv")))
    claims_paths = [str(p) for p in sorted((landing / "claims").glob("*/*.csv"))]
    claims = lineage(spark.read.option("header", True).option("inferSchema", False).csv(claims_paths))
    return fhir, hl7, labs, claims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landing", type=Path, default=ROOT / "data" / "landing")
    ap.add_argument("--days", type=int, default=None)
    a = ap.parse_args()

    spark = (SparkSession.builder.master("local[2]").appName("careflow-silver-local")
             .config("spark.sql.ansi.enabled", "true")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.driver.memory", "3g")
             .config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    lib = load_lib(spark)
    t0 = time.time()

    fhir, hl7, labs, claims = bronze_frames(spark, a.landing, a.days)
    for name, df in (("fhir", fhir), ("hl7", hl7), ("labs", labs), ("claims", claims)):
        df.cache()
        print(f"bronze {name:7s} {df.count():>10,}")

    res = lib["fhir_resources"](fhir).cache()
    patients = lib["silver_patients"](res).cache()
    enc, q_enc = lib["silver_encounters"](res, patients)
    enc, q_enc = enc.cache(), q_enc.cache()
    conds = lib["silver_conditions"](res)
    meds = lib["silver_medications"](res)
    ev = lib["hl7_events"](hl7)
    ev, q_hl7 = lib["hl7_split"](ev)
    ev = ev.cache()
    stays = lib["adt_stays"](ev).cache()
    lab_cur, q_lab = lib["silver_labs"](labs, spark)
    lab_cur, q_lab = lab_cur.cache(), q_lab.cache()
    cl, q_cl = lib["silver_claims"](claims)

    print("\n--- Silver ---")
    for name, df in (("patients", patients), ("encounters (incl. cancelled)", enc),
                     ("  of which entered-in-error", enc.filter("status = 'entered-in-error'")),
                     ("  arrived late", enc.filter("arrived_late")),
                     ("conditions", conds), ("medications", meds), ("hl7 events (deduped)", ev),
                     ("  late", ev.filter("arrived_late")), ("adt stays", stays),
                     ("  out of order", stays.filter("out_of_order")), ("  dst ambiguous", stays.filter("dst_ambiguous")),
                     ("lab results (current)", lab_cur), ("  amended", lab_cur.filter("was_amended")),
                     ("claims", cl), ("  needs identity match", cl.filter("needs_identity_match"))):
        print(f"{name:32s} {df.count():>10,}")

    q = q_enc.unionByName(q_hl7).unionByName(q_lab).unionByName(q_cl)
    print("\n--- Quarantine by rule ---")
    q.groupBy("source", "rule").count().orderBy("source", "rule").show(truncate=False)

    print("sample encounters:")
    enc.select("encounter_id", "status", "encounter_class", "start_utc", "end_utc", "facility_id",
               "arrived_late").show(3, truncate=False)
    print("sample stays:")
    stays.show(3, truncate=False)
    print("sample labs:")
    lab_cur.select("accession_id", "lab_system", "analyte", "value_raw", "unit_raw", "value_si", "unit_si",
                   "was_amended").show(5, truncate=False)
    ledger = spark.read.option("header", True).csv(str(ROOT / "data" / "_truth" / "chaos_ledger.csv"))
    card = lib["chaos_scorecard"](spark, ledger, {
        "bronze_fhir": fhir, "bronze_hl7": hl7, "bronze_lab": labs, "bronze_claims": claims,
        "resources": res, "encounters": enc, "hl7_events": ev, "stays": stays, "labs": lab_cur,
        "claims": cl, "quarantine": q})
    print("\n--- Chaos scorecard ---")
    card.show(30, truncate=False)
    print("\nunits per test code after SI conversion (should be 1 each):")
    lab_cur.groupBy("loinc", "analyte").agg(F.countDistinct("unit_si").alias("n_units"), F.collect_set("unit_si").alias("units")) \
        .filter("n_units > 1").show(truncate=False)
    print(f"\ntotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
