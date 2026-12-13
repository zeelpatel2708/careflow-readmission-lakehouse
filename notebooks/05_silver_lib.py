# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Silver library (functions only)
# MAGIC Pure PySpark transforms used by `06_silver`. Each function takes Bronze data and returns
# MAGIC **clean rows** plus **quarantined rows** (with the rule that failed). Nothing is written here,
# MAGIC so the same code is unit-tested outside Databricks.
# MAGIC
# MAGIC Written for strict ANSI mode (Databricks serverless): every array access uses `try_element_at`
# MAGIC and every cast uses `try_cast` / `try_to_timestamp`, so one bad value never fails the whole job.

# COMMAND ----------

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

FACILITY_TZ = {"CAL01": "America/Edmonton", "TOR01": "America/Toronto", "HAL01": "America/Halifax"}

# Convert conventional (US) units to the SI units Canadian labs report. Lab B already sends SI;
# Lab A does not, and some tests come in mg/dL from both labs, so Silver converts them all.
SI_FACTORS = [
    ("Glucose", "mg/dL", "mmol/L", 1 / 18.016),
    ("Creatinine", "mg/dL", "umol/L", 88.42),
    ("Urea nitrogen", "mg/dL", "mmol/L", 0.357),
    ("Urea Nitrogen", "mg/dL", "mmol/L", 0.357),
    ("Calcium", "mg/dL", "mmol/L", 1 / 4.008),
    ("Cholesterol", "mg/dL", "mmol/L", 1 / 38.67),
    ("Cholesterol in HDL", "mg/dL", "mmol/L", 1 / 38.67),
    ("Cholesterol in LDL", "mg/dL", "mmol/L", 1 / 38.67),
    ("Low Density Lipoprotein Cholesterol", "mg/dL", "mmol/L", 1 / 38.67),
    ("Triglycerides", "mg/dL", "mmol/L", 1 / 88.57),
    ("Triglyceride", "mg/dL", "mmol/L", 1 / 88.57),
    ("Bilirubin.total", "mg/dL", "umol/L", 17.104),
    ("Magnesium", "mg/dL", "mmol/L", 0.4114),
    ("Phosphate", "mg/dL", "mmol/L", 0.3229),
    ("Hemoglobin", "g/dL", "g/L", 10.0),
    ("Protein", "g/dL", "g/L", 10.0),
    ("Albumin", "g/dL", "g/L", 10.0),
    ("Troponin I.cardiac", "pg/mL", "ng/L", 1.0),          # same quantity, different name
]
# Same unit written two ways by different systems (per test code)
UNIT_SYNONYMS = [
    ("5803-2", "[pH]", "pH"),
    ("5811-5", "{nominal}", "{SG}"),
    ("33914-3", "mL/min", "mL/min/{1.73_m2}"),
]
LATE_AFTER_HOURS = 1.0          # a message that lands more than 1 h after its event is "late"


def fld(arr, i: int):
    """0-based safe array access (null instead of an error when the field is missing)."""
    return F.try_element_at(arr, F.lit(i + 1))


def tz_col(facility_col):
    expr = F.lit(None).cast("string")
    for fac, tz in FACILITY_TZ.items():
        expr = F.when(facility_col == fac, F.lit(tz)).otherwise(expr)
    return expr


def local_to_utc(local_ts, tz):
    """Local wall-clock time -> UTC. Spark picks one offset for the daylight-saving 'double hour';
    `is_ambiguous_local` flags those rows so they can be reviewed."""
    return F.to_utc_timestamp(local_ts, tz)


def is_ambiguous_local(local_ts, tz):
    utc = F.to_utc_timestamp(local_ts, tz)
    return ((F.from_utc_timestamp(utc + F.expr("INTERVAL 1 HOUR"), tz) == local_ts)
            | (F.from_utc_timestamp(utc - F.expr("INTERVAL 1 HOUR"), tz) == local_ts))


def quarantine(df: DataFrame, source: str, key_col, rule_col, detail_col=None) -> DataFrame:
    """Standard shape for the quarantine table."""
    return df.select(
        F.lit(source).alias("source"),
        key_col.cast("string").alias("record_key"),
        rule_col.alias("rule"),
        (detail_col if detail_col is not None else F.lit(None).cast("string")).alias("detail"),
        F.col("_source_file"),
        F.current_timestamp().alias("quarantined_at"),
    )


def latest(df: DataFrame, key: str, *order_desc) -> DataFrame:
    w = Window.partitionBy(key).orderBy(*[F.col(c).desc_nulls_last() for c in order_desc])
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")

# COMMAND ----------

# MAGIC %md ## FHIR (EHR)

# COMMAND ----------

BUNDLE_SCHEMA = "id string, timestamp string, entry array<struct<fullUrl:string, resource:string>>"
PATIENT_SCHEMA = """id string, meta struct<versionId:string>,
  identifier array<struct<type:struct<coding:array<struct<code:string>>>, system:string, value:string>>,
  name array<struct<family:string, given:array<string>>>, gender string, birthDate string,
  deceasedDateTime string, address array<struct<city:string, state:string, postalCode:string>>"""
ENCOUNTER_SCHEMA = """id string, meta struct<versionId:string>, status string,
  class struct<code:string>, type array<struct<coding:array<struct<code:string, display:string>>>>,
  subject struct<reference:string>, period struct<start:string, `end`:string>,
  serviceProvider struct<identifier:struct<value:string>>,
  reasonCode array<struct<coding:array<struct<code:string, display:string>>>>,
  extension array<struct<url:string, valueString:string>>"""
CONDITION_SCHEMA = """id string, code struct<coding:array<struct<code:string, display:string>>>,
  subject struct<reference:string>, encounter struct<reference:string>, onsetDateTime string,
  abatementDateTime string, clinicalStatus struct<coding:array<struct<code:string>>>"""
MED_SCHEMA = """id string, status string,
  medicationCodeableConcept struct<coding:array<struct<code:string, display:string>>>,
  subject struct<reference:string>, encounter struct<reference:string>, authoredOn string"""


def fhir_resources(bronze_fhir: DataFrame) -> DataFrame:
    """One row per resource inside every bundle (resource kept as its JSON text)."""
    b = bronze_fhir.select("bundle_id", "bundle_sent_at", "_source_file", "_ingested_at",
                           F.from_json("raw_bundle", BUNDLE_SCHEMA).alias("b"))
    r = b.select("bundle_id", "bundle_sent_at", "_source_file", "_ingested_at",
                 F.explode_outer("b.entry").alias("e"))
    return (r.select("bundle_id", "bundle_sent_at", "_source_file", "_ingested_at",
                     F.col("e.resource").alias("res"))
             .withColumn("resource_type", F.get_json_object("res", "$.resourceType"))
             .withColumn("resource_id", F.get_json_object("res", "$.id"))
             .withColumn("version", F.expr("try_cast(get_json_object(res, '$.meta.versionId') AS INT)")))


def ref_id(col):
    return F.regexp_extract(col, r"/(.+)$", 1)


def silver_patients(res: DataFrame) -> DataFrame:
    p = res.filter("resource_type = 'Patient'").withColumn("p", F.from_json("res", PATIENT_SCHEMA))
    ident = F.col("p.identifier")
    mr = F.filter(ident, lambda x: fld(x["type"]["coding"], 0)["code"] == "MR")
    jhn = F.filter(ident, lambda x: fld(x["type"]["coding"], 0)["code"] == "JHN")
    out = p.select(
        F.col("p.id").alias("patient_id"),
        fld(mr, 0)["value"].alias("mrn"),
        fld(jhn, 0)["value"].alias("health_card"),
        fld(F.col("p.address"), 0)["state"].alias("province"),
        fld(F.col("p.name"), 0)["family"].alias("family_name"),
        fld(fld(F.col("p.name"), 0)["given"], 0).alias("given_name"),
        F.col("p.gender").alias("gender"),
        F.to_date(F.try_to_timestamp("p.birthDate", F.lit("yyyy-MM-dd"))).alias("birth_date"),
        F.expr("try_cast(p.deceasedDateTime AS TIMESTAMP)").alias("deceased_at"),
        fld(F.col("p.address"), 0)["city"].alias("city"),
        fld(F.col("p.address"), 0)["postalCode"].alias("postal_code"),
        F.split(fld(mr, 0)["value"], "-").getItem(0).alias("facility_id"),
        "version", "bundle_sent_at", "_source_file")
    return latest(out, "patient_id", "version", "bundle_sent_at")


def silver_encounters(res: DataFrame, patient_ids: DataFrame):
    """Returns (latest version per encounter incl. cancellations, quarantine)."""
    e = res.filter("resource_type = 'Encounter'").withColumn("e", F.from_json("res", ENCOUNTER_SCHEMA))
    enc = e.select(
        F.col("e.id").alias("encounter_id"),
        ref_id(F.col("e.subject.reference")).alias("patient_id"),
        F.col("e.status").alias("status"),
        F.col("e.class.code").alias("class_code"),
        fld(F.col("e.extension"), 0)["valueString"].alias("encounter_class"),
        fld(fld(F.col("e.type"), 0)["coding"], 0)["code"].alias("type_code"),
        fld(fld(F.col("e.type"), 0)["coding"], 0)["display"].alias("type_display"),
        fld(fld(F.col("e.reasonCode"), 0)["coding"], 0)["code"].alias("reason_code"),
        fld(fld(F.col("e.reasonCode"), 0)["coding"], 0)["display"].alias("reason_display"),
        F.col("e.period.start").alias("start_local_iso"),
        F.col("e.period.end").alias("end_local_iso"),
        F.expr("try_cast(e.period.start AS TIMESTAMP)").alias("start_utc"),
        F.expr("try_cast(e.period.`end` AS TIMESTAMP)").alias("end_utc"),
        F.col("e.serviceProvider.identifier.value").alias("facility_id"),
        "version", "bundle_id", "bundle_sent_at", "_source_file")
    # late arrival: the first (version 1) bundle landed more than 1 h after the visit ended
    enc = enc.withColumn("arrival_delay_hours",
                         (F.col("bundle_sent_at").cast("long") - F.col("end_utc").cast("long")) / 3600.0)
    first_sent = (enc.filter("version = 1").groupBy("encounter_id")
                     .agg(F.min("arrival_delay_hours").alias("first_delay_h")))
    cur = latest(enc, "encounter_id", "version", "bundle_sent_at").drop("arrival_delay_hours")
    cur = (cur.join(first_sent, "encounter_id", "left")
              .withColumn("arrived_late", F.coalesce(F.col("first_delay_h") > LATE_AFTER_HOURS, F.lit(False)))
              .withColumnRenamed("first_delay_h", "arrival_delay_hours"))

    known = patient_ids.select(F.col("patient_id").alias("_pid")).distinct()
    cur = cur.join(known, cur.patient_id == known._pid, "left")
    rule = (F.when(F.col("start_utc").isNull() | F.col("end_utc").isNull(), "missing_or_bad_period")
             .when(F.col("end_utc") < F.col("start_utc"), "stop_before_start")
             .when(F.col("_pid").isNull(), "orphan_patient_ref"))
    cur = cur.withColumn("_rule", rule).drop("_pid")
    bad = cur.filter("_rule IS NOT NULL AND status <> 'entered-in-error'")
    q = quarantine(bad, "fhir_encounter", F.col("encounter_id"), F.col("_rule"),
                   F.concat_ws(" -> ", "start_local_iso", "end_local_iso"))
    good = cur.filter("_rule IS NULL OR status = 'entered-in-error'").drop("_rule")
    return good, q


def silver_conditions(res: DataFrame) -> DataFrame:
    c = res.filter("resource_type = 'Condition'").withColumn("c", F.from_json("res", CONDITION_SCHEMA))
    out = c.select(
        F.col("c.id").alias("condition_id"),
        ref_id(F.col("c.encounter.reference")).alias("encounter_id"),
        ref_id(F.col("c.subject.reference")).alias("patient_id"),
        fld(F.col("c.code.coding"), 0)["code"].alias("snomed_code"),
        fld(F.col("c.code.coding"), 0)["display"].alias("description"),
        F.to_date(F.expr("try_cast(c.onsetDateTime AS TIMESTAMP)")).alias("onset_date"),
        F.to_date(F.expr("try_cast(c.abatementDateTime AS TIMESTAMP)")).alias("abatement_date"),
        fld(F.col("c.clinicalStatus.coding"), 0)["code"].alias("clinical_status"),
        "bundle_sent_at", "_source_file")
    return latest(out, "condition_id", "bundle_sent_at")


def silver_medications(res: DataFrame) -> DataFrame:
    m = res.filter("resource_type = 'MedicationRequest'").withColumn("m", F.from_json("res", MED_SCHEMA))
    out = m.select(
        F.col("m.id").alias("medication_request_id"),
        ref_id(F.col("m.encounter.reference")).alias("encounter_id"),
        ref_id(F.col("m.subject.reference")).alias("patient_id"),
        fld(F.col("m.medicationCodeableConcept.coding"), 0)["code"].alias("rxnorm_code"),
        fld(F.col("m.medicationCodeableConcept.coding"), 0)["display"].alias("medication"),
        F.col("m.status").alias("status"),
        F.expr("try_cast(m.authoredOn AS TIMESTAMP)").alias("authored_at"),
        "bundle_sent_at", "_source_file")
    return latest(out, "medication_request_id", "bundle_sent_at")

# COMMAND ----------

# MAGIC %md ## HL7 v2 (admissions)

# COMMAND ----------

def _segment(segs, name):
    return F.split(fld(F.filter(segs, lambda s: s.startswith(name + "|")), 0), r"\|")


def hl7_events(bronze_hl7: DataFrame) -> DataFrame:
    """One row per HL7 message, parsed. Exact re-sends are removed (first copy kept)."""
    segs = F.split("raw_message", "\r")
    msh, evn = _segment(segs, "MSH"), _segment(segs, "EVN")
    pid, pv1 = _segment(segs, "PID"), _segment(segs, "PV1")
    name = F.split(fld(pid, 5), r"\^")
    addr = F.split(fld(pid, 11), r"\^")
    fmt = F.lit("yyyyMMddHHmmss")
    df = bronze_hl7.select(
        fld(msh, 9).alias("message_control_id"),
        fld(F.split(fld(msh, 8), r"\^"), 1).alias("event_type"),
        fld(msh, 3).alias("facility_id"),
        F.try_to_timestamp(fld(msh, 6), fmt).alias("sent_local"),
        F.try_to_timestamp(fld(evn, 2), fmt).alias("event_local"),
        fld(F.split(fld(pid, 3), r"\^"), 0).alias("mrn"),
        fld(name, 0).alias("family_name"), fld(name, 1).alias("given_name"),
        F.to_date(F.try_to_timestamp(fld(pid, 7), F.lit("yyyyMMdd"))).alias("birth_date"),
        fld(pid, 8).alias("gender"),
        fld(addr, 4).alias("postal_code"),
        fld(pv1, 19).alias("encounter_id"),
        F.try_to_timestamp(fld(pv1, 44), fmt).alias("admit_local"),
        F.try_to_timestamp(fld(pv1, 45), fmt).alias("discharge_local"),
        "raw_message", "_source_file", "_ingested_at")
    tz = tz_col(F.col("facility_id"))
    df = (df.withColumn("timezone", tz)
            .withColumn("sent_utc", local_to_utc(F.col("sent_local"), tz))
            .withColumn("event_utc", local_to_utc(F.col("event_local"), tz))
            .withColumn("admit_utc", local_to_utc(F.col("admit_local"), tz))
            .withColumn("discharge_utc", local_to_utc(F.col("discharge_local"), tz))
            .withColumn("dst_ambiguous", F.coalesce(is_ambiguous_local(F.col("admit_local"), tz)
                                                    | is_ambiguous_local(F.col("discharge_local"), tz), F.lit(False)))
            .withColumn("arrival_delay_hours",
                        (F.col("sent_utc").cast("long") - F.col("event_utc").cast("long")) / 3600.0)
            .withColumn("arrived_late", F.coalesce(F.col("arrival_delay_hours") > LATE_AFTER_HOURS, F.lit(False))))
    return latest(df, "message_control_id", "_ingested_at")   # duplicates: keep one copy


def hl7_split(events: DataFrame):
    rule = (F.when(F.col("encounter_id").isNull() | (F.col("encounter_id") == ""), "missing_visit_number")
             .when(F.col("admit_utc").isNull(), "bad_admit_time")
             .when(F.col("timezone").isNull(), "unknown_facility"))
    e = events.withColumn("_rule", rule)
    q = quarantine(e.filter("_rule IS NOT NULL"), "hl7", F.col("message_control_id"), F.col("_rule"))
    return e.filter("_rule IS NULL").drop("_rule"), q


def adt_stays(events: DataFrame) -> DataFrame:
    """One row per hospital stay, built from A01 + A03 whatever order they arrived in."""
    a = events
    return (a.groupBy("encounter_id").agg(
                F.first("facility_id", ignorenulls=True).alias("facility_id"),
                F.max_by("mrn", "sent_utc").alias("mrn"),
                F.max_by("family_name", "sent_utc").alias("family_name"),
                F.max_by("given_name", "sent_utc").alias("given_name"),
                F.max_by("birth_date", "sent_utc").alias("birth_date"),
                F.max_by("postal_code", "sent_utc").alias("postal_code"),
                F.max_by("gender", "sent_utc").alias("gender"),
                F.min("admit_utc").alias("admit_utc"),
                F.max("discharge_utc").alias("discharge_utc"),
                F.min(F.when(F.col("event_type") == "A01", F.col("sent_utc"))).alias("a01_received_utc"),
                F.min(F.when(F.col("event_type") == "A03", F.col("sent_utc"))).alias("a03_received_utc"),
                F.max(F.col("dst_ambiguous").cast("int")).cast("boolean").alias("dst_ambiguous"))
            .withColumn("out_of_order", F.coalesce(F.col("a03_received_utc") < F.col("a01_received_utc"), F.lit(False)))
            .withColumn("is_discharged", F.col("discharge_utc").isNotNull()))

# COMMAND ----------

# MAGIC %md ## Labs

# COMMAND ----------

def silver_labs(bronze_lab: DataFrame, spark):
    """Returns (current result per accession, quarantine). Units converted to SI;
    exact repeats dropped; corrected results replace the original."""
    factors = spark.createDataFrame(SI_FACTORS, "analyte string, from_unit string, si_unit string, factor double")
    tz = tz_col(F.col("facility_id"))
    df = (bronze_lab
          .withColumn("analyte", F.trim(F.split("test_name", r" \[").getItem(0)))
          .withColumn("value_raw", F.expr("try_cast(value AS DOUBLE)"))
          .withColumn("unit_raw", F.nullif(F.trim("unit"), F.lit("")))
          .withColumn("collected_utc", local_to_utc(F.try_to_timestamp("collected_local", F.lit("yyyy-MM-dd HH:mm")), tz))
          .withColumn("reported_utc", local_to_utc(F.try_to_timestamp("reported_local", F.lit("yyyy-MM-dd HH:mm")), tz)))
    df = df.join(F.broadcast(factors), (df.analyte == factors.analyte) & (df.unit_raw == factors.from_unit), "left") \
           .drop(factors.analyte)
    df = (df.withColumn("value_si", F.when(F.col("factor").isNotNull(), F.col("value_raw") * F.col("factor"))
                                     .otherwise(F.col("value_raw")))
            .withColumn("unit_si", F.coalesce("si_unit", "unit_raw"))
            .drop("factor", "si_unit", "from_unit"))
    syn = spark.createDataFrame(UNIT_SYNONYMS, "syn_loinc string, syn_from string, syn_to string")
    df = (df.join(F.broadcast(syn), (df.loinc == syn.syn_loinc) & (df.unit_si == syn.syn_from), "left")
            .withColumn("unit_si", F.coalesce("syn_to", "unit_si"))
            .drop("syn_loinc", "syn_from", "syn_to"))

    # exact repeats (same row sent twice) -> keep one
    df = df.dropDuplicates(["accession_id", "result_status", "value", "unit", "reported_local"])

    # plausibility: data-driven upper bound per test (10 x its 99th percentile among final results)
    bounds = (df.filter("unit_si IS NOT NULL AND value_si >= 0")
                .groupBy("loinc").agg((F.percentile_approx("value_si", 0.99) * 10).alias("upper_bound")))
    df = df.join(F.broadcast(bounds), "loinc", "left")
    rule = (F.when(F.col("unit_si").isNull(), "missing_unit")
             .when(F.col("value_raw").isNull(), "non_numeric_value")
             .when(F.col("value_si") < 0, "impossible_value")
             .when(F.col("value_si") > F.col("upper_bound"), "impossible_value"))
    df = df.withColumn("_rule", rule)
    q = quarantine(df.filter("_rule IS NOT NULL"), "lab", F.col("accession_id"), F.col("_rule"),
                   F.concat_ws(" ", F.col("value"), F.coalesce("unit", F.lit("<no unit>"))))
    ok = df.filter("_rule IS NULL").drop("_rule", "upper_bound")

    # amendments: a 'corrected' result replaces the 'final' one for the same accession
    amended = ok.groupBy("accession_id").agg(
        F.max((F.col("result_status") == "corrected").cast("int")).cast("boolean").alias("was_amended"))
    cur = latest(ok.withColumn("_corr", (F.col("result_status") == "corrected").cast("int")),
                 "accession_id", "_corr", "reported_utc").drop("_corr")
    cur = cur.join(amended, "accession_id").select(
        "accession_id", "lab_system", "mrn", "patient_last", "patient_first", "birth_date", "facility_id",
        F.col("encounter_ref").alias("encounter_id"), "loinc", "test_name", "analyte",
        "value_raw", "unit_raw", "value_si", "unit_si", "result_status", "was_amended",
        "collected_utc", "reported_utc", "_source_file")
    return cur, q

# COMMAND ----------

# MAGIC %md ## Claims

# COMMAND ----------

def silver_claims(bronze_claims: DataFrame):
    df = (bronze_claims
          .withColumn("total_cost_cad", F.expr("try_cast(total_cost_cad AS DOUBLE)"))
          .withColumn("payer_paid_cad", F.expr("try_cast(payer_paid_cad AS DOUBLE)"))
          .withColumn("service_start_date", F.to_date(F.try_to_timestamp("service_start_date", F.lit("yyyy-MM-dd"))))
          .withColumn("service_end_date", F.to_date(F.try_to_timestamp("service_end_date", F.lit("yyyy-MM-dd"))))
          .withColumn("birth_date", F.to_date(F.try_to_timestamp("birth_date", F.lit("yyyy-MM-dd"))))
          .withColumn("health_card_number", F.nullif(F.trim("health_card_number"), F.lit("")))
          .withColumn("needs_identity_match", F.col("health_card_number").isNull()))
    df = latest(df, "claim_id", "_ingested_at")
    rule = (F.when(F.col("total_cost_cad") < 0, "cost_negative")
             .when(F.col("service_start_date").isNull(), "bad_service_date"))
    df = df.withColumn("_rule", rule)
    q = quarantine(df.filter("_rule IS NOT NULL"), "claims", F.col("claim_id"), F.col("_rule"),
                   F.col("total_cost_cad").cast("string"))
    keep = ["claim_id", "health_card_number", "province", "last_name", "first_name", "birth_date",
            "postal_code", "facility_id", "service_start_date", "service_end_date", "care_setting",
            "diagnosis_snomed", "total_cost_cad", "payer_paid_cad", "needs_identity_match", "_source_file"]
    return df.filter("_rule IS NULL").select(*keep), q

# COMMAND ----------

# MAGIC %md ## Chaos scorecard
# MAGIC Compares what the pipeline flagged with the generator's answer key (`chaos_ledger.csv`).
# MAGIC Only problems on records that actually reached the lakehouse are counted.

# COMMAND ----------

PENDING_MPI = {"name_typo", "postal_code_typo", "dob_swap"}   # caught later by the Master Patient Index


def chaos_scorecard(spark, ledger: DataFrame, d: dict) -> DataFrame:
    """d holds: bronze_fhir, bronze_hl7, bronze_lab, bronze_claims, resources, encounters, hl7_events,
    stays, labs, claims, quarantine."""
    q = d["quarantine"]
    k = lambda df, col: df.select(F.col(col).cast("string").alias("record_key")).distinct()
    detected = {
        ("duplicate", "fhir"): k(d["bronze_fhir"].groupBy("bundle_id").count().filter("count > 1"), "bundle_id"),
        ("duplicate", "hl7"): k(d["bronze_hl7"].groupBy("message_control_id").count().filter("count > 1"),
                                "message_control_id"),
        ("duplicate", "lab"): k(d["bronze_lab"].groupBy("accession_id", "result_status", "value", "reported_local")
                                .count().filter("count > 1"), "accession_id"),
        ("late_arrival", "fhir"): k(d["encounters"].filter("arrived_late"), "encounter_id"),
        ("late_arrival", "hl7"): d["hl7_events"].filter("arrived_late")
            .select(F.concat_ws("-", "encounter_id", "event_type").alias("record_key")).distinct(),
        ("out_of_order", "hl7"): k(d["stays"].filter("out_of_order"), "encounter_id"),
        ("dst_ambiguous_local_time", "hl7"): k(d["stays"].filter("dst_ambiguous"), "encounter_id"),
        ("entered_in_error", "fhir"): k(d["encounters"].filter("status = 'entered-in-error'"), "encounter_id"),
        ("stop_before_start", "fhir"): k(q.filter("source = 'fhir_encounter' AND rule = 'stop_before_start'"), "record_key"),
        ("orphan_patient_ref", "fhir"): k(q.filter("source = 'fhir_encounter' AND rule = 'orphan_patient_ref'"), "record_key"),
        ("missing_unit", "lab"): k(q.filter("source = 'lab' AND rule = 'missing_unit'"), "record_key"),
        ("impossible_value", "lab"): k(q.filter("source = 'lab' AND rule = 'impossible_value'"), "record_key"),
        ("amended_result", "lab"): k(d["labs"].filter("was_amended"), "accession_id"),
        ("missing_health_card", "claims"): k(d["claims"].filter("needs_identity_match"), "claim_id"),
        ("cost_negative", "claims"): k(q.filter("source = 'claims' AND rule = 'cost_negative'"), "record_key"),
    }
    if d.get("mpi") is not None:   # identity problems are caught by the Master Patient Index
        adt = d["mpi"].filter("source = 'adt'")
        detected[("name_typo", "hl7")] = k(adt.filter("name_mismatch"), "record_key")
        detected[("postal_code_typo", "hl7")] = k(adt.filter("postal_mismatch"), "record_key")
        detected[("dob_swap", "hl7")] = k(adt.filter("dob_swapped"), "record_key")
    # records that reached the lakehouse, per source
    enc_ids = k(d["resources"].filter("resource_type = 'Encounter'"), "resource_id")
    universe = {
        "fhir": k(d["bronze_fhir"], "bundle_id").unionByName(enc_ids),
        "hl7": k(d["bronze_hl7"], "message_control_id")
            .unionByName(k(d["hl7_events"], "encounter_id"))
            .unionByName(d["hl7_events"].select(F.concat_ws("-", "encounter_id", "event_type").alias("record_key"))),
        "lab": k(d["bronze_lab"], "accession_id"),
        "claims": k(d["bronze_claims"], "claim_id"),
    }
    led = (ledger.withColumn("src", F.when(F.col("source").startswith("lab"), "lab").otherwise(F.col("source")))
                 .select("issue", "src", F.col("record_key").cast("string").alias("record_key")).distinct())
    rows = []
    for (issue, src) in sorted({(r.issue, r.src) for r in led.select("issue", "src").distinct().collect()}):
        inj = led.filter((F.col("issue") == issue) & (F.col("src") == src)).select("record_key")
        inj = inj.join(universe[src], "record_key", "left_semi")
        n_inj = inj.count()
        if (issue, src) not in detected:
            rows.append((issue, src, n_inj, None, None, None, None, "pending: Master Patient Index" if issue in PENDING_MPI else "not checked"))
            continue
        det = detected[(issue, src)]
        caught = inj.join(det, "record_key", "left_semi").count()
        extra = det.join(inj, "record_key", "left_anti")
        # a flag on a record that had a *different* injected problem (e.g. an A01 message pushed
        # after its A03) is explained, not a false alarm
        base = F.regexp_replace("record_key", "-A0[13]$", "")
        other = (led.filter(F.col("src") == src)
                    .select(F.regexp_replace("record_key", "-A0[13]$", "").alias("_k")).distinct())
        explained = extra.withColumn("_b", base).join(other, F.col("_b") == F.col("_k"), "left_semi").count()
        rows.append((issue, src, n_inj, caught, extra.count() - explained, explained,
                     round(100.0 * caught / n_inj, 2) if n_inj else None, "checked"))
    schema = ("issue string, source string, injected long, caught long, false_alarms long, "
              "flagged_due_to_other_issue long, catch_rate_pct double, status string")
    return spark.createDataFrame(rows, schema).orderBy(F.col("injected").desc())
