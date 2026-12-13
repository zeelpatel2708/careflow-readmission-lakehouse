# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Identity, privacy and Gold library (functions only)
# MAGIC Used by `09_master_patient_index`, `10_gold` and the scorecard. Pure PySpark, ANSI-safe, unit-tested
# MAGIC outside Databricks.
# MAGIC
# MAGIC * **Master Patient Index (MPI)**: one person, many IDs. Links admissions (HL7), labs and claims to the
# MAGIC   EHR patient, deterministically (MRN, health card) and probabilistically (name, birth date, postal code).
# MAGIC * **Privacy**: salted SHA-256 keys, age bands, generalised postal areas, k-anonymity check.
# MAGIC * **Gold**: star schema with an SCD Type 2 patient dimension and the 30-day readmission label.

# COMMAND ----------

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

FACILITY_TZ = {"CAL01": "America/Edmonton", "TOR01": "America/Toronto", "HAL01": "America/Halifax"}
AGE_BANDS = [(0, "0-17"), (18, "18-39"), (40, "40-64"), (65, "65-74"), (75, "75-84"), (85, "85+")]
MATCH_THRESHOLD = 0.85          # probabilistic match accepted at or above this score
REVIEW_MARGIN = 0.05            # best and second-best candidates closer than this -> needs review
K_ANONYMITY = 5                 # every published combination of quasi-identifiers must cover >= 5 people
READMIT_DAYS = 30
ACUTE_CLASSES = ("inpatient", "emergency")


def norm_name(c):
    """Upper case, letters only: 'O'Keefe ' -> 'OKEEFE'."""
    return F.upper(F.regexp_replace(F.coalesce(c, F.lit("")), "[^A-Za-z]", ""))


def norm_postal(c):
    return F.upper(F.regexp_replace(F.coalesce(c, F.lit("")), r"\s", ""))


def name_sim(a, b):
    """1.0 = identical, 0.0 = nothing in common (normalised Levenshtein)."""
    longest = F.greatest(F.length(a), F.length(b))
    return F.when(longest == 0, F.lit(0.0)).otherwise(1 - F.levenshtein(a, b) / longest)

# COMMAND ----------

# MAGIC %md ## Master Patient Index

# COMMAND ----------

def golden_patients(silver_patient: DataFrame) -> DataFrame:
    """The EHR is the system of record: one golden record per patient."""
    return silver_patient.select(
        "patient_id", "mrn", "health_card", "province", "gender", "birth_date",
        norm_name(F.col("given_name")).alias("g_given"),
        norm_name(F.col("family_name")).alias("g_family"),
        norm_postal(F.col("postal_code")).alias("g_postal"))


def identity_mentions(adt_stay: DataFrame, labs: DataFrame, claims: DataFrame) -> DataFrame:
    """Every place a patient is identified outside the EHR, in one shape."""
    adt = adt_stay.select(
        F.lit("adt").alias("source"), F.col("encounter_id").alias("record_key"), "mrn",
        F.lit(None).cast("string").alias("health_card"), F.lit(None).cast("string").alias("province"),
        norm_name(F.col("given_name")).alias("given"), norm_name(F.col("family_name")).alias("family"),
        "birth_date", norm_postal(F.col("postal_code")).alias("postal"))
    lab = (labs.select("mrn", "patient_first", "patient_last", "birth_date").distinct()
               .select(F.lit("lab").alias("source"),
                       F.concat_ws("|", "mrn", "patient_first", "patient_last", "birth_date").alias("record_key"),
                       "mrn", F.lit(None).cast("string").alias("health_card"),
                       F.lit(None).cast("string").alias("province"),
                       norm_name(F.col("patient_first")).alias("given"),
                       norm_name(F.col("patient_last")).alias("family"),
                       F.to_date(F.col("birth_date")).alias("birth_date"),
                       F.lit("").alias("postal")))
    clm = claims.select(
        F.lit("claims").alias("source"), F.col("claim_id").alias("record_key"),
        F.lit(None).cast("string").alias("mrn"), F.col("health_card_number").alias("health_card"), "province",
        norm_name(F.col("first_name")).alias("given"), norm_name(F.col("last_name")).alias("family"),
        "birth_date", norm_postal(F.col("postal_code")).alias("postal"))
    return adt.unionByName(lab).unionByName(clm)


def _compare(df: DataFrame) -> DataFrame:
    """Field-level agreement between a mention and its golden record (data-steward flags)."""
    swapped = F.when(F.dayofmonth("birth_date") <= 12,
                     F.make_date(F.year("birth_date"), F.dayofmonth("birth_date"), F.month("birth_date")))
    return (df.withColumn("name_mismatch", (F.col("given") != F.col("g_given")) | (F.col("family") != F.col("g_family")))
              .withColumn("postal_mismatch", (F.col("postal") != "") & (F.col("postal") != F.col("g_postal")))
              .withColumn("dob_mismatch", F.col("birth_date") != F.col("g_birth_date"))
              .withColumn("dob_swapped", F.coalesce(F.col("dob_mismatch") & (swapped == F.col("g_birth_date")), F.lit(False))))


def master_patient_index(golden: DataFrame, mentions: DataFrame) -> DataFrame:
    """Returns one row per mention: the patient it belongs to, how it was matched, and any mismatches."""
    g = golden.withColumnRenamed("birth_date", "g_birth_date")

    # 1. deterministic: hospital MRN (ADT, labs) or provincial health card (claims)
    by_mrn = mentions.filter(F.col("mrn").isNotNull()).alias("m").join(
        g.alias("g"), F.col("m.mrn") == F.col("g.mrn"), "left")
    by_mrn = by_mrn.select("m.*", "g.patient_id", "g.g_given", "g.g_family", "g.g_postal", "g.g_birth_date") \
                   .withColumn("match_method", F.when(F.col("patient_id").isNotNull(), "mrn")) \
                   .withColumn("match_score", F.when(F.col("patient_id").isNotNull(), F.lit(1.0)))
    by_hcn = mentions.filter(F.col("mrn").isNull() & F.col("health_card").isNotNull()).alias("m").join(
        g.alias("g"), (F.col("m.health_card") == F.col("g.health_card")) & (F.col("m.province") == F.col("g.province")), "left")
    by_hcn = by_hcn.select("m.*", "g.patient_id", "g.g_given", "g.g_family", "g.g_postal", "g.g_birth_date") \
                   .withColumn("match_method", F.when(F.col("patient_id").isNotNull(), "health_card")) \
                   .withColumn("match_score", F.when(F.col("patient_id").isNotNull(), F.lit(1.0)))
    deterministic = by_mrn.unionByName(by_hcn)
    matched = deterministic.filter("patient_id IS NOT NULL")

    # 2. probabilistic: whatever is left (e.g. claims with no health card)
    left = (deterministic.filter("patient_id IS NULL").select(mentions.columns)
            .unionByName(mentions.filter(F.col("mrn").isNull() & F.col("health_card").isNull())))
    cand = left.alias("m").join(
        g.alias("g"),
        (F.col("m.birth_date") == F.col("g.g_birth_date"))                                  # block 1: same birth date
        | ((F.col("m.postal") == F.col("g.g_postal")) & (F.soundex("m.family") == F.soundex("g.g_family"))),  # block 2
        "inner")
    score = (0.35 * name_sim(F.col("m.family"), F.col("g.g_family"))
             + 0.25 * name_sim(F.col("m.given"), F.col("g.g_given"))
             + 0.25 * (F.col("m.birth_date") == F.col("g.g_birth_date")).cast("double")
             + 0.15 * (F.col("m.postal") == F.col("g.g_postal")).cast("double"))
    cand = cand.select("m.*", "g.patient_id", "g.g_given", "g.g_family", "g.g_postal", "g.g_birth_date",
                       score.alias("match_score"))
    w = Window.partitionBy("source", "record_key").orderBy(F.col("match_score").desc())
    ranked = (cand.withColumn("_rank", F.row_number().over(w))
                  .withColumn("_second", F.lead("match_score").over(w)))
    best = ranked.filter("_rank = 1")
    best = best.withColumn(
        "match_method",
        F.when(F.col("match_score") < MATCH_THRESHOLD, "unmatched")
         .when(F.coalesce(F.col("match_score") - F.col("_second"), F.lit(1.0)) < REVIEW_MARGIN, "needs_review")
         .otherwise("probabilistic"))
    best = best.withColumn("patient_id", F.when(F.col("match_method") == "probabilistic", F.col("patient_id"))) \
               .drop("_rank", "_second")
    no_cand = left.join(best.select("source", "record_key"), ["source", "record_key"], "left_anti") \
                  .withColumn("patient_id", F.lit(None).cast("string")) \
                  .withColumn("g_given", F.lit(None).cast("string")).withColumn("g_family", F.lit(None).cast("string")) \
                  .withColumn("g_postal", F.lit(None).cast("string")).withColumn("g_birth_date", F.lit(None).cast("date")) \
                  .withColumn("match_score", F.lit(None).cast("double")).withColumn("match_method", F.lit("unmatched"))

    out = _compare(matched.unionByName(best).unionByName(no_cand))
    linked = F.col("patient_id").isNotNull()     # flags only make sense against the patient actually matched
    for c in ("name_mismatch", "postal_mismatch", "dob_mismatch", "dob_swapped"):
        out = out.withColumn(c, linked & F.coalesce(F.col(c), F.lit(False)))
    return out.select("source", "record_key", "patient_id", "match_method", F.round("match_score", 3).alias("match_score"),
                      F.coalesce("name_mismatch", F.lit(False)).alias("name_mismatch"),
                      F.coalesce("postal_mismatch", F.lit(False)).alias("postal_mismatch"),
                      F.coalesce("dob_mismatch", F.lit(False)).alias("dob_mismatch"),
                      "dob_swapped")

# COMMAND ----------

# MAGIC %md ## Privacy helpers

# COMMAND ----------

def pseudo_key(col, salt: str):
    """Salted SHA-256: stable join key, cannot be reversed or looked up without the secret salt."""
    return F.sha2(F.concat(F.col(col).cast("string"), F.lit(salt)), 256)


def age_band(birth_col, on_date_col):
    years = F.floor(F.months_between(on_date_col, birth_col) / 12)
    expr = F.lit(None).cast("string")
    for lo, label in AGE_BANDS:
        expr = F.when(years >= lo, F.lit(label)).otherwise(expr)
    return expr


def k_anonymize_area(df: DataFrame, quasi=("age_band", "gender"), area="fsa", k=K_ANONYMITY):
    """Generalise the postal area until every (quasi-identifiers + area) group has >= k people:
    FSA 'M5V' -> first letter 'M**' (postal district) -> '***'. Returns (df, report)."""
    def small_groups(d, col):
        g = d.groupBy(*quasi, col).agg(F.countDistinct("patient_key").alias("_k"))
        return d.join(g, list(quasi) + [col], "left")

    d1 = small_groups(df.withColumn("area_l0", F.col(area)), "area_l0")
    d1 = d1.withColumn("area_l1", F.when(F.col("_k") >= k, F.col("area_l0"))
                                   .otherwise(F.concat(F.substring("area_l0", 1, 1), F.lit("**")))).drop("_k")
    d2 = small_groups(d1, "area_l1")
    d2 = d2.withColumn("area_generalized", F.when(F.col("_k") >= k, F.col("area_l1")).otherwise(F.lit("***"))).drop("_k")
    d3 = small_groups(d2, "area_generalized")
    report = d3.agg(
        F.countDistinct("patient_key").alias("patients"),
        F.sum(F.when(F.col("area_l1") != F.col("area_l0"), 1).otherwise(0)).alias("rows_generalized_to_district"),
        F.sum(F.when(F.col("area_generalized") == "***", 1).otherwise(0)).alias("rows_suppressed"),
        F.min(F.when(F.col("area_generalized") != "***", F.col("_k"))).alias("min_group_size_published"))
    return d3.drop("_k", "area_l0", "area_l1"), report

# COMMAND ----------

# MAGIC %md ## Gold builders

# COMMAND ----------

def dim_date(spark, start: str, end: str) -> DataFrame:
    d = spark.sql(f"SELECT explode(sequence(DATE'{start}', DATE'{end}', INTERVAL 1 DAY)) AS date")
    return d.select(
        F.date_format("date", "yyyyMMdd").cast("int").alias("date_key"), "date",
        F.year("date").alias("year"), F.quarter("date").alias("quarter"), F.month("date").alias("month"),
        F.date_format("date", "MMMM").alias("month_name"), F.dayofweek("date").alias("day_of_week"),
        F.date_format("date", "EEEE").alias("day_name"),
        F.dayofweek("date").isin(1, 7).alias("is_weekend"))


def date_key(col):
    return F.date_format(col, "yyyyMMdd").cast("int")


def dim_patient_scd2_backfill(patients: DataFrame, start: str, end_col) -> DataFrame:
    """SCD Type 2 history built from events we know happened: birth, birthdays that move a patient into a
    new age band, and death. One row per version with valid_from / valid_to / is_current.
    `start` is only a fallback when a birth date is missing."""
    thresholds = [lo for lo, _ in AGE_BANDS if lo > 0]
    change_dates = F.array(*[F.add_months("birth_date", 12 * t) for t in thresholds], F.col("death_date"))
    p = (patients
         .withColumn("_end", end_col)
         .withColumn("_dates", F.array_sort(F.array_distinct(F.concat(
             F.array(F.coalesce(F.col("birth_date"), F.lit(start).cast("date"))),
             F.filter(change_dates, lambda d: d.isNotNull()
                      & (d > F.coalesce(F.col("birth_date"), F.lit(start).cast("date"))) & (d <= F.col("_end")))))))
         .select("*", F.posexplode("_dates").alias("_pos", "valid_from")))
    w = Window.partitionBy("patient_key").orderBy("valid_from")
    p = (p.withColumn("valid_to", F.coalesce(F.date_sub(F.lead("valid_from").over(w), 1), F.lit("9999-12-31").cast("date")))
          .withColumn("is_current", F.col("valid_to") == F.lit("9999-12-31").cast("date")))
    return _patient_attrs(p, F.col("valid_from"))


def _patient_attrs(p: DataFrame, as_of) -> DataFrame:
    p = (p.withColumn("age_band", age_band(F.col("birth_date"), as_of))
          .withColumn("is_deceased", F.coalesce(F.col("death_date") <= as_of, F.lit(False))))
    p = p.withColumn("attr_hash", F.sha2(F.concat_ws("|", "age_band", "gender", "province", "fsa_generalized",
                                                     F.col("is_deceased").cast("string")), 256))
    return p.select(F.xxhash64("patient_key", "valid_from").alias("patient_sk"), "patient_key", "age_band", "gender",
                    "province", "fsa_generalized", "is_deceased", "valid_from", "valid_to", "is_current", "attr_hash")


def dim_patient_snapshot(patients: DataFrame, as_of: str) -> DataFrame:
    """Today's attributes for the incremental SCD2 MERGE."""
    d = F.lit(as_of).cast("date")
    p = patients.withColumn("valid_from", d).withColumn("valid_to", F.lit("9999-12-31").cast("date")) \
                .withColumn("is_current", F.lit(True))
    return _patient_attrs(p, d)


SCD2_MERGE_SQL = """
MERGE INTO {table} t
USING (
  SELECT s.patient_key AS merge_key, s.* FROM {src} s
  UNION ALL
  -- changed patients appear a second time with a NULL key, so they fall through to INSERT
  SELECT NULL AS merge_key, s.* FROM {src} s
  JOIN {table} c ON c.patient_key = s.patient_key AND c.is_current AND c.attr_hash <> s.attr_hash
) u
ON t.patient_key = u.merge_key AND t.is_current
WHEN MATCHED AND t.attr_hash <> u.attr_hash THEN
  UPDATE SET is_current = false, valid_to = date_sub(u.valid_from, 1)
WHEN NOT MATCHED THEN
  INSERT (patient_sk, patient_key, age_band, gender, province, fsa_generalized, is_deceased,
          valid_from, valid_to, is_current, attr_hash)
  VALUES (u.patient_sk, u.patient_key, u.age_band, u.gender, u.province, u.fsa_generalized, u.is_deceased,
          u.valid_from, u.valid_to, u.is_current, u.attr_hash)
"""


PLANNED_TOLERANCE_HOURS = 1.0   # a return within 1 h of an exact weekly interval is a scheduled visit


def fact_encounter(enc: DataFrame, dim_patient: DataFrame, salt: str, data_end) -> DataFrame:
    """One row per visit with the 30-day **unplanned** readmission label.

    Like CIHI's measure, planned returns are excluded. In this data, scheduled care shows up as acute
    visits that start exactly 7, 14, 21... days after the previous one (to the minute); those are flagged
    `is_planned_visit`, are not counted as readmissions, and are not used as index stays.
    label_observable is False when 30 days have not yet passed: those rows must not be used for training."""
    e = (enc.filter("status <> 'entered-in-error'")
            .withColumn("patient_key", pseudo_key("patient_id", salt))
            .withColumn("encounter_key", pseudo_key("encounter_id", salt))
            .withColumn("is_acute", F.col("encounter_class").isin(*ACUTE_CLASSES)))
    acute = e.filter("is_acute")
    w = Window.partitionBy("patient_key").orderBy("start_utc")
    gap_h = (F.col("start_utc").cast("long") - F.lag("start_utc").over(w).cast("long")) / 3600.0
    off_h = F.least(F.pmod(gap_h, F.lit(168.0)), F.lit(168.0) - F.pmod(gap_h, F.lit(168.0)))
    acute = acute.withColumn("is_planned_visit", F.coalesce((gap_h >= 167) & (off_h <= PLANNED_TOLERANCE_HOURS), F.lit(False)))
    later = w.rowsBetween(1, Window.unboundedFollowing)
    acute = (acute.withColumn("next_unplanned_start", F.min(F.when(~F.col("is_planned_visit"), F.col("start_utc"))).over(later))
                  .withColumn("days_to_readmission",
                              (F.col("next_unplanned_start").cast("long") - F.col("end_utc").cast("long")) / 86400.0)
                  .withColumn("readmit_30d", F.coalesce((F.col("days_to_readmission") >= 0)
                                                        & (F.col("days_to_readmission") <= READMIT_DAYS), F.lit(False)))
                  .select("encounter_key", "is_planned_visit", "days_to_readmission", "readmit_30d"))
    e = e.join(acute, "encounter_key", "left") \
         .withColumn("is_planned_visit", F.coalesce("is_planned_visit", F.lit(False))) \
         .withColumn("is_index_stay", F.col("is_acute") & ~F.col("is_planned_visit"))
    e = e.withColumn("label_observable", F.col("is_index_stay")
                     & (F.col("end_utc") + F.expr(f"INTERVAL {READMIT_DAYS} DAYS") <= data_end))
    dp = dim_patient.select("patient_sk", "patient_key", "valid_from", "valid_to", "age_band")
    e = e.alias("e").join(dp.alias("d"), (F.col("e.patient_key") == F.col("d.patient_key"))
                          & (F.to_date("e.start_utc").between(F.col("d.valid_from"), F.col("d.valid_to"))), "left")
    return e.select(
        "e.encounter_key", "e.patient_key", "d.patient_sk", F.col("d.age_band").alias("age_band_at_visit"),
        "e.facility_id", "e.encounter_class", "e.type_code", "e.type_display", "e.reason_code", "e.reason_display",
        date_key(F.col("e.start_utc")).alias("start_date_key"), date_key(F.col("e.end_utc")).alias("end_date_key"),
        "e.start_utc", "e.end_utc",
        F.round((F.col("e.end_utc").cast("long") - F.col("e.start_utc").cast("long")) / 3600.0, 2).alias("length_of_stay_hours"),
        "e.is_acute", "e.is_planned_visit", "e.is_index_stay", "readmit_30d",
        F.round("days_to_readmission", 2).alias("days_to_readmission"), "label_observable")
