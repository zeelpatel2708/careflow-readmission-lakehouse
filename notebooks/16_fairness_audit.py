# Databricks notebook source
# MAGIC %md
# MAGIC # 16 · Fairness audit
# MAGIC Does the readmission model work **equally well** for patients from poorer and richer neighbourhoods,
# MAGIC older and younger patients, women and men, and each province?
# MAGIC
# MAGIC **Real data used:** Statistics Canada's *Canadian Index of Multiple Deprivation 2021* (CIMD), with
# MAGIC quintiles for every dissemination area (DA). Synthetic patients have no real address, so each patient
# MAGIC is given a random real DA inside their hospital's census division (Calgary 4806, Toronto 3520,
# MAGIC Halifax 1209). Deprivation is therefore realistically distributed, but **not causally linked** to the
# MAGIC synthetic outcomes; the audit shows the method a hospital would run on real addresses.
# MAGIC Only quintiles reach Gold (never the DA code), so the area cannot be used to re-identify anyone.
# MAGIC
# MAGIC **What is checked on 2026 test stays, per group:**
# MAGIC * `auc`: does the model rank risk equally well?
# MAGIC * `calibration_gap`: predicted minus actual rate (over- or under-estimates the group?)
# MAGIC * `share_of_readmissions_called`: share of the group's readmissions that make the weekly call list
# MAGIC   (**equal opportunity**). `equal_opportunity_ratio` below 0.8 is flagged (the "four-fifths" rule of thumb).
# MAGIC
# MAGIC Before running: upload the CIMD CSV to the volume `careflow_ops.reference` as `cimd_2021.csv`.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./12_ml_lib

# COMMAND ----------

import unicodedata

spark.sql(f"CREATE VOLUME IF NOT EXISTS {OPS}.reference")
path = f"/Volumes/{CATALOG}/careflow_ops/reference/cimd_2021.csv"
raw = spark.read.option("header", True).option("inferSchema", False).csv(path)


def plain(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()

cols = {c: plain(c) for c in raw.columns}
print("Columns found:", list(raw.columns))
id_col = next(c for c, p in cols.items() if any(k in p for k in ("dauid", "prcdda", "pridda", "id_ad", "adidu", "dissemination"))
              or p.strip() in ("da", "ad"))
dims = {"residential_instability_q": ("instab",), "economic_dependency_q": ("econom", "depend"),
        "ethnocultural_composition_q": ("ethno",), "situational_vulnerability_q": ("situation",)}
qcols = {}
for name, keys in dims.items():
    qcols[name] = next(c for c, p in cols.items() if "quintile" in p and any(k in p for k in keys))
print("DA id column:", id_col, "| quintile columns:", qcols)

cimd = raw.select(F.regexp_replace(F.col(id_col), r"\D", "").alias("dauid"),
                  *[F.expr(f"try_cast(`{src}` AS INT)").alias(dst) for dst, src in qcols.items()]) \
          .filter(F.length("dauid") == 8)
print(f"{cimd.count():,} dissemination areas loaded")
display(cimd.groupBy(F.substring("dauid", 1, 4).alias("census_division")).count()
            .filter(F.col("census_division").isin("4806", "3520", "1209")))

# COMMAND ----------

# MAGIC %md ## Give each patient a real area (quintiles only are kept)

# COMMAND ----------

home = (spark.table(f"{GOLD}.fact_encounter").groupBy("patient_key")
        .agg(F.mode("facility_id").alias("facility_id")))
dep = assign_deprivation(home, cimd, {"CAL01": "4806", "TOR01": "3520", "HAL01": "1209"})
dep = dep.select("patient_key", "facility_id", *dims.keys())
dep.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.patient_area_deprivation")
display(spark.table(f"{GOLD}.patient_area_deprivation").groupBy("situational_vulnerability_q").count()
        .orderBy("situational_vulnerability_q"))

# COMMAND ----------

# MAGIC %md ## Audit the model on 2026 test stays

# COMMAND ----------

test = (spark.table(f"{GOLD}.readmission_predictions").filter("split = 'test' AND label_observable")
        .join(spark.table(f"{GOLD}.patient_360_features").select("encounter_key", "age_band_at_visit", "gender"), "encounter_key")
        .join(spark.table(f"{GOLD}.patient_area_deprivation").drop("facility_id"), "patient_key", "left")
        .toPandas())
test["readmit_30d"] = test["readmit_30d"].astype(int)
test["province"] = test["facility_id"].map({"CAL01": "AB", "TOR01": "ON", "HAL01": "NS"})
test["deprivation_quintile"] = test["situational_vulnerability_q"].map(
    lambda q: f"Q{int(q)}" + (" (least deprived)" if q == 1 else " (most deprived)" if q == 5 else "") if pd.notna(q) else "unknown")

audits = []
for group in ["deprivation_quintile", "economic_dependency_q", "age_band_at_visit", "gender", "province"]:
    t = fairness_table(test, group, "risk", "readmit_30d", calls_per_week=20).rename(columns={group: "group"})
    t.insert(0, "dimension", group)
    t["group"] = t["group"].astype(str)
    audits.append(t)
audit = pd.concat(audits, ignore_index=True)
audit["flag"] = np.where(audit["equal_opportunity_ratio"] < 0.8, "review", "ok")
spark.createDataFrame(audit).write.mode("overwrite").option("overwriteSchema", "true") \
     .saveAsTable(f"{CATALOG}.careflow_ml.fairness_audit")
display(audit)

# COMMAND ----------

# MAGIC %md ## Summary

# COMMAND ----------

dq = audit[audit.dimension == "deprivation_quintile"]
print(f"Across deprivation quintiles: AUC {dq.auc.min():.3f}-{dq.auc.max():.3f}, "
      f"calibration gap {dq.calibration_gap.min():+.3f} to {dq.calibration_gap.max():+.3f}, "
      f"lowest equal-opportunity ratio {dq.equal_opportunity_ratio.min():.2f}.")
flagged = audit[audit.flag == "review"]
print("Groups flagged for review (equal-opportunity ratio < 0.8):",
      "none" if flagged.empty else ", ".join(f"{r.dimension}={r.group}" for r in flagged.itertuples()))
log_run(new_run_id("fairness"), "fairness_audit", datetime.now(timezone.utc), "success", rows_written=len(test),
        notes=f"flagged={len(flagged)} min_eo_ratio_deprivation={dq.equal_opportunity_ratio.min():.2f}")
