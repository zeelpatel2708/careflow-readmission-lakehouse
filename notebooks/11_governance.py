# Databricks notebook source
# MAGIC %md
# MAGIC # 11 · Governance: who can see what
# MAGIC Gold is de-identified, but care coordinators still need to know **who** to call. That lookup lives in one
# MAGIC tightly controlled table, `careflow_gold.clinical_patient_directory`, protected with Unity Catalog:
# MAGIC
# MAGIC * **Row filter**: you only see patients from the provinces you are entitled to.
# MAGIC * **Column masks**: names, health card and phone-level details are masked unless your role is `clinician`.
# MAGIC * Entitlements are **data**, in `careflow_ops.access_entitlements`, so access is granted by inserting a
# MAGIC   row, not by editing code. (In production this table would be managed from Entra ID groups.)
# MAGIC
# MAGIC Run it, look at the result, then change your role to `clinician` in the last cell and run that cell again.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./08_gold_lib

# COMMAND ----------

SALT = dbutils.secrets.get(SECRET_SCOPE, "hash-salt")
me = spark.sql("SELECT current_user() AS u").collect()[0].u

spark.sql(f"""CREATE TABLE IF NOT EXISTS {OPS}.access_entitlements (
  user_email STRING, province STRING, role STRING) COMMENT 'Who may see which provinces, and as what role'""")
if spark.table(f"{OPS}.access_entitlements").filter(F.col("user_email") == me).count() == 0:
    spark.sql(f"INSERT INTO {OPS}.access_entitlements VALUES ('{me}', 'ON', 'analyst')")
display(spark.table(f"{OPS}.access_entitlements"))

# COMMAND ----------

# the identifiable lookup: Gold key -> who the person is
directory = (spark.table(f"{SILVER}.silver_patient")
             .select(pseudo_key("patient_id", SALT).alias("patient_key"), "province", "mrn", "health_card",
                     "given_name", "family_name", "birth_date", "postal_code", "city"))
directory.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.clinical_patient_directory")

# COMMAND ----------

# MAGIC %md ## Row filter and column masks

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {OPS}.rf_province(p STRING)
RETURNS BOOLEAN
COMMENT 'Row filter: only provinces the current user is entitled to'
RETURN EXISTS (SELECT 1 FROM {OPS}.access_entitlements a
               WHERE a.user_email = current_user() AND (a.province = p OR a.province = '*'))
""")
spark.sql(f"""
CREATE OR REPLACE FUNCTION {OPS}.mask_identifier(v STRING)
RETURNS STRING
COMMENT 'Column mask: clear text for clinicians, masked for everyone else'
RETURN CASE WHEN EXISTS (SELECT 1 FROM {OPS}.access_entitlements a
                         WHERE a.user_email = current_user() AND a.role = 'clinician') THEN v
            ELSE concat(left(v, 1), '****') END
""")

governed = True
try:
    t = f"{GOLD}.clinical_patient_directory"
    spark.sql(f"ALTER TABLE {t} SET ROW FILTER {OPS}.rf_province ON (province)")
    for col in ("mrn", "health_card", "given_name", "family_name", "postal_code"):
        spark.sql(f"ALTER TABLE {t} ALTER COLUMN {col} SET MASK {OPS}.mask_identifier")
    print("Row filter and column masks applied to the table.")
except Exception as e:  # fallback where table-level filters are not available
    governed = False
    print("Table-level filters not available here, using a secure view instead:", str(e)[:200])
    spark.sql(f"""CREATE OR REPLACE VIEW {GOLD}.clinical_patient_directory_v AS
      SELECT patient_key, province, {OPS}.mask_identifier(mrn) AS mrn, {OPS}.mask_identifier(health_card) AS health_card,
             {OPS}.mask_identifier(given_name) AS given_name, {OPS}.mask_identifier(family_name) AS family_name,
             birth_date, {OPS}.mask_identifier(postal_code) AS postal_code, city
      FROM {GOLD}.clinical_patient_directory WHERE {OPS}.rf_province(province)""")

# COMMAND ----------

# MAGIC %md ## What do I see right now?

# COMMAND ----------

src = f"{GOLD}.clinical_patient_directory" + ("" if governed else "_v")
display(spark.sql(f"SELECT province, COUNT(*) AS patients_visible FROM {src} GROUP BY province"))
display(spark.sql(f"SELECT * FROM {src} LIMIT 5"))

# COMMAND ----------

# MAGIC %md ## Try it: become a clinician with access to all provinces, then re-run the cell above

# COMMAND ----------

spark.sql(f"UPDATE {OPS}.access_entitlements SET role = 'clinician', province = '*' WHERE user_email = current_user()")
display(spark.sql(f"SELECT province, COUNT(*) AS patients_visible FROM {src} GROUP BY province"))
display(spark.sql(f"SELECT * FROM {src} LIMIT 5"))
# put it back to the safe default afterwards:
spark.sql(f"UPDATE {OPS}.access_entitlements SET role = 'analyst', province = 'ON' WHERE user_email = current_user()")
