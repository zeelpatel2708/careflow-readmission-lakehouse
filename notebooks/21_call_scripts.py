# Databricks notebook source
# MAGIC %md
# MAGIC # 21 · Draft a call script for every patient on this week's list
# MAGIC For each patient on `careflow_gold.call_queue`, the assistant:
# MAGIC 1. builds a **de-identified profile**: hospital, stay type, age band, active conditions, the model's top reasons
# MAGIC    (no names, MRNs, keys or notes are ever sent to the model; injection-like text is dropped),
# MAGIC 2. **retrieves** the matching care-guide sections (plus the 911 section, always),
# MAGIC 3. asks the **Databricks-hosted chat model** for a short script that cites its sources as [S1], [S2] …,
# MAGIC 4. runs the **guardrails**; a failing draft gets one rewrite, then a safe template replaces it.
# MAGIC
# MAGIC Output: `careflow_gold.call_scripts`, shown in the care coordinator app. Run after 17 (and 20 once).

# COMMAND ----------

# MAGIC %pip install -q -U databricks-sdk openai

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./19_assistant_lib

# COMMAND ----------

import pandas as pd
from databricks.sdk import WorkspaceClient
from pyspark.sql import functions as F

started = datetime.now(timezone.utc)
APP_SERVICE_PRINCIPAL = "de6fae77-7b2b-4925-a87e-9946f80c7c9b"     # the app's identity (not a secret)
HOSPITAL = {"CAL01": "Bow River General Hospital", "TOR01": "Lakeshore Regional Hospital",
            "HAL01": "Harbourview Health Centre"}

cfg = spark.table(f"{OPS}.assistant_config").collect()[0]
kb = spark.table(f"{GOLD}.kb_chunks").toPandas()
chunks = kb.drop(columns=["embedding"]).fillna("").to_dict("records")
w = WorkspaceClient()
client = w.serving_endpoints.get_open_ai_client()


@with_retry
def embed(batch):
    return [d.embedding for d in client.embeddings.create(model=cfg.embed_endpoint, input=batch).data]


if cfg.retrieval_method == "embeddings":
    index = EmbeddingIndex(chunks, list(kb["embedding"]), embed)
else:
    index = TfidfIndex(chunks)


@with_retry
def chat(messages):
    r = client.chat.completions.create(model=cfg.chat_endpoint, messages=messages, max_tokens=700, temperature=0.2)
    return r.choices[0].message.content


chat_fn = chat if cfg.chat_endpoint else None
print(f"Retrieval: {index.method} | chat model: {cfg.chat_endpoint or 'none (safe template only)'}")

# COMMAND ----------

# MAGIC %md ## Build de-identified profiles

# COMMAND ----------

queue = spark.table(f"{GOLD}.call_queue").filter("on_call_list")
conditions = (spark.table(f"{GOLD}.fact_diagnosis")
              .filter(F.col("abatement_date").isNull())
              .groupBy("patient_key")
              .agg(F.sort_array(F.collect_set("description")).alias("conditions")))
pdf = queue.join(conditions, "patient_key", "left").orderBy("priority").toPandas()

# Reuse scripts already drafted for the same discharge (the job runs every 2 hours; only new patients need the model)
try:
    existing = spark.table(f"{GOLD}.call_scripts").filter("guardrail_status = 'passed'").toPandas()
except Exception:
    existing = pd.DataFrame(columns=["encounter_key"])
reuse = existing[existing["encounter_key"].isin(pdf["encounter_key"])]
print(f"{len(pdf)} patients on this week's call list: {len(reuse)} scripts reused, "
      f"{len(pdf) - len(reuse)} to draft")

# COMMAND ----------

# MAGIC %md ## Draft, check, save

# COMMAND ----------

rows, dropped_total = [], 0
for r in pdf[~pdf["encounter_key"].isin(reuse["encounter_key"])].itertuples():
    conds, dropped = clean_items(list(r.conditions) if r.conditions is not None else [])
    reasons, dropped2 = clean_items((r.top_reasons or "").split("; "), max_items=3)
    dropped_total += len(dropped) + len(dropped2)
    profile = {"hospital": HOSPITAL.get(r.facility_id, r.facility_id), "stay": r.encounter_class,
               "age_band": r.age_band_at_visit, "days_since_discharge": round(float(r.days_since_discharge)),
               "conditions": conds, "reasons": reasons}
    hits = retrieve(index, build_query(conds, reasons), k=4)
    out = draft_script(profile, hits, chat_fn)
    rows.append({"encounter_key": r.encounter_key, "patient_key": r.patient_key, "priority": int(r.priority),
                 "script": out["script"], "guardrail_status": out["status"], "model_attempts": out["attempts"],
                 "guardrail_notes": " | ".join(out["failures"]),
                 "sources": json.dumps([{"n": i + 1, "title": c["guide_title"], "section": c["heading"],
                                         "source": c["source"], "url": c["source_url"]} for i, c in enumerate(hits)]),
                 "topics": ", ".join(conds + reasons), "retrieval_method": index.method,
                 "chat_endpoint": cfg.chat_endpoint or "", "generated_at": datetime.now(timezone.utc)})
    print(f"#{r.priority:>2} {out['status']:18s} attempts={out['attempts']} {out['failures'][:1]}")

new = pd.DataFrame(rows)
res = pd.concat([reuse.assign(priority=reuse["encounter_key"].map(dict(zip(pdf["encounter_key"], pdf["priority"])))),
                 new], ignore_index=True) if len(reuse) else new
if len(res):
    res["priority"] = res["priority"].astype(int)
    res["model_attempts"] = res["model_attempts"].astype(int)
    res["generated_at"] = pd.to_datetime(res["generated_at"], utc=True)
(spark.createDataFrame(res, "encounter_key string, patient_key string, priority int, script string, "
                       "guardrail_status string, model_attempts int, guardrail_notes string, sources string, "
                       "topics string, retrieval_method string, chat_endpoint string, generated_at timestamp")
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.call_scripts"))

summary = new["guardrail_status"].value_counts().to_dict() if len(new) else {}
print(f"\nScripts: {len(res)} ({len(reuse)} reused, {len(new)} new) | new ones passed on model draft: {summary.get('passed', 0)} | "
      f"safe template used: {summary.get('fallback_template', 0)} | blocked: {summary.get('blocked', 0)} | "
      f"injection-like items removed: {dropped_total}")
if len(res):
    first = res.sort_values("priority").iloc[0]
    print("\nExample (priority 1):\n" + first["script"])

# tables rebuilt by the scheduled job keep the app's access
for t in ("call_scripts", "call_queue", "clinical_patient_directory"):
    spark.sql(f"GRANT SELECT ON TABLE {GOLD}.{t} TO `{APP_SERVICE_PRINCIPAL}`")
log_run(new_run_id("scripts"), "call_scripts", started, "success", rows_written=len(new),
        notes=f"passed={summary.get('passed', 0)} fallback={summary.get('fallback_template', 0)} "
              f"blocked={summary.get('blocked', 0)} model={cfg.chat_endpoint}")
