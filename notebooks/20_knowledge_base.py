# Databricks notebook source
# MAGIC %md
# MAGIC # 20 · Knowledge base for the call assistant
# MAGIC Loads the care guides from the volume `careflow_ops.reference/knowledge_base`, splits them into one chunk per
# MAGIC section, and embeds each chunk with a **Databricks-hosted embedding model** when the workspace offers one
# MAGIC (TF-IDF otherwise). Also picks the chat model the assistant will use.
# MAGIC
# MAGIC Upload the guides first, from the project folder on your computer:
# MAGIC `databricks fs cp -r knowledge_base dbfs:/Volumes/workspace/careflow_ops/reference/knowledge_base --overwrite`
# MAGIC
# MAGIC Outputs: `careflow_gold.kb_chunks` and `careflow_ops.assistant_config`.

# COMMAND ----------

# MAGIC %pip install -q -U databricks-sdk openai

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %run ./19_assistant_lib

# COMMAND ----------

import os

import pandas as pd
from databricks.sdk import WorkspaceClient

started = datetime.now(timezone.utc)
KB_DIR = f"/Volumes/{CATALOG}/careflow_ops/reference/knowledge_base"
texts = {f: open(os.path.join(KB_DIR, f), encoding="utf-8").read() for f in sorted(os.listdir(KB_DIR)) if f.endswith(".md")}
chunks = chunk_guides(texts)
print(f"{len(texts)} files -> {len({c['guide_id'] for c in chunks})} guides, {len(chunks)} chunks")

w = WorkspaceClient()
ready = []
for e in w.serving_endpoints.list():
    state = str(getattr(getattr(e, "state", None), "ready", "")).upper()
    if "NOT_READY" not in state:
        ready.append(e.name)
print("Model endpoints in this workspace:", ready)
CHAT_ENDPOINT, EMBED_ENDPOINT = pick_endpoints(ready)
# To force a model, set it here, e.g. CHAT_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
print("Chat model:", CHAT_ENDPOINT, "| Embedding model:", EMBED_ENDPOINT)

# COMMAND ----------

# MAGIC %md ## Embed the chunks (or fall back to TF-IDF)

# COMMAND ----------

client = w.serving_endpoints.get_open_ai_client()


@with_retry
def embed_batch(batch):
    return [d.embedding for d in client.embeddings.create(model=EMBED_ENDPOINT, input=batch).data]


def embed(batch):
    import time
    out = []
    for i in range(0, len(batch), 8):          # small batches with a pause: Free Edition rate limits
        out += embed_batch(batch[i:i + 8])
        time.sleep(1)
    return out


vectors, method = None, "tfidf"
if EMBED_ENDPOINT:
    try:
        vectors = embed([search_text(c) for c in chunks])
        method = "embeddings"
        print(f"Embedded {len(vectors)} chunks, {len(vectors[0])} dimensions")
    except Exception as e:
        print("Embedding model failed, using TF-IDF instead:", type(e).__name__, str(e)[:200])

rows = [{**c, "embedding": (vectors[i] if vectors else None)} for i, c in enumerate(chunks)]
(spark.createDataFrame(pd.DataFrame(rows),
     "chunk_id string, guide_id string, guide_title string, heading string, text string, keywords string, "
     "source string, source_url string, embedding array<double>")
 .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.kb_chunks"))
spark.createDataFrame([(CHAT_ENDPOINT, EMBED_ENDPOINT if method == "embeddings" else None, method,
                        datetime.now(timezone.utc))],
                      "chat_endpoint string, embed_endpoint string, retrieval_method string, updated_at timestamp") \
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{OPS}.assistant_config")

# smoke test
index = EmbeddingIndex(chunks, vectors, embed) if method == "embeddings" else TfidfIndex(chunks)
for q in ["Heart failure; many medications", "Essential hypertension", "Acute infective cystitis", "Social isolation"]:
    print(f"{q:35s} -> {[c['guide_id'] for c in retrieve(index, q, k=3)]}")
log_run(new_run_id("kb"), "knowledge_base", started, "success", rows_written=len(chunks),
        notes=f"method={method} chat={CHAT_ENDPOINT} embed={EMBED_ENDPOINT}")
