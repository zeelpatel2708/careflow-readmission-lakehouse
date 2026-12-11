# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Ingest new files from Azure (file manifest)
# MAGIC Lists the Azure `landing` container, compares it with `careflow_ops.file_manifest`, and copies only
# MAGIC **new or changed** files (new path, or same path with a new etag) into the landing volume.
# MAGIC Bronze then reads the volume with Auto Loader.
# MAGIC
# MAGIC Why a manifest: Free Edition cannot mount Azure storage, so files are pulled with the Azure SDK.
# MAGIC The manifest makes every run **idempotent**: running it twice copies nothing the second time.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import os
from concurrent.futures import ThreadPoolExecutor

started = datetime.now(timezone.utc)
run_id = new_run_id("ingest")
landing = blob_service().get_container_client(LANDING_CONTAINER)

blobs = [b for b in landing.list_blobs(include=["metadata"])
         if not b.name.startswith("_bulk/") and b.name.split("/")[0] in SOURCES
         and (b.metadata or {}).get("hdi_isfolder") != "true"]   # skip folder entries (ADLS Gen2)
seen = {(r.blob_path, r.etag) for r in spark.table(f"{OPS}.file_manifest").select("blob_path", "etag").collect()}
new = [b for b in blobs if (b.name, b.etag) not in seen]
print(f"{len(blobs):,} files in Azure, {len(new):,} new or changed")

def copy(b):
    target = os.path.join(VOLUME_LANDING, b.name)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    data = landing.download_blob(b.name).readall()
    with open(target, "wb") as f:
        f.write(data)
    return (b.name, b.name.split("/")[0], b.etag, b.size, b.last_modified, datetime.now(timezone.utc), run_id)

with ThreadPoolExecutor(max_workers=16) as pool:
    rows = list(pool.map(copy, new))

if rows:
    schema = ("blob_path string, source string, etag string, size_bytes long, last_modified timestamp, "
              "copied_at timestamp, run_id string")
    spark.createDataFrame(rows, schema).write.mode("append").saveAsTable(f"{OPS}.file_manifest")

log_run(run_id, "ingest", started, "success", files_found=len(blobs), files_processed=len(rows),
        notes=f"{sum(r[3] for r in rows) / 1e6:,.1f} MB copied")
