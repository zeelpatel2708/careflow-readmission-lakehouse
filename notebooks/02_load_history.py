# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · One-time history backfill
# MAGIC The hospital sent its history (Jan 2024 – Oct 2026) as one bulk export:
# MAGIC `landing/_bulk/careflow_history_landing.zip`. This notebook unpacks it **inside Azure**, into the
# MAGIC same folders the live feed uses, so from then on history and live files are handled the same way.
# MAGIC Re-running is safe: files already in Azure are skipped.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor

started = datetime.now(timezone.utc)
run_id = new_run_id("load_history")
landing = blob_service().get_container_client(LANDING_CONTAINER)

archive = landing.download_blob("_bulk/careflow_history_landing.zip").readall()
zf = zipfile.ZipFile(io.BytesIO(archive))
members = [m for m in zf.infolist() if not m.is_dir()]
existing = {b.name for b in landing.list_blobs(include=["metadata"])
            if not b.name.startswith("_bulk/") and (b.metadata or {}).get("hdi_isfolder") != "true"}
todo = [m for m in members if m.filename.lstrip("./") not in existing]
print(f"{len(members):,} files in archive, {len(existing):,} already in Azure, {len(todo):,} to upload")

def upload(m):
    landing.upload_blob(m.filename.lstrip("./"), zf.read(m), overwrite=True)
    return m.file_size

with ThreadPoolExecutor(max_workers=16) as pool:
    total_bytes = sum(pool.map(upload, todo))

log_run(run_id, "load_history", started, "success", files_found=len(members), files_processed=len(todo),
        notes=f"{total_bytes / 1e6:,.0f} MB unpacked into landing")
