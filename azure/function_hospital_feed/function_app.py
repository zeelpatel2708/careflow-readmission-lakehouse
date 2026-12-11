"""
CareFlow hospital feed: an Azure Function that plays the part of the hospital's interface engine.

Every 5 minutes it reads the replay pool from the `replay` container, picks the records that
are now due, shifts their timestamps to today, and drops micro-batch files into the `landing`
container in the same folder layout as the history feeds.

Security: the Function signs in with its **managed identity** (no keys or passwords in code or
settings). The identity needs the role "Storage Blob Data Contributor" on the storage account.

App settings:
    STORAGE_ACCOUNT_URL   https://<account>.blob.core.windows.net
    REPLAY_CONTAINER      replay   (holds replay_pool.ndjson.gz and _state.json)
    LANDING_CONTAINER     landing
"""
import gzip
import json
import logging
import os
from datetime import datetime, timezone

import azure.functions as func
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

from replay_core import ReplayState, due_records, parse_iso, render_files, replay_anchor, shift_record

app = func.FunctionApp()

POOL_BLOB = "replay_pool.ndjson.gz"
STATE_BLOB = "_state.json"
_pool_cache: list[dict] | None = None


def _clients():
    svc = BlobServiceClient(os.environ["STORAGE_ACCOUNT_URL"], credential=DefaultAzureCredential())
    return (svc.get_container_client(os.environ.get("REPLAY_CONTAINER", "replay")),
            svc.get_container_client(os.environ.get("LANDING_CONTAINER", "landing")))


def _load_pool(replay) -> list[dict]:
    global _pool_cache
    if _pool_cache is None:  # kept in memory between warm runs
        raw = replay.download_blob(POOL_BLOB).readall()
        _pool_cache = [json.loads(line) for line in gzip.decompress(raw).decode().splitlines() if line]
        logging.info("Loaded replay pool: %d records", len(_pool_cache))
    return _pool_cache


def run_tick(now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    replay, landing = _clients()
    pool = _load_pool(replay)
    try:
        state = ReplayState.from_json(replay.download_blob(STATE_BLOB).readall().decode())
    except ResourceNotFoundError:
        state = ReplayState.new(now, replay_anchor(pool), parse_iso(pool[0]["arrival"]))
        logging.info("Starting new replay, shifting timestamps by %d days", state.shift_days)

    if state.finished:
        return {"status": "finished", "records": 0}

    due = due_records(pool, state, now)
    shifted = [shift_record(r, state.shift_days) for r in due]
    files = render_files(shifted, now)
    for path, body in files.items():
        landing.upload_blob(path, body, overwrite=True)

    state.last_virtual = state.virtual_now(now).isoformat().replace("+00:00", "Z")
    state.records_sent += len(due)
    state.files_written += len(files)
    state.finished = parse_iso(state.last_virtual) >= parse_iso(pool[-1]["arrival"])
    replay.upload_blob(STATE_BLOB, state.to_json().encode(), overwrite=True)
    result = {"status": "ok", "records": len(due), "files": len(files), "total_sent": state.records_sent}
    logging.info("Hospital feed tick: %s", result)
    return result


@app.timer_trigger(schedule="0 */5 * * * *", arg_name="timer", run_on_startup=False)
def hospital_feed(timer: func.TimerRequest) -> None:
    run_tick()


@app.route(route="status", auth_level=func.AuthLevel.FUNCTION, methods=["GET"])
def status(req: func.HttpRequest) -> func.HttpResponse:
    """Shows replay progress (records sent, files written)."""
    replay, _ = _clients()
    try:
        body = replay.download_blob(STATE_BLOB).readall().decode()
    except ResourceNotFoundError:
        body = json.dumps({"status": "not started"})
    return func.HttpResponse(body, mimetype="application/json")
