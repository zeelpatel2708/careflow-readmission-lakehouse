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
    DEMO_CONTAINER        demo     (public snapshot written by Databricks notebook 18; optional)

Routes:
    timer  hospital_feed   every 5 minutes, sends the records that are due
    GET    /api/status     replay progress (function key required)
    GET    /api/live       public, read-only: feed heartbeat + de-identified pipeline snapshot for the demo page.
                           CORS is set on the Function App (portal: API > CORS), not in code.
"""
import gzip
import json
import logging
import os
from datetime import datetime, timedelta, timezone

import azure.functions as func
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

from replay_core import ReplayState, due_records, iso_z, parse_iso, render_files, replay_anchor, shift_record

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

    pool_start, pool_end = replay_anchor(pool), max(parse_iso(r["arrival"]) for r in pool[-50:])
    if state.finished:                                   # state file from before looping existed
        state.start_next_cycle(pool_start, pool_end)

    due = due_records(pool, state, now)
    shifted = [shift_record(r, state.shift_days, state.cycle) for r in due]
    files = render_files(shifted, now)
    for path, body in files.items():
        landing.upload_blob(path, body, overwrite=True)

    state.last_virtual = state.virtual_now(now).isoformat().replace("+00:00", "Z")
    state.records_sent += len(due)
    state.files_written += len(files)
    if state.virtual_now(now) > pool_end:               # this cycle is fully sent: loop with new IDs
        state.start_next_cycle(pool_start, pool_end)
        logging.info("Replay cycle %d starts, shift now %d days", state.cycle, state.shift_days)
    replay.upload_blob(STATE_BLOB, state.to_json().encode(), overwrite=True)
    result = {"status": "ok", "cycle": state.cycle, "records": len(due), "files": len(files),
              "total_sent": state.records_sent}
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


_live_cache: dict = {"at": None, "body": None}


def feed_heartbeat(state: ReplayState) -> dict:
    """Wall-clock time of the last tick = replay time reached + the day shift."""
    last_tick = parse_iso(state.last_virtual) + timedelta(days=state.shift_days)
    return {"last_tick": iso_z(last_tick), "records_sent": state.records_sent, "files_written": state.files_written,
            "replay_started": state.started_at, "replay_cycle": state.cycle, "replay_finished": False}


@app.route(route="live", auth_level=func.AuthLevel.ANONYMOUS, methods=["GET"])
def live(req: func.HttpRequest) -> func.HttpResponse:
    """Public and read-only. Cached for 30 seconds so a busy page costs at most 2 blob reads a minute."""
    now = datetime.now(timezone.utc)
    if _live_cache["body"] is None or (now - _live_cache["at"]).total_seconds() > 30:
        svc = BlobServiceClient(os.environ["STORAGE_ACCOUNT_URL"], credential=DefaultAzureCredential())
        replay = svc.get_container_client(os.environ.get("REPLAY_CONTAINER", "replay"))
        demo = svc.get_container_client(os.environ.get("DEMO_CONTAINER", "demo"))
        try:
            feed = feed_heartbeat(ReplayState.from_json(replay.download_blob(STATE_BLOB).readall().decode()))
        except ResourceNotFoundError:
            feed = {"last_tick": None, "status": "not started"}
        try:
            snapshot = json.loads(demo.download_blob("live/snapshot.json").readall())
        except ResourceNotFoundError:
            snapshot = None
        _live_cache.update(at=now, body=json.dumps({"served_at": iso_z(now), "feed": feed, "snapshot": snapshot}))
    return func.HttpResponse(_live_cache["body"], mimetype="application/json",
                             headers={"Cache-Control": "public, max-age=30"})
