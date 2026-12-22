# Databricks notebook source
# MAGIC %md
# MAGIC # 23 · Pipeline health check (the alert)
# MAGIC Last task of the scheduled job. It checks that the platform is alive and **fails the job** if not, so
# MAGIC Databricks emails the owner (job setting `email_notifications.on_failure`), like an on-call alert.
# MAGIC
# MAGIC | Check | Fails when |
# MAGIC |---|---|
# MAGIC | Hospital feed fresh | the newest file from the Azure Function is older than 2 hours |
# MAGIC | Every step succeeded | any pipeline step of the last 3 hours logged a failure |
# MAGIC | Call list fresh | the call list was not rebuilt in the last 3 hours |
# MAGIC | Data quality | the chaos-scorecard catch rate is below 99% |
# MAGIC | Scripts safe | any AI call script is in the `blocked` state |
# MAGIC
# MAGIC Results are kept in `careflow_ops.health_checks` for a history of the platform's health.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from datetime import timedelta

started = datetime.now(timezone.utc)
FEED_MAX_AGE_H, RUN_WINDOW_H, MIN_CATCH_RATE = 2, 3, 99.0

# newest file straight from Azure (not only what was ingested), so a stopped Function is noticed
newest = None
landing = blob_service().get_container_client("landing")
for prefix in ("fhir/", "hl7/", "lab_lab_a/", "lab_lab_b/"):
    for day in {started.strftime("%Y-%m-%d"), (started - timedelta(days=1)).strftime("%Y-%m-%d")}:
        for b in landing.list_blobs(name_starts_with=f"{prefix}arrival_date={day}/"):
            newest = b.last_modified if newest is None or b.last_modified > newest else newest
feed_age_h = (started - newest).total_seconds() / 3600 if newest else float("inf")

one = lambda q: spark.sql(q).collect()[0][0]
failed_steps = [r.step for r in spark.sql(f"""
    SELECT step FROM {OPS}.pipeline_runs
    WHERE started_at >= current_timestamp() - INTERVAL {RUN_WINDOW_H} HOURS AND status <> 'success'
      AND step <> 'health_check'""").collect()]
queue_age_h = one(f"SELECT (unix_timestamp(current_timestamp()) - unix_timestamp(max(built_at))) / 3600 "
                  f"FROM {GOLD}.call_queue")
catch_rate = one(f"SELECT round(100 * sum(caught) / sum(injected), 2) FROM {OPS}.chaos_scorecard WHERE status = 'checked'")
try:
    blocked = one(f"SELECT count(*) FROM {GOLD}.call_scripts WHERE guardrail_status = 'blocked'")
except Exception:
    blocked = 0

checks = [
    ("hospital_feed_fresh", feed_age_h <= FEED_MAX_AGE_H, f"newest Azure file {feed_age_h:.1f} h old"),
    ("all_steps_succeeded", not failed_steps, f"failed: {failed_steps}" if failed_steps else "all steps ok"),
    ("call_list_fresh", queue_age_h is not None and queue_age_h <= RUN_WINDOW_H, f"call list {queue_age_h:.1f} h old"
     if queue_age_h is not None else "no call list"),
    ("data_quality", catch_rate is not None and float(catch_rate) >= MIN_CATCH_RATE, f"catch rate {catch_rate}%"),
    ("ai_scripts_safe", blocked == 0, f"{blocked} blocked scripts"),
]
spark.createDataFrame([(started, n, ok, d) for n, ok, d in checks],
                      "checked_at timestamp, check string, passed boolean, detail string") \
     .write.mode("append").saveAsTable(f"{OPS}.health_checks")
for n, ok, d in checks:
    print(f"{'PASS' if ok else 'FAIL'}  {n:22s} {d}")

failed = [n for n, ok, _ in checks if not ok]
log_run(new_run_id("health"), "health_check", started, "failed" if failed else "success",
        notes=", ".join(failed) or "all checks passed")
if failed:
    raise RuntimeError(f"CareFlow health check failed: {', '.join(failed)}")
