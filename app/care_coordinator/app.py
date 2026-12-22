"""CareFlow care coordinator: this week's call list, patient detail with reasons, call logging, live pipeline status."""
from datetime import timedelta

import json
import re

import pandas as pd
import streamlit as st

import db

st.set_page_config(page_title="CareFlow · Care coordinator", page_icon="🩺", layout="wide")

HOSPITALS = {"CAL01": ("Bow River General Hospital", "America/Edmonton"),
             "TOR01": ("Lakeshore Regional Hospital", "America/Toronto"),
             "HAL01": ("Harbourview Health Centre", "America/Halifax")}
OUTCOMES = ["Reached: no concerns", "Reached: follow-up needed", "No answer: try again",
            "Already back in hospital", "Declined call"]
FRESH_HOURS = 2          # the Azure feed writes every 5 minutes; older than this means something is wrong


# ---------- helpers ----------
def utc(ts):
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def ago(ts, now) -> str:
    if ts is None or pd.isna(ts):
        return "never"
    mins = int((utc(now) - utc(ts)).total_seconds() // 60)
    if mins < 60:
        return f"{mins} min ago"
    if mins < 48 * 60:
        return f"{mins // 60} h {mins % 60} min ago"
    return f"{mins // 1440} days ago"


def local(ts, facility: str) -> str:
    if ts is None or pd.isna(ts):
        return ""
    tz = HOSPITALS.get(facility, ("", "UTC"))[1]
    return utc(ts).tz_convert(tz).strftime("%a %d %b, %H:%M")


def patient_name(r) -> str:
    if pd.isna(r.get("family_name")) or not r.get("family_name"):
        return "(no access to name)"
    return f"{r['given_name']} {r['family_name']}"


def status(r, now) -> str:
    if r.get("already_readmitted"):
        return "Already back in hospital"
    if pd.notna(r.get("last_outcome")) and r.get("last_outcome"):
        return r["last_outcome"] if r["last_outcome"].startswith("No answer") else f"Done · {r['last_outcome']}"
    if pd.notna(r.get("call_by_utc")) and utc(now) > utc(r["call_by_utc"]):
        return "Overdue"
    return "To call"


@st.cache_data(ttl=300, show_spinner="Loading the call list…")
def load_list():
    return db.call_list()


@st.cache_data(ttl=120, show_spinner=False)
def load_status():
    return db.live_status()


def current_user() -> str:
    try:
        return st.context.headers.get("X-Forwarded-Email") or "unknown user"
    except Exception:
        return "unknown user"


STATUS_BADGE = {"passed": ("✅", "AI draft passed all safety checks"),
                "fallback_template": ("🛡️", "AI draft failed a safety check, so a safe template is shown"),
                "blocked": ("⛔", "Blocked by the safety checks")}


def show_script(encounter_key: str) -> None:
    sc = db.call_script(encounter_key)
    with st.expander("✨ AI call script (draft)", expanded=True):
        if sc.empty:
            st.caption("No script yet: run notebook 21 (call scripts) in Databricks.")
            return
        x = sc.iloc[0]
        icon, label = STATUS_BADGE.get(x["guardrail_status"], ("•", x["guardrail_status"]))
        st.markdown(f"{icon} **{label}** · model `{x['chat_endpoint'] or 'none'}` · retrieval {x['retrieval_method']}")
        st.markdown(re.sub(r"^#{1,3} +", "##### ", x["script"], flags=re.M))   # keep model headings small
        st.markdown("**Sources**")
        for s_ in json.loads(x["sources"] or "[]"):
            st.markdown(f"[S{s_['n']}] [{s_['title']}: {s_['section']}]({s_['url']}) · {s_['source']}")
        if x["guardrail_notes"]:
            st.caption(f"Safety checks caught on earlier drafts: {x['guardrail_notes']}")
        st.caption("A draft for the care coordinator to adapt, not medical advice. Built only from de-identified "
                   "facts (age band, stay type, conditions, model reasons); no names or IDs are sent to the model.")


# ---------- header ----------
st.title("🩺 CareFlow · Care coordinator")
st.caption("Patients discharged in the last 7 days, ranked by their calibrated risk of an unplanned readmission within "
           "30 days. **All patients are synthetic** (Synthea) at fictional hospitals; this is a portfolio demo, not a "
           "clinical tool.")

with st.sidebar:
    st.markdown(f"Signed in as **{current_user()}**")
    hosp = st.selectbox("Hospital", ["All hospitals"] + [f"{k} · {v[0]}" for k, v in HOSPITALS.items()])
    show_all = st.toggle("Show all recent discharges (not only the top 20)", value=False)
    if st.button("🔄 Refresh data", width="stretch"):
        st.cache_data.clear()
        st.rerun()

# ---------- live status ----------
s = load_status()
now = s["now_utc"]
feed_age_h = (utc(now) - utc(s["newest_file"])).total_seconds() / 3600 if pd.notna(s["newest_file"]) else 1e9
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Hospital feed (Azure)", "🟢 Live" if feed_age_h <= FRESH_HOURS else "🟠 Delayed",
          help="Time the newest file was written by the Azure Function, as of the last ingest run.")
c1.caption(f"Newest file {ago(s['newest_file'], now)}")
c2.metric("Files in last 24 h", f"{int(s['files_24h']):,}")
c2.caption(f"Last ingest {ago(s['last_ingest'], now)}")
c3.metric("Call list built", ago(s["queue_built"], now))
c3.caption(f"Data up to {local(s['data_as_of'], 'TOR01')} ET")
c4.metric("Data quality", f"{s['catch_rate_pct']}%" if pd.notna(s["catch_rate_pct"]) else "n/a",
          help="Share of injected data problems the pipeline caught (chaos scorecard).")
c4.caption(f"{int(s['quarantined']):,} records quarantined")
c5.metric("Model", f"v{s['model_version']}" if s.get("model_version") else "n/a")
c5.caption("XGBoost + isotonic calibration")
if feed_age_h > FRESH_HOURS:
    st.warning(f"No new hospital file for {feed_age_h:.1f} hours. Check the Azure Function, then run the pipeline.")
with st.expander("Pipeline runs (latest per step)"):
    runs = s["runs"].copy()
    if not runs.empty:
        runs["last_run"] = runs["last_run"].map(lambda t: ago(t, now))
    st.dataframe(runs, hide_index=True, width="stretch")

# ---------- call list ----------
df = load_list()
if df.empty:
    st.info("The call list is empty. Run notebook 17 (care queue) in Databricks.")
    st.stop()
if hosp != "All hospitals":
    df = df[df["facility_id"] == hosp.split(" · ")[0]]
view = df if show_all else df[df["on_call_list"] == True]  # noqa: E712

tab_list, tab_calls, tab_about = st.tabs(["📋 Call list", "📞 Call activity", "ℹ️ About the model"])

with tab_list:
    todo = view.apply(lambda r: status(r, now), axis=1) if not view.empty else pd.Series(dtype=str)
    k1, k2, k3 = st.columns(3)
    k1.metric("Patients on list", len(view))
    k2.metric("Still to call", int(todo.isin(["To call", "Overdue"]).sum() + todo.str.startswith("No answer").sum()))
    k3.metric("Overdue", int((todo == "Overdue").sum()))

    table = pd.DataFrame({
        "Priority": view["priority"],
        "Patient": view.apply(patient_name, axis=1),
        "Hospital": view["facility_id"],
        "Stay": view["encounter_class"].str.title(),
        "Age": view["age_band_at_visit"],
        "Risk": view["risk"],
        "Band": view["risk_band"],
        "Discharged": [local(t, f) for t, f in zip(view["discharge_utc"], view["facility_id"])],
        "Call by": [local(t, f) for t, f in zip(view["call_by_utc"], view["facility_id"])],
        "Status": todo,
        "Why (top reasons)": view["top_reasons"],
    })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Risk": st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0, format="percent"),
        "Priority": st.column_config.NumberColumn(format="%d")})

    st.subheader("Patient detail and call log")
    if view.empty:
        st.info("No patients for this filter.")
    else:
        labels = [f"#{int(p) if pd.notna(p) else '-'} · {patient_name(r)} · {r['facility_id']} · {r['risk']:.0%}"
                  for p, (_, r) in zip(view["priority"], view.iterrows())]
        pick = st.selectbox("Choose a patient", range(len(view)), format_func=lambda i: labels[i])
        r = view.iloc[pick]
        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"### {patient_name(r)}")
            st.markdown(f"**MRN** {r.get('mrn') or '-'} · **City** {r.get('city') or '-'} · "
                        f"**Age band** {r['age_band_at_visit']} · **Gender** {r.get('gender') or '-'}")
            st.markdown(f"**{HOSPITALS.get(r['facility_id'], (r['facility_id'],))[0]}** · {r['encounter_class']} stay · "
                        f"discharged {local(r['discharge_utc'], r['facility_id'])} "
                        f"({r['days_since_discharge']:.1f} days ago)")
            st.markdown(f"**Risk of unplanned readmission within 30 days: {r['risk']:.0%}** ({r['risk_band']} band) · "
                        f"call by **{local(r['call_by_utc'], r['facility_id'])}**")
            st.markdown("**Why this patient is on the list**")
            for reason in str(r["top_reasons"] or "").split("; "):
                if reason:
                    st.markdown(f"- {reason}")
            show_script(r["encounter_key"])
            st.caption(f"Last year: {int(r['inpatient_365d'])} hospital stays · {int(r['emergency_365d'])} emergency visits · "
                       f"{int(r['prior_readmissions_365d'])} readmissions · {int(r['active_conditions'])} active conditions · "
                       f"{int(r['distinct_meds_365d'])} medications · {int(r['abnormal_key_labs'])} abnormal key labs")
        with right:
            with st.form("log_call", clear_on_submit=True):
                st.markdown("**Log a call**")
                outcome = st.radio("Outcome", OUTCOMES)
                note = st.text_area("Note (optional, max 500 characters)", max_chars=500,
                                    placeholder="e.g. Picked up prescriptions, follow-up booked with family doctor")
                if st.form_submit_button("Save call", type="primary", width="stretch"):
                    db.log_call(r["encounter_key"], r["patient_key"], outcome, note.strip(), current_user())
                    st.cache_data.clear()
                    st.success("Call saved.")
                    st.rerun()
            hist = db.call_history(r["encounter_key"])
            if hist.empty:
                st.caption("No calls logged yet for this discharge.")
            else:
                hist["logged_at"] = hist["logged_at"].map(lambda t: ago(t, now))
                st.dataframe(hist, hide_index=True, width="stretch")

with tab_calls:
    calls = db.recent_calls()
    if calls.empty:
        st.info("No calls logged yet.")
    else:
        week = calls[pd.to_datetime(calls["logged_at"], utc=True) >= utc(now) - timedelta(days=7)]
        a, b = st.columns(2)
        a.metric("Calls in the last 7 days", len(week))
        b.metric("Follow-ups needed", int((week["outcome"] == "Reached: follow-up needed").sum()))
        st.bar_chart(week["outcome"].value_counts(), horizontal=True)
        calls["logged_at"] = calls["logged_at"].map(lambda t: ago(t, now))
        st.dataframe(calls.drop(columns=["encounter_key"]), hide_index=True, width="stretch")

with tab_about:
    st.markdown("""
**How the list is made** (Databricks notebook 17, refreshed by the pipeline)
1. Every patient discharged in the last 7 days is scored by the champion model from the Unity Catalog registry.
2. Patients already back in hospital are removed; each patient appears once.
3. The **20 highest-risk** patients make the list: the care team's weekly calling capacity.
4. **Call by** = discharge + the window recommended by the survival analysis.

**How good is it?** On unseen 2026 stays the model reaches ROC-AUC 0.85, and calling the top 20 each week reached
82% of the readmissions (1.99× better than random calls). Risks are calibrated: a 30% risk means roughly 3 in 10
such patients came back.

**Privacy.** Analytics tables are de-identified. Names come from a governed directory with a Unity Catalog row
filter and column masks: this app's identity is entitled as a clinician, and who may open the app is controlled
by its *Can use* permission.

**Honesty.** Data is synthetic, so these results show the method, not real clinical impact.
""")
