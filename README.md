# CareFlow: Real-Time Readmission Prevention Lakehouse

**Azure · Databricks · PySpark · Delta Lake · FHIR · HL7 v2 · MLflow · GenAI**

> When a patient leaves hospital, CareFlow cleans and protects their data, predicts their risk of coming back within 30 days, explains why, and puts the top 20 patients on a nurse's call list, with an AI-drafted call script that cites its sources.

[![CI](https://github.com/zeelpatel2708/careflow-readmission-lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/zeelpatel2708/careflow-readmission-lakehouse/actions/workflows/ci.yml)

> **🟢 Live demo:** [zeelpatel2708.github.io/careflow-readmission-lakehouse](https://zeelpatel2708.github.io/careflow-readmission-lakehouse/) shows the hospital feed running right now, pipeline health, model scores and this week's (de-identified) call list.

> **Status: in progress (🔄 building in public).** The data platform is complete: live Azure hospital feed → Bronze → Silver → Master Patient Index → de-identified Gold star schema with Unity Catalog governance. A calibrated, explainable readmission model is trained and tracked in MLflow, with survival analysis and a fairness audit on real Statistics Canada data; a Databricks App gives the care team this week's call list with AI-drafted, guardrailed call scripts. Everything runs on its own: a scheduled Databricks job (Asset Bundle) refreshes the lakehouse every 2 hours and emails an alert if a health check fails.

> **Data honesty:** all patients are **synthetic** (generated with [Synthea](https://github.com/synthetichealth/synthea)) and re-homed to three **fictional** Canadian hospitals. Cities, time zones and postal-code areas are real. All results are simulated.

---

## The problem
About 1 in 10 hospital patients come back within 30 days. Many of these readmissions could be prevented with a phone call in the first days at home, but a care team can only make about 20 calls a day. **Which 20 patients, and what should the nurse say?**

## Source systems
Real hospital data never arrives clean from one system. CareFlow simulates **four source systems**:

| Source system | Format | Arrives | Identifies the patient by |
|---|---|---|---|
| EHR | FHIR R4 JSON bundles (NDJSON) | After every visit | FHIR id + MRN + health card |
| Admissions (ADT) | HL7 v2.5.1 `A01` / `A03` messages | Admit and discharge | Hospital MRN + name + date of birth |
| Lab A / Lab B | CSV (Lab A: mg/dL, Lab B: SI units) | When results are reported | MRN + name |
| Insurance claims | Monthly CSV | Month end | Health card only (no MRN) |

### The hospital chaos generator
Synthea data is too clean, so [`generator/chaos.yml`](generator/chaos.yml) injects real-world problems at set rates:

- Duplicate messages and repeated lab rows.
- Late messages, and discharges that arrive before their admission.
- Name typos, postal-code typos, and day/month swaps in birth dates.
- Missing lab units, impossible values, and corrected (amended) lab results.
- Visits cancelled later ("entered-in-error"), broken timestamps, and records pointing to patients the EHR never sent.
- Claims with no health card number or a negative cost.
- Local timestamps from three time zones, including the daylight-saving hour that happens twice.

Every injection goes into an **answer key** (`data/_truth/chaos_ledger.csv`). That means the pipeline's catch rate can be **measured**, not just claimed.

## Architecture
```
Azure (hospital side)                           Databricks Free Edition (analytics side)
Azure Function (timer, every 5 min)       ──►   03 file-manifest ingestion (Azure SDK, idempotent)
  replays 30 days of hospital activity          04 Bronze: Auto Loader → Delta, raw + lineage
  with timestamps shifted to "now"              06 Silver: parse FHIR/HL7, UTC + DST, SI units,
ADLS Gen2 landing zone (history + live)             dedup, versions/deletes (MERGE), quarantine
Managed identity + RBAC (no keys in code)       07 Chaos scorecard vs the answer key
Key Vault · Policy · Monitor · $5 budget        09 Master Patient Index · 10 Gold (SCD2, keys)
                                                11 Governance (row filter, masks)
                                                13 Patient 360 · 14 Model (MLflow, UC registry)
                                                15 Survival analysis · 16 Fairness audit (CIMD)
Azure Function GET /api/live (public,     ◄──   17 Weekly call list (champion model from UC registry)
  read-only, cached) ──► GitHub Pages            18 De-identified public snapshot → Azure
  live demo page                                19–22 RAG call assistant: knowledge base, embeddings,
                                                   Llama 3.3 drafts, guardrails, MLflow evaluation
                                                Databricks App (Streamlit): call list, AI scripts,
                                                   call logging, live pipeline status
```

## Results so far
| Check | Result |
|---|---|
| Bronze reconciliation | **1,498,331** records from 4 feeds loaded with **0 lost / 0 duplicated** (exact match to the generator's counts) |
| Live feed | Azure Function: 1,700+ runs, 0 errors; a clock-anchor bug found by reconciling file counts and fixed with a regression test |
| Data quality (all 18 checks) | **Caught 69,062 of 69,493 injected data problems (99.38%)**; 100% on duplicates, missing units, cancelled visits, negative costs and HL7 late/duplicate messages |
| Master Patient Index | Links admissions, labs and claims to one EHR patient (MRN / health card, then weighted name + birth date + postal matching); caught 97% of injected name typos plus postal-code and birth-date day/month errors |
| Gold star schema | 203,879 visits · 39,224 SCD Type 2 versions of 15,222 patients · 1,001,563 lab results · 205,534 claims |
| Unplanned 30-day readmission label | **4.6%** overall (inpatient 12.9%, emergency 1.9%). 1,926 scheduled weekly visits are excluded, as CIHI does for planned returns; visits whose 30-day window hasn't closed are excluded from training |
| Privacy | Salted SHA-256 keys, age bands, k-anonymity (every published group ≥ 5 people); automated check: **no identifiers in any Gold table** |
| Leakage test | Features rebuilt after deleting all data from 2026-01-01: **0 stays changed**, so every feature uses only what was known at discharge |
| Readmission model | XGBoost champion (vs logistic regression and random forest), time-based split (train 4,001 / valid 1,289 / test 2,084 stays), tested on unseen 2026 stays: **ROC-AUC 0.85, PR-AUC 0.45** (random baseline 0.048) |
| Calibration | Isotonic: Brier 0.058 → **0.034**; High-risk band predicted 25.1% vs actual 28.4%, Low band 0.1% vs 0.4% |
| Care-team capacity | **Calling the 20 highest-risk patients each week reaches 82% of readmissions (82 of 100), 1.99× more than random calls** |
| Survival analysis | Kaplan-Meier by risk band: High band 28.4% readmitted by day 30 vs ~1% for Medium/Low; only 3.7% return in the first 7 days, so a call within 7 days of discharge is early enough. Cox model C-index **0.787**; prior readmissions (hazard ratio 3.3), inpatient stay (1.46) and older age band (1.18) raise the hazard |
| Care coordinator app | Databricks App (Streamlit) on a SQL warehouse, running as its own service principal with 13 least-privilege grants; names come through the Unity Catalog row filter and masks; calls are logged to Delta with who and when; a status bar flags a stale feed |
| AI call assistant (RAG) | 14 plain-language care guides → 37 chunks embedded with `databricks-gte-large-en`; `databricks-meta-llama-3-3-70b-instruct` drafts a script citing its sources; only de-identified facts are sent. **20 of 20** weekly scripts passed the guardrails on the first draft |
| Assistant evaluation (MLflow) | Guardrails blocked **100%** of 12 unsafe scripts (doses, medicine changes, diagnoses, missing sources or 911 line, identifiers) · retrieval hit@4 **100%** of 18 conditions · final scripts safe **100%** of 10 test patients incl. a prompt-injection attempt · groundedness **90%** (LLM judge, indicative) |
| Public live page | GitHub Pages reads `/api/live` from the Azure Function: feed heartbeat every 5 minutes + a de-identified snapshot; a privacy test stops publishing if any identifier appears |
| Fairness audit | Real **Statistics Canada CIMD 2021** deprivation quintiles (only quintiles reach Gold, never the area code). Calibration gap stays within ±0.02 for every deprivation quintile; AUC 0.70–0.93. 5 groups flagged by the four-fifths rule (equal-opportunity ratio < 0.8, lowest 0.60), all with very few readmissions (e.g. ages 0–17 and 85+), so they are marked for review rather than treated as proven bias |
| Explainability | SHAP top-3 reasons stored with every prediction (e.g. "heart failure · readmitted before in the last year · kidney function result") |
| Governance | Unity Catalog **row filter** + **column masks** driven by an entitlement table: an analyst entitled to Ontario sees 6,691 patients with masked names; a clinician sees all provinces |
| Flags outside the answer key | 803, of which 785 are real identical lab rows already present in the Synthea source (also correctly removed) |
| Silver tables | 15,222 patients · 203,879 visits · 1,001,124 lab results in SI units · 205,534 claims · 17,048 quarantined records with the rule they failed |

> **Honest note on the model scores:** published 30-day readmission models typically reach ROC-AUC 0.65–0.75, so 0.85 on synthetic data is still optimistic. An early version scored 0.91 because Synthea gives some chronic patients **scheduled emergency visits exactly 7 days apart**, which a survival curve exposed as steps at days 7, 14, 21 and 28. Excluding these planned returns dropped the readmission rate from ~20% to 4.6% and gave a more honest model. A few weekly-pattern visits still pass the 1-hour tolerance (small steps remain on the High-risk curve). Deprivation areas are assigned at random within each hospital's real census division, so the fairness audit demonstrates the method, not real-world bias.

## Real-world issues handled
- ADLS Gen2 lists folders as zero-byte blobs (`hdi_isfolder`), so they're filtered by metadata.
- Serverless Spark runs in strict ANSI mode, so all casts and array reads are explicit (`try_cast`, `try_element_at`).
- HL7 v2 messages split on `\n`, not `\r`, so segment separators survive.
- The daylight-saving "double hour" is flagged, not silently guessed.
- Lab A (mg/dL) and Lab B (SI) are converted to one SI unit per test, plus unit synonyms (`pg/mL` = `ng/L`).
- Synthea's own data contains 4,076 identical lab rows, which are removed with the injected duplicates.
- Synthea schedules some emergency visits exactly a week apart; these are excluded from the readmission label as planned returns.
- The Statistics Canada CIMD file names its area column "Dissemination Area (DA)", so CIMD columns are detected by keyword, not hard-coded.
- The Azure for Students policy limits regions, so resources run in North Central US; production health data would stay in Canada Central.

## Generate the source feeds locally
```bash
pip install -r requirements.txt
# 1. Generate synthetic patients (Java 17+). Or use the data zip from the release.
java -jar synthea-with-dependencies.jar -p 3000 -s 42 --exporter.csv.export=true Massachusetts
# 2. Build the four messy hospital feeds
python generator/build_feeds.py --synthea-csv output/csv
# 3. Test
pytest -q
```

## Roadmap
- ✅ Synthetic source feeds (FHIR R4, HL7 v2, two labs, claims) + hospital chaos generator + answer key
- ✅ Azure landing zone: ADLS Gen2, resource group, tags, budget, Azure Policy
- ✅ Key Vault + Databricks secret scope (no keys in code)
- ✅ Azure Function hospital feed (Flex Consumption, managed identity, Application Insights)
- ✅ Bronze: file-manifest ingestion + Auto Loader, audit log, exact reconciliation
- ✅ Silver: parsing, UTC/DST, SI units, dedup, MERGE with deletes, quarantine, chaos scorecard (99.4%)
- ✅ Master Patient Index (deterministic + probabilistic entity resolution across EHR, ADT, lab and claims)
- ✅ Privacy: salted SHA-256 de-identification, age bands, k-anonymity, Unity Catalog masks and row filters
- ✅ Gold star schema + SCD Type 2 `dim_patient` + unplanned 30-day readmission label
- ✅ Patient 360 feature table (point-in-time correct, proven by a leakage test)
- ✅ Readmission models (LogReg / RF / XGBoost), calibration, SHAP reasons, capacity metric, MLflow + Unity Catalog registry
- ✅ Survival analysis (Kaplan-Meier, Cox) and fairness audit with Statistics Canada deprivation data (CIMD 2021)
- ✅ Care coordinator app (Databricks App) with call logging and live pipeline status
- ✅ RAG call assistant: embeddings, Llama 3.3, guardrails, MLflow evaluation
- ✅ Public live demo page (GitHub Pages + Azure Function API)
- ✅ Scheduled Databricks job every 2 hours (Asset Bundle, 11 tasks, about 11 minutes per run)
- ✅ Looping hospital feed: each 32-day cycle gets new visit, lab and claim IDs, so the demo stays live
- ✅ Health check with email alert: feed freshness, step failures, data quality, AI script safety
- ✅ CI: GitHub Actions runs the unit tests and checks notebooks and the bundle on every push
- ⏳ Architecture diagram, demo video
