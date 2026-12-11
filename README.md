# CareFlow: Real-Time Readmission Prevention Lakehouse

**Azure · Databricks · PySpark · Delta Lake · FHIR · HL7 v2 · MLflow · GenAI**

> When a patient leaves hospital, CareFlow cleans and protects their data, predicts their risk of coming back within 30 days, explains why, and puts the top 20 patients on a nurse's call list, with an AI-drafted call script that cites its sources.

> **Status: in progress (🔄 building in public).** Live Azure hospital feed, Bronze ingestion and Silver cleaning (99.4% of injected data problems caught) are working; the Master Patient Index, Gold, ML and the app are next. See the roadmap below.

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
Key Vault · Policy · Monitor · $5 budget        ⏳ Gold star schema, SCD2, ML, app, GenAI
```

## Results so far
| Check | Result |
|---|---|
| Bronze reconciliation | **1,498,331** records from 4 feeds loaded with **0 lost / 0 duplicated** (exact match to the generator's counts) |
| Live feed | Azure Function: 1,700+ runs, 0 errors; a clock-anchor bug found by reconciling file counts and fixed with a regression test |
| Silver data quality | **Caught 68,012 of 68,420 injected data problems (99.4%)** across 15 checks; 100% on duplicates, missing units, cancelled visits, negative costs and HL7 late/duplicate messages |
| Flags outside the answer key | 803, of which 785 are real identical lab rows already present in the Synthea source (also correctly removed) |
| Silver tables | 15,222 patients · 203,879 visits · 1,001,124 lab results in SI units · 205,534 claims · 17,048 quarantined records with the rule they failed |

## Real-world issues handled
- ADLS Gen2 lists folders as zero-byte blobs (`hdi_isfolder`), so they're filtered by metadata.
- Serverless Spark runs in strict ANSI mode, so all casts and array reads are explicit (`try_cast`, `try_element_at`).
- HL7 v2 messages split on `\n`, not `\r`, so segment separators survive.
- The daylight-saving "double hour" is flagged, not silently guessed.
- Lab A (mg/dL) and Lab B (SI) are converted to one SI unit per test, plus unit synonyms (`pg/mL` = `ng/L`).
- Synthea's own data contains 4,076 identical lab rows, which are removed with the injected duplicates.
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
- ⏳ Master Patient Index (entity resolution across EHR, ADT, lab and claims)
- ⏳ Privacy: SHA-256 de-identification, Unity Catalog masks and row filters, k-anonymity
- ⏳ Gold star schema + SCD Type 2 `dim_patient`, Patient 360 features
- ⏳ Readmission models, calibration, survival analysis, fairness audit, MLflow
- ⏳ Care coordinator app (Databricks App + Lakebase) + RAG call assistant with guardrails
- ⏳ CI/CD (GitHub Actions, Asset Bundles), demo video
