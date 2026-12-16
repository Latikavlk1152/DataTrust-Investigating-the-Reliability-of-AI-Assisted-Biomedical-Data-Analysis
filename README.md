<div align="left">

# DataTrust

**Biomedical Research-Data Reliability Prototype (`bio_research`) · PostgreSQL · Schema Graph · Outlier Profiling · AST-Guarded SQL & Verification**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-336791?style=flat-square)](https://www.postgresql.org/)
[![SQLGlot](https://img.shields.io/badge/SQLGlot-Read--Only%20AST-0F766E?style=flat-square)](https://github.com/tobymao/sqlglot)
[![Ollama](https://img.shields.io/badge/Local%20LLM-qwen2.5--coder%3A3b-B45309?style=flat-square)](https://ollama.com/)

> **Research Scope Guardrail:** This repository documents an **engineering research prototype** investigating data and query reliability on biomedical research data (`bio_research`). It is **not** a clinical or validated biomedical decision-support system. Limitations—including small benchmark subsets, unquantified regression denominators where no initially matching queries entered repair, and single-pass compact-model constraints—are reported alongside positive results.

[Overview](#overview) · [Workbench & Media](#workbench--media) · [Architecture & Benchmarks](#architecture--benchmarks) · [Verification & Repair](#verification--repair) · [Reproducibility & Audit](#reproducibility--audit) · [Repository Structure](#repository-structure) · [Local Setup](#local-setup)

</div>

---

## Overview

Analytical and research teams frequently face two bottlenecks at once: structured tables grow while schema relationships and domain conventions live in tribal knowledge, and ad-hoc querying or naive scripts can create slow scans, noisy outlier alerts, unsafe SQL statements, or semantically flawed queries that execute without raising database errors.

DataTrust pairs a **Cobalt & Ochre sidebar telemetry UI** with reproducible experiments across physical storage profiling, metadata graph traversal, skewed-data outlier detection, schema-context NL-to-SQL generation, and result-aware SQL verification and repair:

- **Empirical Storage & Buffer Visibility:** Measures `EXPLAIN (ANALYZE, BUFFERS)` execution time, planning time, and shared buffer hits/reads across 500,000 seeded rows rather than assuming every index speeds up every query.
- **Structural Join & Lineage Discovery:** Models schemas, tables, columns, and foreign keys as a directed graph to trace shortest join paths (BFS) and reachable lineage (DFS).
- **Quantitative Outlier Profiling:** Evaluates Z-Score, IQR fences, and Isolation Forest against labeled synthetic spikes on right-skewed distributions and examines anomaly behavior on skewed `IC50` bioactivity measurements.
- **Schema Context, Verification & AST-Guarded SQL:** Compares flat versus scientific schema context for NL-to-SQL generation, validates read-only `SELECT` statements via `sqlglot` AST checks, runs structural, scientific, and result diagnostics, and evaluates single-pass repair via local Ollama (`qwen2.5-coder:3b`, `temperature=0.0` in the consolidated run).

---

## Workbench & Media

Run the app (`streamlit run src/ui/app.py`) and save your walkthrough recording and module screenshots under `docs/media/` before committing final media assets. The sidebar interface (`src/ui/app.py`, `.streamlit/config.toml`) uses a left navigation rail and status summary with `#1D4ED8` cobalt and `#B45309` ochre accents over `#F8FAFC` and `#EEF2FF` surfaces.

- **Walkthrough Recording:** `docs/media/datatrust-walkthrough.gif`

| Module | Media Asset | What It Shows |
| :--- | :--- | :--- |
| **Index & Buffer Profiler** | `docs/media/01-index-buffer-profiler.png` | Execution time, planning time, and `shared_hit_blocks` / `shared_read_blocks` before and after B-Tree index creation on `fact_transactions` (500,000 rows). |
| **Schema & Lineage Graph** | `docs/media/02-schema-lineage-graph.png` | Hydrated schema graph (`46` nodes on the live `bio_research` graph; `19` nodes on the warehouse graph) with BFS shortest join paths and DFS lineage reachability grouped by tables and columns. |
| **Outlier Evaluation** | `docs/media/03-outlier-evaluation.png` | Controlled spike-injection evaluation comparing Z-Score (`|z| > 3.0`), IQR Fence (`1.5x`), and Isolation Forest on skewed distributions. |
| **Governed SQL Runner** | `docs/media/04-governed-sql-runner.png` | Natural-language prompt translation over `bio_research` via `qwen2.5-coder:3b`, `sqlglot` AST read-only validation, and bounded result preview. |

<details>
<summary><strong>Expand Module Screenshot Previews (Once Captured in docs/media/)</strong></summary>

#### 1. Index & Buffer Profiler
![Index & Buffer Profiler](docs/media/01-index-buffer-profiler.png)

#### 2. Schema & Lineage Graph
![Schema & Lineage Graph](docs/media/02-schema-lineage-graph.png)

#### 3. Outlier Evaluation
![Outlier Evaluation](docs/media/03-outlier-evaluation.png)

#### 4. Governed SQL Runner
![Governed SQL Runner](docs/media/04-governed-sql-runner.png)

</details>

---

## Architecture & Benchmarks

### Core Modules
1. **Relational Storage & Seeders (`src/storage_engine/schema.py`, `src/storage_engine/seeder.py`):** Manages PostgreSQL schema initialization and data seeding for `bio_research` (`dataset_provenance`, `dim_assays`, `dim_documents`, `experiment_perturbations`, `fact_bioactivities`) and warehouse workloads.
2. **Metadata Property Graph (`src/graph_discovery/metadata_graph.py`):** Hydrates schema, table, and column nodes plus `HAS_TABLE`, `HAS_COLUMN`, and `FOREIGN_KEY` edges from `information_schema`, supporting BFS shortest join paths, iterative DFS lineage traversal in $O(V + E)$, and column similarity scoring.
3. **Outlier & Data Quality Module (`src/ml_intelligence/anomaly_detector.py`):** Injects labeled spikes/errors (`inject_controlled_recording_errors` and `inject_controlled_anomalies` compatibility wrapper) and benchmarks statistical and ML detectors via Precision, Recall, F1-score, and False Positive Rate.
4. **Graph-Grounded SQL, Verification & AST Guardrails (`src/query_engine/nl_to_sql.py`):** Builds schema and foreign-key context from the metadata graph, drafts SQL via local Ollama (`qwen2.5-coder:3b`), blocks mutating statements (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `TRUNCATE`, `CREATE`, `GRANT`, `REVOKE`) via `sqlglot`, and supports structural, scientific, and result-aware checks.
5. **Sidebar Telemetry Workbench (`src/ui/app.py`, `.streamlit/config.toml`):** Provides interactive views across storage profiling, graph traversal, outlier evaluation, and governed SQL execution.

### Consolidated Portfolio Summary

| Portfolio Stage | Script & Output Artifacts | Main Finding & Recorded Metrics |
| :--- | :--- | :--- |
| **Anomaly Detection** | `experiments/03_anomaly_detection_evaluation.py` → `experiments/results/03_anomaly_benchmark.json` | Magnitude-based anomaly detection struggles to distinguish injected recording errors from valid extreme measurements in skewed `IC50` data (alongside synthetic exponential spike evaluation). |
| **Schema Context** | `experiments/02_graph_vs_flat_schema_search.py` → `experiments/results/02_graph_vs_flat_schema_search.json` | Scientific schema context improves query matches modestly over flat schemas (`3/16` exact result-set matches on the 16-question `bio_research` benchmark), but leaves semantic gaps. |
| **Verification & Repair (Final)** | `experiments/03_result_aware_verification_final.py` → `experiments/results/03_result_aware_verification_final.json` | Detected **7/9 (77.78%)** adjudicated errors with **0/5 (0.0%)** flags on the adjudicated valid subset; single-pass repair (`qwen2.5-coder:3b`, `temperature=0.0`) achieved **0/7 (0.0%)** full reference matches (`3/16` result-set match unchanged), with **0/0** regression denominator (`rate: null`). |
| **Historical Iterations (`v1`–`v3`)** | `03_result_aware_verification.py`, `_v2.py`, `_v3.py` + matching JSONs | Preserved as audit/debugging artifacts (`v1`: `6/9` detection; `v2`: `9/9` detection inflated by `SELECT` output aliases; `v3`: `7/9` detection after excluding `SELECT` aliases, plus a `0/3` rewrite probe on initially matching queries). |

<details>
<summary><strong>Expand Detailed Benchmark Tables & Notes (Storage, Graph & Skewed Outliers)</strong></summary>

#### 1. B-Tree & Buffer Benchmarks (`experiments/01_btree_indexing_benchmarks.py`)
Measured with `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` over 500,000 rows in `fact_transactions`:

| Query Workload | Unindexed Exec | Indexed Exec | Planning Time | Post-Index Buffers |
| :--- | :--- | :--- | :--- | :--- |
| Range filter (`2024-01-01` to `2024-06-30`) | `38.262 ms` | `38.000 ms` | `0.380 ms → 0.266 ms` | `4,607` hit / `228` read |
| Aggregated join (`segment = 'Enterprise'`) | `159.349 ms` | `153.876 ms` | `7.594 ms → 0.787 ms` | `4,791` hit / `3` read |

- **Range filter:** Covers ~16.7% of the 3-year range with warm heap pages already in shared buffers (`shared_read_blocks: 0` unindexed), keeping execution near ~38 ms while reading `228` newly built index blocks on the indexed run.
- **Aggregated join:** Cuts planning time from `7.594 ms` to `0.787 ms` (~9.6x), while post-filter grouping and aggregation over large row sets still drive most of the runtime.

#### 2. Metadata Graph Traversal (`experiments/02_graph_vs_flat_schema_search.py`)
- Live schema hydration builds a directed graph of schema, table, and column nodes with `HAS_TABLE`, `HAS_COLUMN`, and `FOREIGN_KEY` edges (`19` nodes on the warehouse graph; BFS resolves `dim_customers -> fact_transactions -> dim_products`).
- Synthetic graphs up to **4,820 vertices** and **5,598 edges** run in roughly **~1.1–1.2 ms** in Python, reflecting linear $O(V + E)$ traversal.

#### 3. Outlier Detection on Skewed Data (`experiments/03_anomaly_detection_evaluation.py`)
Evaluated on **50,000 rows** with **4% (`2,000`)** injected extreme spikes over an exponential distribution (`scale = 350.0`):

| Detector | Precision | Recall | F1-Score | False Positive Rate | Flagged Rows |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Z-Score (`\|z\| > 3.0`)** | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `2,000` |
| **Isolation Forest (`contamination=0.04`)** | `0.9985` | `0.9985` | `0.9985` | `0.0001` | `2,000` |
| **IQR Fence (`1.5x`)** | `0.5359` | `1.0000` | `0.6978` | `0.0361` | `3,732` |

In `bio_research` `IC50` data, right-skewed distributions make pure magnitude thresholds prone to confusing valid extreme potency/activity measurements with recording errors.

</details>

---

## Verification & Repair

Evaluated on **16 standardized `bio_research` questions** using `qwen2.5-coder:3b` (`temperature=0.0`) against the frozen Experiment 02 scientific-context baseline (`experiments/results/02_graph_vs_flat_schema_search.json`):

- **Methodology & Evaluation Criteria:** Candidate SQL is checked for read-only AST safety, schema/foreign-key alignment (excluding `SELECT` output aliases from missing-column checks), domain/result rules, PostgreSQL execution, and multiset result comparison alongside outcome categories (`match`, `semantic_mismatch`, `execution_failure`, `reference_output_discrepancy`, `reference_ambiguity`, `output_contract_mismatch`).
- **Consolidated Final Metrics (`03_result_aware_verification_final.json`):**
  - **Error Detection:** `7/9` (`77.78%`) of adjudicated semantic/execution errors flagged.
  - **False Positives:** `0/5` (`0.0%`) on the adjudicated valid/faithful query subset.
  - **Single-Pass Repair:** `0/7` (`0.0%`) flagged errors achieved a full reference match after one repair pass; baseline vs. post-repair counts remained `3/16` result-set match, `5/16` semantic agreement, and `5/16` output-contract agreement.
  - **Regression:** `0/0` (`rate: null`) — no regressions were observed in evaluated repair cases, and regression risk remains unquantified when no initially matching queries enter the repair pass.
- **Key Takeaway & Safe Qualifications:** A verifier can identify errors much more reliably than a compact `3B` model repairs them in one pass—especially on multi-join or multi-step aggregations (such as computing per-assay `IC50` means before spread). `0/7` reflects the limits of this one-shot setup on these 7 flagged cases rather than proving SQL repair is impossible in general, and `0/5` on a small valid subset is not a general false-positive rate.

---

## Reproducibility & Audit

### Audit Trail & Artifact Naming Notes
- **Consolidated Final Run Audited:** `experiments/03_result_aware_verification_final.py` and `experiments/results/03_result_aware_verification_final.json` were verified (`experiment: 03_result_aware_verification_final`, `baseline_source: experiments\results\02_graph_vs_flat_schema_search.json`, `schema: bio_research`, `model: qwen2.5-coder:3b`, `temperature: 0.0`, `per_question` length `16`).
- **Filename Numbering vs. Portfolio Labels:** The anomaly evaluation script and output JSON use `experiments/03_anomaly_detection_evaluation.py` and `experiments/results/03_anomaly_benchmark.json` while sitting first in the consolidated portfolio table; `experiments/01_btree_indexing_benchmarks.py` and `experiments/results/01_btree_benchmark.json` are separate storage/indexing benchmarks; `experiments/results/02_graph_search_benchmark.json` and `experiments/results/mismatches_only.json` are supporting artifacts.
- **Historical vs. Final Separation:** `v1`, `v2`, and `v3` remain untouched as historical records; results from `v3` (including `7/9` post-alias-fix detection and `0/3` rewrite probe) stay distinct from the consolidated final run.

<details>
<summary><strong>Selected Failure Modes & Individual Contributions</strong></summary>

- **Missing joins & column ownership:** Queries needing columns from related tables (such as joining assay and bioactivity tables for document/assay counts) fail or mis-aggregate when joins or column qualifiers are missing.
- **`SELECT` aliases vs. missing columns (`v2` → `v3`):** Flagging `SELECT` output aliases as missing database columns inflated `v2` detection to `9/9`; excluding `SELECT` aliases prevented false structural flags on output aliases and yielded `7/9` detection in `v3` and the consolidated final run.
- **Multi-step scientific aggregations:** Questions requiring per-assay `IC50` means before computing spread across assays remain difficult for single-pass repair on a `3B` model.
- **Individual Contributions:** Designed and ran the `bio_research` experiment scripts, diagnosed alias and join/aggregation issues across `v1`–`v3`, consolidated the final verification script and result output, audited reproducibility across scripts and JSON files, and scoped claims honestly to an engineering research prototype.

</details>

---

## Repository Structure

```text
DataTrust/
├── .streamlit/
│   └── config.toml                              # Cobalt & Ochre Streamlit theme
├── config/
│   └── settings.py                              # DB, Ollama & environment settings
├── data/
│   └── discovery/                               # Schema & metadata discovery artifacts
├── docs/
│   └── media/                                   # Walkthrough video & UI screenshots
├── experiments/
│   ├── 01_btree_indexing_benchmarks.py          # EXPLAIN/BUFFERS index benchmark
│   ├── 02_graph_vs_flat_schema_search.py        # Graph BFS/DFS & schema SQL eval
│   ├── 03_anomaly_detection_evaluation.py       # Skewed & spike anomaly evaluation
│   ├── 03_result_aware_verification.py          # Historical verification v1
│   ├── 03_result_aware_verification_v2.py       # Historical verification v2
│   ├── 03_result_aware_verification_v3.py       # Historical verification v3
│   ├── 03_result_aware_verification_final.py    # Consolidated final verification/repair
│   └── results/                                 # JSON outputs & audit snapshots
├── scripts/                                     # Utility & verification helper scripts
├── src/
│   ├── graph_discovery/
│   │   └── metadata_graph.py                    # Schema graph, BFS/DFS & similarity
│   ├── ml_intelligence/
│   │   └── anomaly_detector.py                  # Spike injection & anomaly models
│   ├── query_engine/
│   │   └── nl_to_sql.py                         # Context builder, Ollama & AST guard
│   ├── storage_engine/
│   │   ├── schema.py                            # Schema DDL definitions
│   │   └── seeder.py                            # Data seeding utilities
│   └── ui/
│       └── app.py                               # Sidebar telemetry UI
├── tests/
│   └── test_core_foundations.py                 # Unit & AST guardrail tests
└── README.md

--- 

## Setup & Local Execution

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env with your PostgreSQL password and database name (e.g., datatrust_db)

$env:PYTHONPATH = "."
python src/storage_engine/schema.py
python src/storage_engine/seeder.py
python experiments/01_btree_indexing_benchmarks.py
python experiments/02_graph_vs_flat_schema_search.py
python experiments/03_anomaly_detection_evaluation.py
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env with your PostgreSQL connection settings and database name

$env:PYTHONPATH = "."
python src/storage_engine/schema.py
python src/storage_engine/seeder.py
python experiments/01_btree_indexing_benchmarks.py
python experiments/02_graph_vs_flat_schema_search.py
python experiments/03_anomaly_detection_evaluation.py
python experiments/03_result_aware_verification_final.
pytest
streamlit run src/ui/app.py