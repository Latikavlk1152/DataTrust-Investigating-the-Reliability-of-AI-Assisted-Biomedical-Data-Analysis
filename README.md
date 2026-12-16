# DataTrust 2.0

DataTrust 2.0 is an engineering research prototype for biomedical research-data reliability on the `bio_research` database alongside a PostgreSQL metadata graph, statistical and ML outlier profiling, and a read-only SQL engine protected by `sqlglot` AST checks. It is built as a local research and engineering workbench—not a clinical or validated biomedical decision-support system.

Rather than treating data governance as a slide deck, DataTrust 2.0 pairs a **sidebar-driven telemetry UI** with reproducible experiments that examine index and buffer behavior, graph traversal over catalog metadata, outlier detection trade-offs on skewed data, schema-context NL-to-SQL generation, and result-aware SQL verification and repair.

- **Scope, Problem & Impact**
- **Demo Walkthrough & Screenshots**
- **System Architecture, Methodology & Empirical Findings**
- **Reproducibility Audit & Portfolio Evidence**
- **Repository Layout & Local Setup**

---

## Scope, Problem Statement & Engineering Impact

### Research Scope & Guardrails
This repository documents an **engineering research prototype** investigating data and query reliability on biomedical research data (`bio_research`). Findings reflect local benchmark runs and controlled evaluations rather than validated clinical or regulatory decision support. Limitations—including small benchmark subsets, unquantified regression denominators where no initially matching queries entered repair, and single-pass compact-model constraints—are reported alongside positive results.

### The Challenge
Analytical and research teams frequently face two bottlenecks at once: structured tables grow while schema relationships and domain conventions live in tribal knowledge, and ad-hoc querying or naive scripts can create slow scans, noisy outlier alerts, unsafe SQL statements, or semantically flawed queries that execute without raising database errors.

### How DataTrust 2.0 Addresses It
DataTrust 2.0 connects physical PostgreSQL storage profiling, explicit schema graph traversal, controlled anomaly evaluation, schema-grounded SQL generation, and result-aware SQL verification in one local workbench:

- **Empirical Storage & Buffer Visibility:** Measures `EXPLAIN (ANALYZE, BUFFERS)` execution time, planning time, and shared buffer hits/reads across 500,000 seeded transactions rather than assuming every index speeds up every query.
- **Structural Join & Lineage Discovery:** Models schemas, tables, columns, and foreign keys as a directed graph to trace shortest join paths (BFS) and reachable lineage (DFS).
- **Quantitative Outlier Profiling:** Evaluates Z-Score, IQR fences, and Isolation Forest against labeled synthetic amount spikes on right-skewed distributions and examines anomaly behavior on skewed `IC50` bioactivity measurements.
- **Schema Context, Verification & AST-Guarded SQL:** Compares flat versus scientific schema context for NL-to-SQL generation, verifies SQL queries via read-only `sqlglot` AST checks plus structural, scientific, and result diagnostics, and tests single-pass local repair via `qwen2.5-coder:3b` (`temperature=0.0` in the consolidated verification run) over Ollama.

---

## Demo Walkthrough & Screenshots

Save your walkthrough recording and module screenshots under `docs/media/` so they render on GitHub.

### Demo Walkthrough Video
- **Recording (`docs/media/datatrust-walkthrough.mp4`):** End-to-end walkthrough of the Cobalt & Ochre sidebar workbench—covering B-Tree/buffer benchmarks, BFS join discovery, outlier simulation, and `sqlglot`-checked SQL execution.

### Module Screenshots

#### 1. Index & Buffer Profiler
- **Screenshot:** `docs/media/01-index-buffer-profiler.png`
- **Shows:** Side-by-side execution time, planning time, and `shared_hit_blocks` / `shared_read_blocks` before and after B-Tree index creation on `fact_transactions` (500,000 rows).

![Index & Buffer Profiler](docs/media/01-index-buffer-profiler.png)

#### 2. Schema & Lineage Graph
- **Screenshot:** `docs/media/02-schema-lineage-graph.png`
- **Shows:** Live metadata graph (`19` nodes on the warehouse graph) with BFS shortest join paths and DFS reachability grouped by tables and columns.

![Schema & Lineage Graph](docs/media/02-schema-lineage-graph.png)

#### 3. Outlier Evaluation
- **Screenshot:** `docs/media/03-outlier-evaluation.png`
- **Shows:** Controlled spike-injection evaluation comparing Z-Score (`|z| > 3.0`), IQR Fence (`1.5x`), and Isolation Forest on skewed distributions.

![Outlier Evaluation](docs/media/03-outlier-evaluation.png)

#### 4. Governed SQL Runner
- **Screenshot:** `docs/media/04-governed-sql-runner.png`
- **Shows:** Natural-language prompt translation via `qwen2.5-coder:3b` (with heuristic fallback), `sqlglot` AST read-only validation, and bounded PostgreSQL result preview.

![Governed SQL Runner](docs/media/04-governed-sql-runner.png)

---

## System Architecture, Methodology & Empirical Findings

### Architectural Pillars
1. **Relational Storage & Seeders (`src/storage_engine/schema.py`, `src/storage_engine/seeder.py`):** Manages PostgreSQL schema initialization and data seeding for warehouse and `bio_research` workloads.
2. **Metadata Property Graph (`src/graph_discovery/metadata_graph.py`):** Hydrates schema, table, and column nodes plus `HAS_TABLE`, `HAS_COLUMN`, and `FOREIGN_KEY` edges from `information_schema`, supporting BFS shortest join paths, iterative DFS lineage traversal in $O(V + E)$, and column similarity scoring.
3. **Outlier & Data Quality Module (`src/ml_intelligence/anomaly_detector.py`):** Benchmarks statistical and ML anomaly detectors using Precision, Recall, F1-score, and False Positive Rate.
4. **Graph-Grounded SQL, Verification & AST Guardrails (`src/query_engine/nl_to_sql.py`):** Builds schema and foreign-key context from the metadata graph, drafts SQL via local Ollama (`qwen2.5-coder:3b`) or rule-based fallback, enforces read-only `SELECT` execution through `sqlglot`, and supports structural, scientific, and result-aware verification.
5. **Cobalt & Ochre Sidebar Workbench (`src/ui/app.py`, `.streamlit/config.toml`):** Uses a left navigation rail and status summary with `#1D4ED8` cobalt and `#B45309` ochre accents over `#F8FAFC` and `#EEF2FF` surfaces.

### Consolidated Portfolio & Experiment Findings

| Portfolio Stage | Script & Output Artifacts | Main Finding & Recorded Metrics |
| :--- | :--- | :--- |
| **Anomaly Detection** | `experiments/03_anomaly_detection_evaluation.py` → `experiments/results/03_anomaly_benchmark.json` | Magnitude-based anomaly detection struggles to distinguish injected recording errors from valid extreme measurements in skewed `IC50` data (alongside synthetic exponential spike evaluation). |
| **Schema Context** | `experiments/02_graph_vs_flat_schema_search.py` → `experiments/results/02_graph_vs_flat_schema_search.json` | Scientific schema context improves query matches modestly over flat schemas (`3/16` exact result-set matches on the 16-question `bio_research` benchmark), but leaves semantic gaps. |
| **Verification & Repair (Final)** | `experiments/03_result_aware_verification_final.py` → `experiments/results/03_result_aware_verification_final.json` | Detected **7/9 (77.78%)** adjudicated errors with **0/5 (0.0%)** flags on the adjudicated valid subset; single-pass repair (`qwen2.5-coder:3b`, `temperature=0.0`) achieved **0/7 (0.0%)** full reference matches (`3/16` result-set match unchanged), with **0/0** regression denominator (`rate: null`). |
| **Historical Iterations (`v1`–`v3`)** | `03_result_aware_verification.py`, `_v2.py`, `_v3.py` + matching JSONs | Preserved as audit/debugging artifacts (`v1`: `6/9` detection; `v2`: `9/9` detection inflated by `SELECT` output aliases; `v3`: `7/9` detection after excluding `SELECT` aliases, plus a `0/3` rewrite probe on initially matching queries). |

### Detailed Benchmark & Evaluation Notes

#### 1. PostgreSQL B-Tree & Buffer Benchmarks (`experiments/01_btree_indexing_benchmarks.py`)
Measured with `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` over 500,000 rows in `fact_transactions`:

| Query Workload | Unindexed Exec | Indexed Exec | Planning Time | Post-Index Buffers |
| :--- | :--- | :--- | :--- | :--- |
| Range filter (`2024-01-01` to `2024-06-30`) | `38.262 ms` | `38.000 ms` | `0.380 ms → 0.266 ms` | `4,607` hit / `228` read |
| Aggregated join (`segment = 'Enterprise'`) | `159.349 ms` | `153.876 ms` | `7.594 ms → 0.787 ms` | `4,791` hit / `3` read |

- **Range filter takeaway:** A 6-month window covers roughly one-sixth (~16.7%) of the 3-year range with warm heap pages already in shared buffers, keeping execution near ~38 ms while reading `228` index blocks on the indexed run.
- **Aggregated join takeaway:** Updating statistics and indexing cuts planning overhead from `7.594 ms` to `0.787 ms` (~9.6x), while grouping and aggregation over large row sets still dominate runtime.

#### 2. Metadata Graph Traversal (`experiments/02_graph_vs_flat_schema_search.py`)
- Live schema hydration builds a directed graph of schema, table, and column nodes with `HAS_TABLE`, `HAS_COLUMN`, and `FOREIGN_KEY` edges (`19` nodes on the warehouse graph; shortest join paths resolved via BFS).
- Synthetic graphs up to **4,820 vertices** and **5,598 edges** run in roughly **~1.1–1.2 ms** in Python, reflecting linear $O(V + E)$ traversal.

#### 3. Outlier Detection on Skewed Data (`experiments/03_anomaly_detection_evaluation.py`)
On **50,000 rows** with **4% (`2,000`)** injected extreme spikes over an exponential distribution (`scale = 350.0`):

| Detector | Precision | Recall | F1-Score | False Positive Rate | Flagged Rows |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Z-Score (`\|z\| > 3.0`)** | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `2,000` |
| **Isolation Forest (`contamination=0.04`)** | `0.9985` | `0.9985` | `0.9985` | `0.0001` | `2,000` |
| **IQR Fence (`1.5x`)** | `0.5359` | `1.0000` | `0.6978` | `0.0361` | `3,732` |

In `bio_research` `IC50` measurements, right-skewed distributions make pure magnitude thresholds prone to confusing valid extreme potency/activity values with recording errors.

#### 4. Schema Context, Verification & Single-Pass Repair (`experiments/03_result_aware_verification_final.py`)
Evaluated on **16 standardized `bio_research` questions** using `qwen2.5-coder:3b` (`temperature=0.0`) against the frozen Experiment 02 scientific-context baseline (`experiments/results/02_graph_vs_flat_schema_search.json`):

- **Methodology & Evaluation Criteria:** Candidate SQL is validated for read-only AST safety, checked against graph-derived table/column ownership and foreign keys (with `SELECT` output aliases excluded from missing-column checks), checked for domain/result conditions, executed against PostgreSQL, and evaluated via multiset result comparison alongside outcome categories (`match`, `semantic_mismatch`, `execution_failure`, `reference_output_discrepancy`, `reference_ambiguity`, `output_contract_mismatch`).
- **Consolidated Final Results (`03_result_aware_verification_final.json`):**
  - **Error Detection:** `7/9` (`77.78%`) of adjudicated semantic/execution errors flagged.
  - **False Positives:** `0/5` (`0.0%`) on the adjudicated valid/faithful query subset.
  - **Single-Pass Repair:** `0/7` (`0.0%`) flagged errors achieved a full reference match after one repair pass; baseline vs. post-repair counts remained `3/16` result-set match, `5/16` semantic agreement, and `5/16` output-contract agreement.
  - **Regression:** `0/0` (`rate: null`) — no regressions were observed in evaluated repair cases, though regression risk remains unquantified when no initially matching queries enter the repair pass.
- **Safe Claims & Limitations:**
  - Detection (`7/9`) and repair (`0/7` full reference matches) describe this 16-question `bio_research` benchmark and one-shot `qwen2.5-coder:3b` setup (`temperature=0.0`); `0/7` shows limits of single-pass repair here rather than proving a model cannot repair SQL in general, and `0/5` on a small valid subset is not a general false-positive rate.
  - A verifier can identify errors much more reliably than a compact `3B` model repairs them in one pass—especially on multi-join or multi-step aggregations (such as computing per-assay `IC50` means before spread).

---

## Reproducibility Audit & Portfolio Evidence

### Reproducibility Audit & Naming Notes
- **Consolidated Final Run Audited:** `experiments/03_result_aware_verification_final.py` and `experiments/results/03_result_aware_verification_final.json` were verified (`experiment: 03_result_aware_verification_final`, `baseline_source: experiments\results\02_graph_vs_flat_schema_search.json`, `schema: bio_research`, `model: qwen2.5-coder:3b`, `temperature: 0.0`, `per_question` length `16`).
- **Filename Numbering vs. Portfolio Labels:** The anomaly evaluation script and output JSON use `experiments/03_anomaly_detection_evaluation.py` and `experiments/results/03_anomaly_benchmark.json` while sitting first in the consolidated portfolio table; `experiments/01_btree_indexing_benchmarks.py` and `experiments/results/01_btree_benchmark.json` are separate storage/indexing benchmarks; `experiments/results/02_graph_search_benchmark.json` and `experiments/results/mismatches_only.json` are auxiliary/diagnostic artifacts.
- **Historical vs. Final Separation:** `v1`, `v2`, and `v3` remain untouched as historical records; results from `v3` (including its `7/9` post-alias-fix detection and `0/3` rewrite probe) are kept distinct from the consolidated final run.

### Selected Failure & Verification Examples + Individual Contributions
- **Representative Failure Modes:**
  - **Missing joins & column ownership:** Queries needing columns from related tables (such as joining assay and bioactivity tables for document/assay counts) fail or mis-aggregate when joins or column qualifiers are missing.
  - **`SELECT` aliases vs. missing columns (`v2` → `v3`):** Treating `SELECT` output aliases as missing database columns inflated `v2` detection to `9/9`; excluding `SELECT` aliases prevented false structural flags on output aliases and yielded `7/9` detection in `v3` and the consolidated final run.
  - **Multi-step scientific aggregations:** Questions requiring per-assay `IC50` means before computing spread across assays remain challenging for single-pass repair on a `3B` model.
- **Individual Contributions:** Designed and ran the experiment scripts across `experiments/`, diagnosed alias and join/aggregation issues across `v1`–`v3`, consolidated the final verification script and result output, audited reproducibility across scripts and JSON files, and scoped claims honestly to an engineering research prototype.

---

## Repository Layout & Local Execution

### Repository Structure
```text
DataTrust/
├── .streamlit/
│   └── config.toml                                    # Cobalt & Ochre theme configuration
├── config/
│   └── settings.py                                   # Environment & database/Ollama settings
├── docs/
│   └── media/                                        # Walkthrough video & module screenshots
├── experiments/
│   ├── 01_btree_indexing_benchmarks.py               # PostgreSQL EXPLAIN/BUFFERS benchmark
│   ├── 02_graph_vs_flat_schema_search.py             # Graph BFS/DFS & flat vs. scientific SQL eval
│   ├── 03_anomaly_detection_evaluation.py            # Skewed/outlier anomaly evaluation
│   ├── 03_result_aware_verification.py               # Verification & repair v1 (historical)
│   ├── 03_result_aware_verification_v2.py            # Verification & repair v2 (historical)
│   ├── 03_result_aware_verification_v3.py            # Verification & repair v3 + probe (historical)
│   ├── 03_result_aware_verification_final.py         # Consolidated final verification & repair
│   └── results/                                      # Saved JSON benchmark & experiment outputs
├── src/
│   ├── graph_discovery/
│   │   └── metadata_graph.py                         # Property graph, BFS/DFS & similarity
│   ├── ml_intelligence/
│   │   └── anomaly_detector.py                       # Spike injection & anomaly detectors
│   ├── query_engine/
│   │   └── nl_to_sql.py                              # Graph context, Ollama/fallback & sqlglot guard
│   ├── storage_engine/
│   │   ├── schema.py                                 # Schema DDL initialization
│   │   └── seeder.py                                 # Synthetic & benchmark data seeder
│   └── ui/
│       └── app.py                                    # Streamlit sidebar telemetry workbench
├── tests/
│   └── test_core_foundations.py                      # Pytest unit & guardrail checks
├── .env.example
├── pyproject.toml
├── requirements.txt
└── README.md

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