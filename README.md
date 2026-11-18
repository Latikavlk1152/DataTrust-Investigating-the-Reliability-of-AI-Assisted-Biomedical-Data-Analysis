<div align="center">

# DataTrust 2.0
### An Intelligent Data Discovery, Quality, and Knowledge Graph Platform

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Machine Learning](https://img.shields.io/badge/AI-Anomaly_Detection_%26_Graph_AI-10B981?style=for-the-badge)](#)
[![Local LLM](https://img.shields.io/badge/Local_LLM-Ollama-000000?style=for-the-badge)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

*Bridging Database Internals, Graph Algorithms, Statistical Anomaly Detection, and Local LLM Querying for Autonomous Enterprise Data Governance.*

[Research Motivation](#-research-motivation--problem-statement) • [System Architecture](#-system-architecture) • [CS Foundations & Experiments](#-computer-science-foundations--experimental-benchmarks) • [Project Structure](#-repository-structure) • [Quickstart](#-local-setup--execution)

</div>

---

## 🎯 Research Motivation & Problem Statement

In modern data-intensive organizations, business analysts and researchers face a severe bottleneck: **data fragmentation and tribal schema knowledge**. Even when data is centralized in relational warehouses, non-technical users depend heavily on database engineers to locate relevant tables, verify data freshness and quality, understand implicit foreign-key joins across schemas, and write valid SQL.

**DataTrust 2.0** addresses a fundamental question at the intersection of **Data Engineering** and **Artificial Intelligence**:
> *How can we engineer an intelligent data infrastructure that automatically profiles data quality, discovers semantic relationships across fragmented schemas, and enables verifiable natural-language querying without exposing sensitive enterprise data to external cloud APIs?*

---

## 🏗️ System Architecture

DataTrust is organized into four modular layers separating physical storage mechanics from graph-based knowledge representation and machine learning inference:

```mermaid
flowchart TD
    subgraph Sources["1. Heterogeneous Data Sources"]
        S1["PostgreSQL 16 Relational Warehouse"]
        S2["CSV / JSON Ingestion Feeds"]
    end

    subgraph Storage["2. Storage & Database Internals Layer"]
        DB["Normalized Star/Snowflake Schemas<br/>Composite B-Tree Indexes & Query Planner"]
    end

    subgraph Knowledge["3. Knowledge & Graph Discovery Layer"]
        KG["Directed Metadata Property Graph<br/>Adjacency Lists · BFS/DFS Traversal · Entity Matching"]
    end

    subgraph AI["4. AI & Statistical Intelligence Layer"]
        AD["Data Quality Anomaly Detector<br/>(Z-Score Baselines vs. Isolation Forest)"]
        NLQ["Governed Text-to-SQL Engine<br/>(Context Retrieval + AST Read-Only Guardrails)"]
    end

    subgraph UI["5. Self-Service Analytics & Experiment Suite"]
        APP["Streamlit Discovery & Query Workbench"]
        EXP["Reproducible Benchmark Notebooks"]
    end

    Sources --> Storage
    Storage --> Knowledge
    Knowledge --> AI
    Storage --> AD
    AI --> APP
    Storage & Knowledge & AI --> EXP
```

---

## 🔬 Computer Science Foundations & Experimental Benchmarks

Rather than treating database engines and ML libraries as black boxes, **DataTrust** explicitly implements and empirically benchmarks core Computer Science foundations:

| Domain | Theoretical Foundation | Practical Implementation & Benchmark in DataTrust |
| :--- | :--- | :--- |
| **Database Internals** | Relational Algebra, B-Tree Indexing, Page/Buffer Management | **`01_btree_indexing_benchmarks`**: Measures query latency and shared buffer block hits via `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` across 500,000+ rows before and after composite B-Tree indexing. |
| **Algorithms & Graph Theory** | Hash Tables ($O(1)$ lookup), Directed Graphs, BFS/DFS ($O(V + E)$), Greedy Matching | **`02_graph_vs_flat_schema_search`**: Models tables, columns, and inferred foreign keys as a directed property graph; benchmarks graph traversal + semantic cosine similarity against linear flat-catalog scans. |
| **Statistics & Machine Learning** | Distribution Profiling, Z-Score / IQR Baselines, Isolation Forests | **`03_anomaly_detection_evaluation`**: Evaluates statistical thresholds against unsupervised Isolation Forests on controlled synthetic drift (missing-value spikes, distribution shifts), measuring Precision, Recall, and F1-score. |
| **Linear Algebra & NLP** | Vector Embeddings, Cosine Similarity, AST Validation | **`04_nl_to_sql_accuracy_eval`**: Benchmarks execution accuracy and read-only safety enforcement of graph-grounded local LLM SQL generation against ground-truth reference queries. |

---

## 📂 Repository Structure

```text
DataTrust/
├── config/
│   ├── __init__.py
│   └── settings.py                  # Pydantic environment & database configuration
├── data/
│   ├── raw/                         # Raw ingestion datasets (.gitkeep)
│   └── synthetic_anomalies/         # Controlled ground-truth anomaly datasets (.gitkeep)
├── docs/
│   └── ARCHITECTURE.md              # Detailed relational schema, ER model, and algorithm specs
├── experiments/
│   ├── results/                     # Benchmark JSON outputs & evaluation plots (.gitkeep)
│   ├── 01_btree_indexing_benchmarks.py
│   ├── 02_graph_vs_flat_schema_search.py
│   └── 03_anomaly_detection_evaluation.py
├── src/
│   ├── __init__.py
│   ├── storage_engine/              # PostgreSQL DDL, synthetic data generator, EXPLAIN ANALYZE runner
│   │   └── __init__.py
│   ├── graph_discovery/             # Adjacency-list metadata graph, BFS/DFS traversal, entity linker
│   │   └── __init__.py
│   ├── ml_intelligence/             # Statistical & Isolation Forest data quality anomaly detectors
│   │   └── __init__.py
│   ├── query_engine/                # Semantic context retriever, local LLM Text-to-SQL, AST guardrails
│   │   └── __init__.py
│   └── ui/                          # Streamlit interactive discovery & querying dashboard
│       └── app.py
├── tests/
│   ├── __init__.py
│   └── test_core_foundations.py     # Unit tests for graph traversal, SQL guardrails & anomaly scoring
├── .env.example
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## 🚀 Local Setup & Execution

### 1. Prerequisites
* **Python 3.11+**
* **PostgreSQL 16** running locally
* **[Ollama](https://ollama.com/)** installed locally (`ollama pull qwen2.5-coder:3b`)

### 2. Installation
```bash
git clone https://github.com/<your-username>/DataTrust.git
cd DataTrust
python -m venv .venv
```

Activate the environment and install dependencies:
```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Configure environment variables:
```powershell
Copy-Item .env.example .env
# Edit .env with your local PostgreSQL credentials
```

### 3. Run Unit Tests
```powershell
pytest
```

### 4. Launch Workbench (Once Modules Are Implemented)
```powershell
streamlit run src/ui/app.py
```

---

## 🗺️ Incremental Development Plan

- [x] **Milestone 0 — Repository Architecture & Reproducibility Harness:** Modular package layout, configuration management, dependency locking, and test suite setup.
- [ ] **Milestone 1 — Storage Engine & B-Tree Internals:** Relational star schema in PostgreSQL 16, 500k-row synthetic data generator, and `EXPLAIN (ANALYZE, BUFFERS)` indexing benchmark.
- [ ] **Milestone 2 — Metadata Property Graph & Entity Discovery:** Adjacency-list graph representation, BFS/DFS relationship pathfinding, and column-level similarity/link prediction.
- [ ] **Milestone 3 — Intelligent Data Quality & Anomaly Detection:** Statistical baseline profiler vs. Isolation Forest anomaly detector with Precision/Recall evaluation.
- [ ] **Milestone 4 — Graph-Grounded NL-to-SQL & Streamlit Workbench:** Local LLM query generation, AST read-only guardrails, and self-service discovery UI.

---

<div align="center">
  <sub>Developed by Latika Vijay Kumare • Engineered for Reproducible Data Science & Intelligent Data Systems</sub>
</div>
