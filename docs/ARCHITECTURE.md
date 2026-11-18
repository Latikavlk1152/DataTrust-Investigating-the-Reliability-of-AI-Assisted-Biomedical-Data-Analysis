# DataTrust 2.0 — System Architecture & Theoretical Foundations

## 1. Relational Data Warehouse Design
DataTrust models an enterprise multi-domain financial & operational warehouse designed to test indexing, join optimization, and schema discovery:
- `core_dw.dim_customers` (customer_id, client_ref, segment, region, registration_date)
- `core_dw.dim_products` (product_id, sku_code, category, unit_cost)
- `core_dw.fact_transactions` (tx_id, customer_id, product_id, tx_timestamp, amount, status)
- `governance.metadata_nodes` & `governance.quality_audit_logs`

## 2. Metadata Knowledge Graph Representation
- **Vertices ($V$):** Schemas, Tables, Columns, and Business Glossary Concepts.
- **Edges ($E$):** `HAS_COLUMN`, `FOREIGN_KEY_TO`, `CANDIDATE_MATCH` (weighted by hybrid lexical + distribution + embedding similarity).
- **Algorithms:**
  - **Shortest Join Path Discovery:** Breadth-First Search ($O(V + E)$) across foreign-key and high-confidence candidate edges to automatically synthesize multi-hop `JOIN` clauses.
  - **Impact & Lineage Analysis:** Depth-First Search ($O(V + E)$) to trace downstream dependencies when a source column exhibits quality drift.

## 3. Data Quality Anomaly Detection Methodology
Compares two paradigms on controlled synthetic perturbations:
1. **Parametric / Non-Parametric Statistical Baselines:** Rolling Z-Score ($|z| > 3$) and Interquartile Range (IQR) fences for univariate numerical drift and null-rate spikes.
2. **Unsupervised Machine Learning:** `IsolationForest` operating on multivariate feature vectors (transaction amount, velocity, null ratio, schema entropy) to detect contextual anomalies missed by univariate thresholds.
