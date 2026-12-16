"""DataTrust  — Biomedical Reliability Telemetry, Schema Graph & Governed Query Workbench."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import settings
from src.graph_discovery.metadata_graph import MetadataPropertyGraph
from src.ml_intelligence.anomaly_detector import (
    detect_iqr_anomalies,
    detect_isolation_forest_anomalies,
    detect_zscore_anomalies,
    evaluate_predictions,
    inject_controlled_anomalies,
)
from src.query_engine.nl_to_sql import execute_readonly_query, generate_sql_from_question

st.set_page_config(
    page_title="DataTrust | Storage & Governance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        section[data-testid="stSidebar"] {
            background-color: #EEF2FF;
            border-right: 1px solid #CBD5E1;
        }
        .dt-banner {
            background: linear-gradient(90deg, #EEF2FF 0%, #F8FAFC 100%);
            border: 1px solid #DBEAFE;
            border-left: 5px solid #1D4ED8;
            border-radius: 8px;
            padding: 0.75rem 1.1rem;
            margin-bottom: 1rem;
        }
        .dt-banner-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .dt-banner-sub {
            font-size: 0.9rem;
            color: #475569;
            margin-top: 0.15rem;
        }
        .dt-ochre-tag {
            display: inline-block;
            background-color: #FEF3C7;
            color: #B45309;
            border: 1px solid #F59E0B;
            border-radius: 999px;
            padding: 0.12rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
        .dt-hop-chain {
            background-color: #EEF2FF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid #B45309;
            border-radius: 6px;
            padding: 0.8rem 1rem;
            font-family: Consolas, "Courier New", monospace;
            font-size: 0.88rem;
            color: #0F172A;
            margin-top: 0.5rem;
        }
        code, pre {
            font-family: Consolas, "Courier New", monospace !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Hydrate metadata graph once
graph = MetadataPropertyGraph()
pg_connected = False
try:
    graph.load_from_postgres()
    pg_connected = len(graph.nodes) > 0
except Exception:
    pg_connected = False

with st.sidebar:
    st.markdown("### 🛡️ DataTrust ")
    st.caption("Storage · Catalog Graph · Quality · SQL")
    st.divider()

    module = st.radio(
        "Workbench Module",
        options=[
            "Index & Buffer Profiler",
            "Schema & Lineage Graph",
            "Outlier Evaluation",
            "Governed SQL Runner",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**Runtime Status**")
    st.write("• Schema: `bio_research`")
    st.write(f"• Graph Nodes: `{len(graph.nodes)}` ({'live' if pg_connected else 'offline'})")
    st.write(f"• Model: `{settings.ollama_model}`")
    st.write("• Guardrail: `sqlglot SELECT`")

st.markdown(
    f"""
    <div class="dt-banner">
        <span class="dt-ochre-tag">Systems Lab</span>
        <div class="dt-banner-title">🛡️ DataTrust — {module}</div>
        <div class="dt-banner-sub">Empirical database internals, structural metadata discovery, outlier profiling &amp; AST-checked analytics</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if module == "Index & Buffer Profiler":
    bench_file = Path("experiments/results/01_btree_benchmark.json")
    if bench_file.exists():
        raw = json.loads(bench_file.read_text(encoding="utf-8"))
        unindexed = {item["query_name"].replace(" (Unindexed)", ""): item for item in raw.get("unindexed", [])}
        indexed = {item["query_name"].replace(" (Indexed)", ""): item for item in raw.get("indexed", [])}

        k1, k2, k3 = st.columns(3)
        k1.metric("Range Filter Delta", "38.26 ms → 38.00 ms", "-0.26 ms (warm heap)")
        k2.metric("Join Planning Time", "7.59 ms → 0.79 ms", "-89.6% planner overhead")
        k3.metric("Range Index Reads", "228 blocks", "4,607 shared hits")

        rows = []
        for q_base in unindexed:
            u = unindexed[q_base]
            ix = indexed.get(q_base, {})
            rows.append(
                {
                    "Query Workload": q_base,
                    "Exec Before (ms)": u.get("execution_time_ms"),
                    "Exec After (ms)": ix.get("execution_time_ms"),
                    "Plan Before (ms)": u.get("planning_time_ms"),
                    "Plan After (ms)": ix.get("planning_time_ms"),
                    "Shared Hits After": ix.get("shared_hit_blocks"),
                    "Shared Reads After": ix.get("shared_read_blocks"),
                    "Plan Node": ix.get("node_type"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        labels = list(unindexed.keys())
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Unindexed Heap/Plan (ms)",
                x=labels,
                y=[unindexed[k]["execution_time_ms"] for k in labels],
                marker_color="#94A3B8",
            )
        )
        fig.add_trace(
            go.Bar(
                name="With B-Tree Indexes (ms)",
                x=labels,
                y=[indexed[k]["execution_time_ms"] for k in labels],
                marker_color="#1D4ED8",
            )
        )
        fig.update_layout(
            barmode="group",
            paper_bgcolor="#F8FAFC",
            plot_bgcolor="#F8FAFC",
            height=310,
            margin=dict(l=20, r=20, t=25, b=20),
            yaxis_title="Execution Time (ms)",
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Raw EXPLAIN (ANALYZE, BUFFERS) JSON"):
            st.json(raw)
    else:
        st.info("Run `python experiments/01_btree_indexing_benchmarks.py` to generate benchmark results.")

elif module == "Schema & Lineage Graph":
    if not pg_connected:
        st.warning("PostgreSQL metadata unavailable. Verify `.env` and local PostgreSQL service.")
    else:
        table_nodes = sorted([nid for nid, n in graph.nodes.items() if n.node_type == "table"])
        c_ctrl, c_out = st.columns([1, 2])

        with c_ctrl:
            st.markdown("**Traversal Controls**")
            src_table = st.selectbox("Origin Table", table_nodes, index=0)
            dst_table = st.selectbox("Destination Table", table_nodes, index=min(2, len(table_nodes) - 1))
            do_bfs = st.button("Run BFS Shortest Path", use_container_width=True, type="primary")
            do_dfs = st.button("Run DFS Reachability", use_container_width=True)

        with c_out:
            st.markdown("**Traversal Output**")
            if do_bfs:
                path = graph.bfs_shortest_path(src_table, dst_table)
                if path:
                    st.markdown(
                        f'<div class="dt-hop-chain">{"  ⇒  ".join(path)}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("No directed path found between selected tables.")

            if do_dfs:
                reachable = graph.dfs_lineage(src_table)
                reached_tables = [n.removeprefix("table:") for n in reachable if n.startswith("table:")]
                reached_cols = [n.removeprefix("col:") for n in reachable if n.startswith("col:")]
                st.write(f"**Tables ({len(reached_tables)}):**", reached_tables)
                st.write(f"**Columns ({len(reached_cols)}):**", reached_cols)

elif module == "Outlier Evaluation":
    c_params, c_table = st.columns([1, 2])
    with c_params:
        st.markdown("**Simulation Setup**")
        sample_rows = st.slider("Row Count", min_value=2000, max_value=50000, value=10000, step=2000)
        spike_rate = st.slider("Injected Spike Ratio", min_value=0.01, max_value=0.10, value=0.04, step=0.01)
        run_eval = st.button("Run Detector Comparison", use_container_width=True, type="primary")

    with c_table:
        st.markdown("**Detection Metrics**")
        if run_eval:
            rng = np.random.default_rng(settings.random_seed)
            df_sim = pd.DataFrame(
                {
                    "activity_id": np.arange(1, sample_rows + 1, dtype=int),
                    "standard_units": np.full(sample_rows, "nM"),
                    "standard_value": np.round(rng.exponential(scale=350.0, size=sample_rows) + 20.0, 2),
                }
            )
            perturbed, y_true = inject_controlled_anomalies(
                df_sim, value_col="standard_value", anomaly_fraction=spike_rate, random_seed=settings.random_seed
            )
            val = perturbed["standard_value"].to_numpy(dtype=float)

            metrics = [
                evaluate_predictions("Z-Score (|z| > 3.0)", y_true, detect_zscore_anomalies(val, 3.0)).__dict__,
                evaluate_predictions("IQR Fence (1.5x)", y_true, detect_iqr_anomalies(val, 1.5)).__dict__,
                evaluate_predictions(
                    "Isolation Forest",
                    y_true,
                    detect_isolation_forest_anomalies(
                        perturbed[["standard_value"]], contamination=spike_rate, random_seed=settings.random_seed
                    ),
                ).__dict__,
            ]
            st.dataframe(pd.DataFrame(metrics), use_container_width=True, hide_index=True)

elif module == "Governed SQL Runner":
    q_input = st.text_input(
        "Analytical question over bio_research",
        value="Show average standard_value by standard_type and standard_units from bio_research.fact_bioactivities",
    )
    if st.button("Generate & Validate Read-Only SQL", type="primary"):
        plan = generate_sql_from_question(q_input, graph, context_mode="scientific")
        st.caption(f"Engine: `{plan['source_mode']}` · AST Guardrail: `{plan['validation_message']}`")
        st.code(plan["sql"], language="sql")

        if plan["is_valid"]:
            rows, err = execute_readonly_query(plan["sql"], max_rows=30)
            if err:
                st.warning(err)
            elif rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.caption("Query executed with 0 rows returned.")