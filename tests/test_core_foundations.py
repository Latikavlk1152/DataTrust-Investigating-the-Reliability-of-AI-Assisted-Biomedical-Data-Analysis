"""Verification tests for DataTrust 2.0 foundations, graph, anomalies, and SQL guardrails."""

import numpy as np
import pandas as pd

from config.settings import settings
from src.graph_discovery.metadata_graph import GraphEdge, GraphNode, MetadataPropertyGraph
from src.ml_intelligence.anomaly_detector import (
    detect_zscore_anomalies,
    evaluate_predictions,
    inject_controlled_anomalies,
)
from src.query_engine.nl_to_sql import validate_readonly_sql_ast


def test_default_settings_loaded() -> None:
    assert settings.postgres_port == 5432
    assert settings.random_seed == 42
    assert "postgresql+psycopg2://" in settings.database_url


def test_bfs_shortest_path_and_dfs_lineage() -> None:
    graph = MetadataPropertyGraph()
    graph.add_node(GraphNode("t1", "table", "orders"))
    graph.add_node(GraphNode("t2", "table", "order_items"))
    graph.add_node(GraphNode("t3", "table", "invoices"))
    graph.add_node(GraphNode("t4", "table", "isolated_dim"))

    graph.add_edge(GraphEdge("t1", "t2", "FOREIGN_KEY"))
    graph.add_edge(GraphEdge("t2", "t3", "FOREIGN_KEY"))

    assert graph.bfs_shortest_path("t1", "t3") == ["t1", "t2", "t3"]
    assert graph.bfs_shortest_path("t1", "t4") == []
    assert graph.dfs_lineage("t1") == ["t1", "t2", "t3"]


def test_sql_ast_guardrail_blocks_mutations() -> None:
    allowed = validate_readonly_sql_ast("SELECT tx_id, amount FROM core_dw.fact_transactions LIMIT 10;")
    assert allowed.is_valid is True

    blocked_drop = validate_readonly_sql_ast("DROP TABLE core_dw.fact_transactions;")
    assert blocked_drop.is_valid is False

    blocked_delete = validate_readonly_sql_ast("DELETE FROM core_dw.fact_transactions WHERE tx_id = 1;")
    assert blocked_delete.is_valid is False


def test_anomaly_detection_recovers_injected_spikes() -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"amount": rng.normal(loc=100.0, scale=10.0, size=2000)})
    perturbed, y_true = inject_controlled_anomalies(df, amount_col="amount", anomaly_fraction=0.05, random_seed=42)
    preds = detect_zscore_anomalies(perturbed["amount"].to_numpy(), threshold=3.0)
    metrics = evaluate_predictions("zscore", y_true, preds)
    assert metrics.recall >= 0.95