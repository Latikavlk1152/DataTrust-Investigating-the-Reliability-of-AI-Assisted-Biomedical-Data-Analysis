"""Experiment 01: B-Tree Indexing & PostgreSQL Buffer/Page Scan Benchmarks."""

import json
from pathlib import Path
from sqlalchemy import create_engine, text
from config.settings import settings


def run_explain_analyze(conn, query_name: str, sql: str) -> dict:
    """Execute EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) and return performance metrics."""
    explain_sql = f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}"
    result = conn.execute(text(explain_sql)).scalar()
    plan = result[0]["Plan"]

    return {
        "query_name": query_name,
        "execution_time_ms": plan.get("Actual Total Time"),
        "planning_time_ms": result[0].get("Planning Time"),
        "shared_hit_blocks": plan.get("Shared Hit Blocks", 0),
        "shared_read_blocks": plan.get("Shared Read Blocks", 0),
        "node_type": plan.get("Node Type"),
    }


def run_vacuum_analyze(engine, table_fqn: str) -> None:
    """Run VACUUM ANALYZE outside any transaction block using AUTOCOMMIT."""
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as autocommit_conn:
        autocommit_conn.execute(text(f"VACUUM ANALYZE {table_fqn};"))


def benchmark_storage_engine() -> None:
    engine = create_engine(settings.database_url)

    q_range = (
        "SELECT * FROM core_dw.fact_transactions "
        "WHERE tx_timestamp >= '2024-01-01' AND tx_timestamp <= '2024-06-30';"
    )
    q_join = """
        SELECT c.region, p.category, SUM(t.amount) as total_sales
        FROM core_dw.fact_transactions t
        JOIN core_dw.dim_customers c ON t.customer_id = c.customer_id
        JOIN core_dw.dim_products p ON t.product_id = p.product_id
        WHERE c.segment = 'Enterprise'
        GROUP BY c.region, p.category;
    """

    print("=== Phase A: Benchmarking WITHOUT Custom Indexes (Heap Scans) ===")
    with engine.connect() as conn:
        conn.execute(text("DROP INDEX IF EXISTS core_dw.idx_fact_tx_timestamp;"))
        conn.execute(text("DROP INDEX IF EXISTS core_dw.idx_dim_cust_segment;"))
        conn.execute(text("DROP INDEX IF EXISTS core_dw.idx_fact_cust_prod;"))
        conn.commit()

    run_vacuum_analyze(engine, "core_dw.fact_transactions")
    run_vacuum_analyze(engine, "core_dw.dim_customers")

    with engine.connect() as conn:
        unindexed_metrics = [
            run_explain_analyze(conn, "Range Filter (Unindexed)", q_range),
            run_explain_analyze(conn, "Aggregated Join (Unindexed)", q_join),
        ]

    print(json.dumps(unindexed_metrics, indent=2))

    print("\n=== Phase B: Creating Composite & Targeted B-Tree Indexes ===")
    with engine.connect() as conn:
        conn.execute(
            text("CREATE INDEX idx_fact_tx_timestamp ON core_dw.fact_transactions (tx_timestamp);")
        )
        conn.execute(
            text("CREATE INDEX idx_dim_cust_segment ON core_dw.dim_customers (segment);")
        )
        conn.execute(
            text(
                "CREATE INDEX idx_fact_cust_prod ON core_dw.fact_transactions (customer_id, product_id);"
            )
        )
        conn.commit()

    run_vacuum_analyze(engine, "core_dw.fact_transactions")
    run_vacuum_analyze(engine, "core_dw.dim_customers")
    print("B-Tree indexes created successfully.")

    print("\n=== Phase C: Benchmarking WITH B-Tree Indexes ===")
    with engine.connect() as conn:
        indexed_metrics = [
            run_explain_analyze(conn, "Range Filter (Indexed)", q_range),
            run_explain_analyze(conn, "Aggregated Join (Indexed)", q_join),
        ]

    print(json.dumps(indexed_metrics, indent=2))

    results_dir = Path("experiments/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    output_path = results_dir / "01_btree_benchmark.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {"unindexed": unindexed_metrics, "indexed": indexed_metrics},
            f,
            indent=2,
        )

    print(f"\nSaved benchmark results to {output_path}")


if __name__ == "__main__":
    benchmark_storage_engine()