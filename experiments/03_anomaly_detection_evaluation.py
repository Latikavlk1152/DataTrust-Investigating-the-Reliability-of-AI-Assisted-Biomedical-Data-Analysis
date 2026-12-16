"""Experiment 01 / 03: Biomedical Measurement Quality & Recording-Error Detection."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from config.settings import settings
from src.ml_intelligence.anomaly_detector import (
    detect_iqr_anomalies,
    detect_isolation_forest_anomalies,
    detect_zscore_anomalies,
    evaluate_predictions,
    inject_controlled_recording_errors,
    persist_perturbations,
)
from src.storage_engine.schema import RESEARCH_SCHEMA


def load_bioactivity_observations(standard_type: str | None = "IC50") -> pd.DataFrame:
    """Load non-null numeric bioactivity rows from bio_research without altering source data."""
    engine = create_engine(settings.database_url)
    base_sql = f"""
        SELECT
            f.activity_id,
            f.assay_chembl_id,
            a.document_chembl_id,
            a.assay_type,
            f.standard_type,
            f.standard_value,
            f.standard_units,
            f.data_validity_comment
        FROM {RESEARCH_SCHEMA}.fact_bioactivities f
        JOIN {RESEARCH_SCHEMA}.dim_assays a
          ON f.assay_chembl_id = a.assay_chembl_id
        WHERE f.standard_value IS NOT NULL
    """
    params: dict[str, object] = {}
    if standard_type:
        base_sql += " AND f.standard_type = :std_type"
        params["std_type"] = standard_type
    base_sql += " ORDER BY f.activity_id;"

    with engine.connect() as conn:
        df = pd.read_sql(text(base_sql), conn, params=params)

    if df.empty and standard_type is not None:
        return load_bioactivity_observations(standard_type=None)
    return df


def run_experiment(
    standard_type: str | None = "IC50",
    error_fraction: float = 0.05,
    scale_factor: float = 1000.0,
) -> None:
    engine = create_engine(settings.database_url)
    base_df = load_bioactivity_observations(standard_type=standard_type)
    if base_df.empty:
        raise RuntimeError("No non-null standard_value rows found in bio_research.fact_bioactivities.")

    run_id = f"chembl_{(standard_type or 'all').lower()}_{uuid4().hex[:8]}"
    perturbed_df, y_true, perturbation_records = inject_controlled_recording_errors(
        base_df,
        value_col="standard_value",
        unit_col="standard_units",
        error_fraction=error_fraction,
        scale_factor=scale_factor,
        random_seed=settings.random_seed,
        injection_run_id=run_id,
    )
    persisted_count = persist_perturbations(engine, perturbation_records, clear_run_first=True)

    vals = perturbed_df["standard_value"].to_numpy(dtype=float)
    has_chembl_flag = (
        perturbed_df["data_validity_comment"].notna()
        & (perturbed_df["data_validity_comment"].astype(str).str.strip() != "")
    ).to_numpy(dtype=bool)

    clipped_vals = np.maximum(vals, 0.0)
    features = pd.DataFrame(
        {
            "standard_value": vals,
            "log1p_standard_value": np.log1p(clipped_vals),
        }
    )

    n_rows = len(perturbed_df)
    injected_count = int(np.sum(y_true))
    oracle_contamination = round(injected_count / n_rows, 4) if n_rows > 0 else 0.05

    contamination_configs = [
        ("A - Oracle-matched", oracle_contamination),
        ("B - Fixed (0.05)", 0.05),
        ("C - Fixed (0.10)", 0.10),
    ]

    results = [
        asdict(
            evaluate_predictions(
                "Z-Score (|z| > 3.0)",
                y_true,
                detect_zscore_anomalies(vals, threshold=3.0),
                contamination_setting=None,
                has_chembl_flag=has_chembl_flag,
            )
        ),
        asdict(
            evaluate_predictions(
                "IQR Fence (1.5x)",
                y_true,
                detect_iqr_anomalies(vals, k=1.5),
                contamination_setting=None,
                has_chembl_flag=has_chembl_flag,
            )
        ),
    ]

    for config_label, contam in contamination_configs:
        preds = detect_isolation_forest_anomalies(
            features,
            contamination=contam,
            random_seed=settings.random_seed,
        )
        results.append(
            asdict(
                evaluate_predictions(
                    f"Isolation Forest [{config_label}]",
                    y_true,
                    preds,
                    contamination_setting=contam,
                    has_chembl_flag=has_chembl_flag,
                )
            )
        )

    cohort_label = standard_type or "ALL_TYPES"
    print(
        f"=== Biomedical Measurement Quality Benchmark ({cohort_label}, n={n_rows}, "
        f"injected_errors={injected_count}, pre_existing_chembl_flags={int(np.sum(has_chembl_flag))}) ==="
    )
    print("Features used for Isolation Forest: ['standard_value', 'log1p_standard_value']")
    print(f"Persisted {persisted_count} perturbation rows under injection_run_id={run_id}")
    for row in results:
        print(json.dumps(row))

    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "03_anomaly_benchmark.json"
    out_path.write_text(
        json.dumps(
            {
                "schema": RESEARCH_SCHEMA,
                "standard_type": cohort_label,
                "injection_run_id": run_id,
                "sample_size": n_rows,
                "injected_errors": injected_count,
                "pre_existing_chembl_flags": int(np.sum(has_chembl_flag)),
                "persisted_perturbations": persisted_count,
                "isolation_forest_features": ["standard_value", "log1p_standard_value"],
                "metrics": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved anomaly benchmark to {out_path}")


if __name__ == "__main__":
    run_experiment()