"""Biomedical measurement quality anomaly detection comparing statistical and ML baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.storage_engine.schema import RESEARCH_SCHEMA


@dataclass
class AnomalyEvaluationResult:
    detector_name: str
    contamination_setting: float | None
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    flagged_count: int
    injected_errors_recovered: int
    unmodified_flagged_count: int
    chembl_flagged_captured: int
    unflagged_non_injected_flagged: int


def inject_controlled_recording_errors(
    df: pd.DataFrame,
    value_col: str = "standard_value",
    unit_col: str = "standard_units",
    error_fraction: float = 0.05,
    scale_factor: float = 1000.0,
    random_seed: int = 42,
    injection_run_id: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[dict[str, Any]]]:
    """Inject labeled recording/unit-scale errors into a copy of df.

    Excludes rows that already carry a ChEMBL data_validity_comment when selecting
    clean baseline candidates so injected error ground truth stays unambiguous.
    Returns (perturbed_df, y_true, perturbation_records).
    """
    rng = np.random.default_rng(random_seed)
    out = df.copy().reset_index(drop=True)
    n_rows = len(out)
    y_true = np.zeros(n_rows, dtype=int)

    if n_rows == 0:
        return out, y_true, []

    has_validity_flag = (
        out["data_validity_comment"].notna() & (out["data_validity_comment"].astype(str).str.strip() != "")
        if "data_validity_comment" in out.columns
        else pd.Series(False, index=out.index)
    )
    eligible_indices = out.index[out[value_col].notna() & (~has_validity_flag)].to_numpy()
    if len(eligible_indices) == 0:
        eligible_indices = out.index[out[value_col].notna()].to_numpy()

    if len(eligible_indices) == 0:
        return out, y_true, []

    n_errors = max(1, min(len(eligible_indices), int(round(len(eligible_indices) * error_fraction))))
    chosen_indices = rng.choice(eligible_indices, size=n_errors, replace=False)
    y_true[chosen_indices] = 1

    run_id = injection_run_id or f"run_{uuid4().hex[:10]}"
    perturbation_records: list[dict[str, Any]] = []

    for idx in chosen_indices:
        orig_val = float(out.loc[idx, value_col])
        orig_unit = out.loc[idx, unit_col] if unit_col in out.columns and pd.notna(out.loc[idx, unit_col]) else None
        mod_val = round(orig_val * scale_factor, 6)
        mod_unit = f"{orig_unit} [injected_{int(scale_factor)}x]" if orig_unit else f"scaled_{int(scale_factor)}x"

        out.loc[idx, value_col] = mod_val
        if unit_col in out.columns:
            out.loc[idx, unit_col] = mod_unit

        perturbation_records.append(
            {
                "activity_id": int(out.loc[idx, "activity_id"]),
                "perturbation_type": f"unit_scale_error_{int(scale_factor)}x",
                "original_value": orig_val,
                "modified_value": mod_val,
                "original_units": orig_unit,
                "modified_units": mod_unit,
                "injection_run_id": run_id,
                "is_injected_error": True,
            }
        )

    return out, y_true, perturbation_records


def persist_perturbations(
    engine: Engine,
    perturbation_records: list[dict[str, Any]],
    *,
    clear_run_first: bool = True,
) -> int:
    """Store controlled perturbation rows in bio_research.experiment_perturbations."""
    if not perturbation_records:
        return 0

    run_id = perturbation_records[0]["injection_run_id"]
    insert_sql = text(
        f"""
        INSERT INTO {RESEARCH_SCHEMA}.experiment_perturbations (
            activity_id,
            perturbation_type,
            original_value,
            modified_value,
            original_units,
            modified_units,
            injection_run_id,
            is_injected_error
        )
        VALUES (
            :activity_id,
            :perturbation_type,
            :original_value,
            :modified_value,
            :original_units,
            :modified_units,
            :injection_run_id,
            :is_injected_error
        );
        """
    )

    with engine.begin() as conn:
        if clear_run_first:
            conn.execute(
                text(f"DELETE FROM {RESEARCH_SCHEMA}.experiment_perturbations WHERE injection_run_id = :run_id;"),
                {"run_id": run_id},
            )
        conn.execute(insert_sql, perturbation_records)

    return len(perturbation_records)


def detect_zscore_anomalies(values: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """Flag rows where |z-score| > threshold. Returns binary array (1 = flagged, 0 = normal)."""
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std == 0.0:
        return np.zeros(len(arr), dtype=int)
    z_scores = np.abs((arr - mean) / std)
    return (z_scores > threshold).astype(int)


def detect_iqr_anomalies(values: np.ndarray, k: float = 1.5) -> np.ndarray:
    """Flag rows outside [Q1 - k*IQR, Q3 + k*IQR]. Returns binary array."""
    arr = np.asarray(values, dtype=float)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = float(q3 - q1)
    if iqr == 0.0:
        return np.zeros(len(arr), dtype=int)
    lower = float(q1) - k * iqr
    upper = float(q3) + k * iqr
    return ((arr < lower) | (arr > upper)).astype(int)


def detect_isolation_forest_anomalies(
    features: pd.DataFrame,
    contamination: float = 0.05,
    random_seed: int = 42,
) -> np.ndarray:
    """Fit IsolationForest on scaled numeric features. Returns binary array (1 = flagged)."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features.to_numpy(dtype=float))

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_seed,
        n_jobs=-1,
    )
    preds = model.fit_predict(x_scaled)
    return (preds == -1).astype(int)


def evaluate_predictions(
    detector_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    contamination_setting: float | None = None,
    has_chembl_flag: np.ndarray | None = None,
) -> AnomalyEvaluationResult:
    """Compute Precision, Recall, F1, False Positive Rate, and error/flag breakdowns."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    if has_chembl_flag is not None:
        chembl_flagged_captured = int(np.sum((y_pred == 1) & has_chembl_flag))
        unflagged_non_injected_flagged = int(np.sum((y_pred == 1) & (y_true == 0) & (~has_chembl_flag)))
    else:
        chembl_flagged_captured = 0
        unflagged_non_injected_flagged = fp

    return AnomalyEvaluationResult(
        detector_name=detector_name,
        contamination_setting=contamination_setting,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        false_positive_rate=round(fpr, 4),
        flagged_count=int(np.sum(y_pred == 1)),
        injected_errors_recovered=tp,
        unmodified_flagged_count=fp,
        chembl_flagged_captured=chembl_flagged_captured,
        unflagged_non_injected_flagged=unflagged_non_injected_flagged,
    )


def inject_controlled_anomalies(
    df: pd.DataFrame,
    amount_col: str = "amount",
    value_col: str | None = None,
    unit_col: str = "standard_units",
    anomaly_fraction: float | None = None,
    error_fraction: float = 0.05,
    scale_factor: float = 1000.0,
    random_seed: int = 42,
    injection_run_id: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compatibility wrapper returning (perturbed_df, y_true) for UI and foundation tests."""
    target_col = value_col or amount_col
    target_fraction = anomaly_fraction if anomaly_fraction is not None else error_fraction

    work_df = df.copy().reset_index(drop=True)
    added_temp_id = False
    if "activity_id" not in work_df.columns:
        work_df["activity_id"] = np.arange(1, len(work_df) + 1, dtype=int)
        added_temp_id = True

    perturbed_df, y_true, _ = inject_controlled_recording_errors(
        df=work_df,
        value_col=target_col,
        unit_col=unit_col,
        error_fraction=target_fraction,
        scale_factor=scale_factor,
        random_seed=random_seed,
        injection_run_id=injection_run_id,
    )

    if added_temp_id and "activity_id" in perturbed_df.columns:
        perturbed_df = perturbed_df.drop(columns=["activity_id"])

    return perturbed_df, y_true