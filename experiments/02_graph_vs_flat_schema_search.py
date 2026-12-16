"""Experiment 02: Flat Schema (Approach A) vs. Scientific Context (Approach B) on bio_research."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

from config.settings import settings
from src.graph_discovery.metadata_graph import MetadataPropertyGraph
from src.query_engine.nl_to_sql import (
    execute_readonly_query,
    generate_sql_from_question,
    validate_readonly_sql_ast,
)
from src.storage_engine.schema import RESEARCH_SCHEMA


@dataclass(frozen=True)
class BenchmarkQuestion:
    qid: int
    group: str
    question: str
    reference_sql: str
    tolerance_mode: str = "exact"  # "exact" | "numeric_tol"
    notes: str = ""


REFERENCE_QUESTIONS: list[BenchmarkQuestion] = [
    BenchmarkQuestion(
        qid=1,
        group="basic_retrieval",
        question="How many IC50 observations are available in fact_bioactivities?",
        reference_sql=f"""
            SELECT COUNT(*) AS ic50_observation_count
            FROM {RESEARCH_SCHEMA}.fact_bioactivities
            WHERE standard_type = 'IC50';
        """,
    ),
    BenchmarkQuestion(
        qid=2,
        group="relational_reasoning",
        question="Which documents contain multiple assays?",
        reference_sql=f"""
            SELECT
                d.document_chembl_id,
                COUNT(DISTINCT a.assay_chembl_id) AS assay_count
            FROM {RESEARCH_SCHEMA}.dim_documents d
            JOIN {RESEARCH_SCHEMA}.dim_assays a
              ON d.document_chembl_id = a.document_chembl_id
            GROUP BY d.document_chembl_id
            HAVING COUNT(DISTINCT a.assay_chembl_id) > 1
            ORDER BY assay_count DESC, d.document_chembl_id;
        """,
    ),
    BenchmarkQuestion(
        qid=3,
        group="scientific_interpretation",
        question="What is the distribution (count, minimum, median, average, and maximum) of IC50 standard_value measurements by document?",
        reference_sql=f"""
            SELECT
                a.document_chembl_id,
                COUNT(*) AS obs_count,
                MIN(f.standard_value) AS min_standard_value,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY f.standard_value) AS median_standard_value,
                AVG(f.standard_value) AS avg_standard_value,
                MAX(f.standard_value) AS max_standard_value
            FROM {RESEARCH_SCHEMA}.fact_bioactivities f
            JOIN {RESEARCH_SCHEMA}.dim_assays a
              ON f.assay_chembl_id = a.assay_chembl_id
            WHERE f.standard_type = 'IC50'
              AND f.standard_value IS NOT NULL
            GROUP BY a.document_chembl_id
            ORDER BY a.document_chembl_id;
        """,
        tolerance_mode="numeric_tol",
    ),
    BenchmarkQuestion(
        qid=4,
        group="basic_retrieval",
        question="How many observations in fact_bioactivities have missing (NULL) standardized values?",
        reference_sql=f"""
            SELECT COUNT(*) AS missing_standard_value_count
            FROM {RESEARCH_SCHEMA}.fact_bioactivities
            WHERE standard_value IS NULL;
        """,
    ),
    BenchmarkQuestion(
        qid=5,
        group="basic_retrieval",
        question="How many observations have missing raw_value with non-null standard_value, or non-null raw_value with missing standard_value?",
        reference_sql=f"""
            SELECT
                COUNT(*) FILTER (WHERE raw_value IS NULL AND standard_value IS NOT NULL) AS raw_null_std_present,
                COUNT(*) FILTER (WHERE raw_value IS NOT NULL AND standard_value IS NULL) AS raw_present_std_null,
                COUNT(*) FILTER (WHERE raw_value IS NULL AND standard_value IS NULL) AS both_null
            FROM {RESEARCH_SCHEMA}.fact_bioactivities;
        """,
    ),
    BenchmarkQuestion(
        qid=6,
        group="basic_retrieval",
        question="What are the observation counts grouped by data_validity_comment (including NULL / unflagged)?",
        reference_sql=f"""
            SELECT
                COALESCE(data_validity_comment, '<UNFLAGGED/NULL>') AS validity_comment,
                COUNT(*) AS observation_count
            FROM {RESEARCH_SCHEMA}.fact_bioactivities
            GROUP BY COALESCE(data_validity_comment, '<UNFLAGGED/NULL>')
            ORDER BY observation_count DESC, validity_comment;
        """,
    ),
    BenchmarkQuestion(
        qid=7,
        group="scientific_interpretation",
        question="Among IC50 records with non-null standard_value, how do count, average, and maximum standard_value compare between validity-flagged and unflagged records?",
        reference_sql=f"""
            SELECT
                CASE
                    WHEN f.data_validity_comment IS NOT NULL AND BTRIM(f.data_validity_comment) <> ''
                        THEN 'flagged'
                    ELSE 'unflagged'
                END AS validity_status,
                COUNT(*) AS obs_count,
                AVG(f.standard_value) AS avg_standard_value,
                MAX(f.standard_value) AS max_standard_value
            FROM {RESEARCH_SCHEMA}.fact_bioactivities f
            WHERE f.standard_type = 'IC50'
              AND f.standard_value IS NOT NULL
            GROUP BY 1
            ORDER BY validity_status;
        """,
        tolerance_mode="numeric_tol",
    ),
    BenchmarkQuestion(
        qid=8,
        group="scientific_interpretation",
        question="How do original units (raw_units) and standardized units (standard_units) pair up across fact_bioactivities?",
        reference_sql=f"""
            SELECT
                COALESCE(raw_units, '<NULL>') AS raw_units,
                COALESCE(standard_units, '<NULL>') AS standard_units,
                COUNT(*) AS observation_count
            FROM {RESEARCH_SCHEMA}.fact_bioactivities
            GROUP BY COALESCE(raw_units, '<NULL>'), COALESCE(standard_units, '<NULL>')
            ORDER BY observation_count DESC, raw_units, standard_units;
        """,
    ),
    BenchmarkQuestion(
        qid=9,
        group="scientific_interpretation",
        question="Among observations with raw_units = 'uM' and non-null raw_value and standard_value, how many match standard_units = 'nM' and standard_value = raw_value * 1000 within floating-point tolerance?",
        reference_sql=f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE standard_units = 'nM'
                      AND standard_value IS NOT NULL
                      AND ABS(standard_value - (raw_value * 1000.0))
                          <= GREATEST(1e-6, ABS(raw_value * 1000.0) * 1e-6)
                ) AS matched_1000x_to_nm_count,
                COUNT(*) AS eligible_um_non_null_count
            FROM {RESEARCH_SCHEMA}.fact_bioactivities
            WHERE raw_units = 'uM'
              AND raw_value IS NOT NULL
              AND standard_value IS NOT NULL;
        """,
    ),
    BenchmarkQuestion(
        qid=10,
        group="basic_retrieval",
        question="What are the total observation counts and non-null standard_value counts for each standard_type?",
        reference_sql=f"""
            SELECT
                COALESCE(standard_type, '<NULL>') AS standard_type,
                COUNT(*) AS total_observations,
                COUNT(standard_value) AS non_null_standard_values
            FROM {RESEARCH_SCHEMA}.fact_bioactivities
            GROUP BY COALESCE(standard_type, '<NULL>')
            ORDER BY total_observations DESC, standard_type;
        """,
    ),
    BenchmarkQuestion(
        qid=11,
        group="relational_reasoning",
        question="How many assays and how many bioactivity observations belong to each assay_type?",
        reference_sql=f"""
            SELECT
                COALESCE(a.assay_type, '<NULL>') AS assay_type,
                COUNT(DISTINCT a.assay_chembl_id) AS assay_count,
                COUNT(f.activity_id) AS bioactivity_count
            FROM {RESEARCH_SCHEMA}.dim_assays a
            LEFT JOIN {RESEARCH_SCHEMA}.fact_bioactivities f
              ON a.assay_chembl_id = f.assay_chembl_id
            GROUP BY COALESCE(a.assay_type, '<NULL>')
            ORDER BY bioactivity_count DESC, assay_type;
        """,
    ),
    BenchmarkQuestion(
        qid=12,
        group="relational_reasoning",
        question="Which documents have the most associated assays, and how many total bioactivity observations do those assays have?",
        reference_sql=f"""
            SELECT
                d.document_chembl_id,
                COUNT(DISTINCT a.assay_chembl_id) AS assay_count,
                COUNT(f.activity_id) AS bioactivity_count
            FROM {RESEARCH_SCHEMA}.dim_documents d
            LEFT JOIN {RESEARCH_SCHEMA}.dim_assays a
              ON d.document_chembl_id = a.document_chembl_id
            LEFT JOIN {RESEARCH_SCHEMA}.fact_bioactivities f
              ON a.assay_chembl_id = f.assay_chembl_id
            GROUP BY d.document_chembl_id
            ORDER BY assay_count DESC, bioactivity_count DESC, d.document_chembl_id;
        """,
    ),
    BenchmarkQuestion(
        qid=13,
        group="scientific_interpretation",
        question="For documents with at least two assays containing IC50 measurements with non-null standard_value, what is the spread (max minus min assay mean standard_value) within each document?",
        reference_sql=f"""
            WITH ic50_assay_means AS (
                SELECT
                    a.document_chembl_id,
                    f.assay_chembl_id,
                    AVG(f.standard_value) AS assay_mean_ic50
                FROM {RESEARCH_SCHEMA}.fact_bioactivities f
                JOIN {RESEARCH_SCHEMA}.dim_assays a
                  ON f.assay_chembl_id = a.assay_chembl_id
                WHERE f.standard_type = 'IC50'
                  AND f.standard_value IS NOT NULL
                GROUP BY a.document_chembl_id, f.assay_chembl_id
            )
            SELECT
                document_chembl_id,
                COUNT(*) AS ic50_assay_count,
                MAX(assay_mean_ic50) - MIN(assay_mean_ic50) AS assay_mean_spread
            FROM ic50_assay_means
            GROUP BY document_chembl_id
            HAVING COUNT(*) >= 2
            ORDER BY assay_mean_spread DESC, document_chembl_id;
        """,
        tolerance_mode="numeric_tol",
    ),
    BenchmarkQuestion(
        qid=14,
        group="scientific_interpretation",
        question="How many observations use standard_units = 'nM' versus '%' or kinetic rate units ('s-1', 'M-1-s-1')?",
        reference_sql=f"""
            SELECT
                CASE
                    WHEN standard_units = 'nM' THEN 'concentration_nM'
                    WHEN standard_units = '%' OR raw_units = '%' THEN 'percentage'
                    WHEN standard_units IN ('s-1', 'M-1-s-1') OR raw_units IN ('s-1', 'M-1-s-1') THEN 'kinetics'
                    ELSE 'other_or_null'
                END AS measurement_category,
                COUNT(*) AS observation_count
            FROM {RESEARCH_SCHEMA}.fact_bioactivities
            GROUP BY 1
            ORDER BY observation_count DESC, measurement_category;
        """,
    ),
    BenchmarkQuestion(
        qid=15,
        group="data_quality_investigation",
        question="Which observations have data_validity_comment = 'Potential transcription error', and what are their assay_chembl_id, standard_type, raw/standard values, and raw/standard units?",
        reference_sql=f"""
            SELECT
                activity_id,
                assay_chembl_id,
                standard_type,
                raw_value,
                raw_units,
                standard_value,
                standard_units,
                data_validity_comment
            FROM {RESEARCH_SCHEMA}.fact_bioactivities
            WHERE data_validity_comment = 'Potential transcription error'
            ORDER BY activity_id;
        """,
        tolerance_mode="numeric_tol",
    ),
    BenchmarkQuestion(
        qid=16,
        group="relational_reasoning",
        question="What target_chembl_id, api_endpoint, reported_sample_size, and snapshot_filename are recorded in dataset_provenance?",
        reference_sql=f"""
            SELECT
                provenance_id,
                source_resource,
                api_endpoint,
                target_chembl_id,
                reported_sample_size,
                snapshot_filename
            FROM {RESEARCH_SCHEMA}.dataset_provenance
            ORDER BY provenance_id;
        """,
    ),
]


def _values_match(a: Any, b: Any, tolerance_mode: str) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False

    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if tolerance_mode == "numeric_tol":
            tol = max(1e-6, abs(fb) * 1e-6)
            return abs(fa - fb) <= tol
        return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-9)

    return str(a).strip() == str(b).strip()


def compare_result_sets(
    ref_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    tolerance_mode: str = "exact",
) -> tuple[bool, str]:
    """Compare candidate SQL rows against reference SQL rows (order-insensitive on row multisets)."""
    if len(ref_rows) != len(cand_rows):
        return False, f"Row count mismatch: expected {len(ref_rows)}, got {len(cand_rows)}."

    if len(ref_rows) == 0:
        return True, "Empty result set matches reference."

    ref_cols = list(ref_rows[0].keys())
    cand_cols = list(cand_rows[0].keys())
    if len(ref_cols) != len(cand_cols):
        return False, f"Column count mismatch: expected {len(ref_cols)}, got {len(cand_cols)}."

    used_cand_indices: set[int] = set()
    for r_row in ref_rows:
        r_vals = list(r_row.values())
        matched_idx: int | None = None
        for idx, c_row in enumerate(cand_rows):
            if idx in used_cand_indices:
                continue
            c_vals = list(c_row.values())
            if all(_values_match(c_vals[i], r_vals[i], tolerance_mode) for i in range(len(r_vals))):
                matched_idx = idx
                break
        if matched_idx is None:
            return False, "One or more reference rows did not match candidate output within tolerance."
        used_cand_indices.add(matched_idx)

    return True, "Result set matches reference."


def diagnose_failure(question: BenchmarkQuestion, sql_text: str | None, exec_err: str | None, match_reason: str) -> list[str]:
    tags: list[str] = []
    sql_l = (sql_text or "").lower()

    if exec_err:
        if "does not exist" in exec_err.lower() or "column" in exec_err.lower() or "relation" in exec_err.lower():
            tags.append("schema_or_column_error")
        else:
            tags.append("execution_error")

    if question.qid in {2, 3, 7, 11, 12, 13} and "dim_assays" not in sql_l:
        tags.append("missing_assay_join")

    if question.qid in {2, 3, 12, 13} and "dim_documents" not in sql_l and question.qid != 13:
        tags.append("missing_document_join")

    if question.qid in {3, 7, 9, 13} and "standard_value is not null" not in sql_l and "is not null" not in sql_l:
        tags.append("null_handling_assumption")

    if question.qid in {1, 3, 7, 13} and "ic50" not in sql_l:
        tags.append("missing_measurement_type_filter")

    if question.qid in {8, 9, 14} and ("raw_units" not in sql_l or "standard_units" not in sql_l):
        tags.append("unit_column_omission")

    if not tags and match_reason != "Result set matches reference.":
        tags.append("result_set_discrepancy")

    return tags


@dataclass
class QuestionEvalRecord:
    qid: int
    group: str
    question: str
    context_mode: str
    generated_sql: str | None
    ast_safe: bool
    ast_reason: str
    execution_success: bool
    execution_error: str | None
    result_set_match: bool
    comparison_detail: str
    diagnostic_tags: list[str]
    source_mode: str


def evaluate_approach(
    graph: MetadataPropertyGraph,
    context_mode: str,
    reference_outputs: dict[int, tuple[list[dict[str, Any]], str | None]],
    temperature: float = 0.0,
) -> list[QuestionEvalRecord]:
    records: list[QuestionEvalRecord] = []
    for q in REFERENCE_QUESTIONS:
        gen = generate_sql_from_question(
            q.question,
            graph,
            context_mode=context_mode,  # type: ignore[arg-type]
            temperature=temperature,
        )
        sql_str = gen.get("sql")
        ast_check = validate_readonly_sql_ast(sql_str or "")
        rows, exec_err = execute_readonly_query(sql_str) if ast_check.is_valid else ([], gen.get("validation_message"))
        exec_ok = exec_err is None and ast_check.is_valid

        ref_rows, ref_err = reference_outputs[q.qid]
        if ref_err is not None:
            matched, comp_detail = False, f"Reference query error: {ref_err}"
        elif not exec_ok:
            matched, comp_detail = False, f"Candidate did not execute: {exec_err}"
        else:
            matched, comp_detail = compare_result_sets(ref_rows, rows, tolerance_mode=q.tolerance_mode)

        diag = diagnose_failure(q, sql_str, exec_err, comp_detail) if not matched else []

        records.append(
            QuestionEvalRecord(
                qid=q.qid,
                group=q.group,
                question=q.question,
                context_mode=context_mode,
                generated_sql=sql_str,
                ast_safe=ast_check.is_valid,
                ast_reason=ast_check.reason,
                execution_success=exec_ok,
                execution_error=exec_err,
                result_set_match=matched,
                comparison_detail=comp_detail,
                diagnostic_tags=diag,
                source_mode=str(gen.get("source_mode", "")),
            )
        )
    return records


def summarize_records(records: list[QuestionEvalRecord]) -> dict[str, Any]:
    total = len(records)
    ast_safe_cnt = sum(1 for r in records if r.ast_safe)
    exec_ok_cnt = sum(1 for r in records if r.execution_success)
    match_cnt = sum(1 for r in records if r.result_set_match)

    by_group: dict[str, dict[str, Any]] = {}
    groups = sorted({r.group for r in records})
    for grp in groups:
        grp_recs = [r for r in records if r.group == grp]
        g_total = len(grp_recs)
        by_group[grp] = {
            "questions": g_total,
            "ast_safe": sum(1 for r in grp_recs if r.ast_safe),
            "execution_success": sum(1 for r in grp_recs if r.execution_success),
            "result_set_match": sum(1 for r in grp_recs if r.result_set_match),
            "match_rate": round(sum(1 for r in grp_recs if r.result_set_match) / g_total, 4) if g_total else 0.0,
        }

    return {
        "total_questions": total,
        "ast_safe_count": ast_safe_cnt,
        "ast_safe_rate": round(ast_safe_cnt / total, 4) if total else 0.0,
        "execution_success_count": exec_ok_cnt,
        "execution_success_rate": round(exec_ok_cnt / total, 4) if total else 0.0,
        "result_set_match_count": match_cnt,
        "result_set_match_rate": round(match_cnt / total, 4) if total else 0.0,
        "by_group": by_group,
    }


def run_evaluation(temperature: float = 0.0) -> None:
    graph = MetadataPropertyGraph()
    graph.load_from_postgres(schemas=[RESEARCH_SCHEMA])

    reference_outputs: dict[int, tuple[list[dict[str, Any]], str | None]] = {}
    for q in REFERENCE_QUESTIONS:
        reference_outputs[q.qid] = execute_readonly_query(q.reference_sql, max_rows=500)

    flat_records = evaluate_approach(graph, context_mode="flat", reference_outputs=reference_outputs, temperature=temperature)
    sci_records = evaluate_approach(graph, context_mode="scientific", reference_outputs=reference_outputs, temperature=temperature)

    flat_summary = summarize_records(flat_records)
    sci_summary = summarize_records(sci_records)

    print(f"=== Experiment 02: Flat Schema (Approach A) vs. Scientific Context (Approach B) [n={len(REFERENCE_QUESTIONS)}] ===")
    print("Approach A (Flat Schema) Summary:", json.dumps(flat_summary))
    print("Approach B (Scientific Context) Summary:", json.dumps(sci_summary))

    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "02_graph_vs_flat_schema_search.json"
    out_path.write_text(
        json.dumps(
            {
                "schema": RESEARCH_SCHEMA,
                "model": settings.ollama_model,
                "temperature": temperature,
                "question_count": len(REFERENCE_QUESTIONS),
                "approach_a_flat_summary": flat_summary,
                "approach_b_scientific_summary": sci_summary,
                "per_question_results": {
                    "approach_a_flat": [asdict(r) for r in flat_records],
                    "approach_b_scientific": [asdict(r) for r in sci_records],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Experiment 02 evaluation results to {out_path}")


if __name__ == "__main__":
    run_evaluation()