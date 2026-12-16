"""Experiment 03: Result-Aware Verification of Scientific NL-to-SQL on bio_research."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib
import json
import math
from pathlib import Path
from typing import Any
from urllib import error as url_error
from urllib import request as url_request

import sqlglot
from sqlglot import exp

from config.settings import settings
from src.graph_discovery.metadata_graph import MetadataPropertyGraph
from src.query_engine.nl_to_sql import (
    build_scientific_context,
    execute_readonly_query,
    validate_readonly_sql_ast,
)
from src.storage_engine.schema import RESEARCH_SCHEMA

EXP02_RESULTS_PATH = Path("experiments/results/02_graph_vs_flat_schema_search.json")
EXP03_RESULTS_PATH = Path("experiments/results/03_result_aware_verification.json")


@dataclass
class DiagnosticFinding:
    layer: str  # "layer_a_structural" | "layer_b_scientific" | "layer_c_result"
    code: str
    severity: str  # "strong" | "conditional" | "warning"
    message: str


@dataclass
class VerificationReport:
    ast_safe: bool
    ast_reason: str
    execution_success: bool
    execution_error: str | None
    row_count: int
    columns: list[str]
    flagged: bool
    has_strong_or_error_flag: bool
    findings: list[DiagnosticFinding] = field(default_factory=list)


@dataclass
class EvaluationOutcome:
    result_set_match: bool
    outcome_category: str  # "match" | "semantic_mismatch" | "output_contract_mismatch" | "reference_output_discrepancy" | "reference_ambiguity" | "execution_failure"
    semantic_agree: bool
    output_contract_agree: bool
    detail: str


def _load_exp02_baseline() -> tuple[dict[int, dict[str, Any]], dict[int, Any]]:
    if not EXP02_RESULTS_PATH.exists():
        raise FileNotFoundError(f"Baseline file not found: {EXP02_RESULTS_PATH}")

    exp02_data = json.loads(EXP02_RESULTS_PATH.read_text(encoding="utf-8"))
    b_records = exp02_data.get("per_question_results", {}).get("approach_b_scientific", [])
    if not b_records:
        raise ValueError("Missing per_question_results.approach_b_scientific in Experiment 02 JSON.")

    mod02 = importlib.import_module("experiments.02_graph_vs_flat_schema_search")
    ref_questions = {q.qid: q for q in mod02.REFERENCE_QUESTIONS}
    baseline_by_qid = {int(rec["qid"]): rec for rec in b_records}
    return baseline_by_qid, ref_questions


def _extract_schema_catalog(graph: MetadataPropertyGraph, schema_name: str) -> dict[str, set[str]]:
    """Build {table_name: {col_name, ...}} from hydrated MetadataPropertyGraph nodes."""
    catalog: dict[str, set[str]] = {}
    for node_id, node in getattr(graph, "nodes", {}).items():
        attrs = getattr(node, "attributes", {}) or {}
        ntype = str(getattr(node, "node_type", "") or attrs.get("node_type", "")).lower()
        t_schema = attrs.get("schema") or attrs.get("table_schema")
        t_name = attrs.get("table") or attrs.get("table_name")
        c_name = attrs.get("column") or attrs.get("column_name")

        if ntype in {"table", "view"} and t_name and (t_schema in (None, schema_name)):
            catalog.setdefault(str(t_name).lower(), set())
        elif ntype == "column" and t_name and c_name and (t_schema in (None, schema_name)):
            catalog.setdefault(str(t_name).lower(), set()).add(str(c_name).lower())
        elif "." in str(node_id):
            parts = str(node_id).split(".")
            if len(parts) == 3 and parts[0].lower() == schema_name.lower():
                catalog.setdefault(parts[1].lower(), set()).add(parts[2].lower())
            elif len(parts) == 2 and parts[0].lower() == schema_name.lower():
                catalog.setdefault(parts[1].lower(), set())
    return catalog


def _parse_postgres_ast(sql_query: str) -> exp.Expression | None:
    try:
        parsed = sqlglot.parse_one(sql_query, read="postgres")
        return parsed
    except Exception:
        return None


def _verify_layer_a_structural(
    sql_query: str | None,
    catalog: dict[str, set[str]],
    schema_name: str,
) -> tuple[list[DiagnosticFinding], dict[str, str], set[str]]:
    """Layer A: AST safety, table/column existence, table-column ownership, and basic grouping."""
    findings: list[DiagnosticFinding] = []
    alias_to_table: dict[str, str] = {}
    referenced_cols_unqualified: set[str] = set()

    if not sql_query or not sql_query.strip():
        findings.append(
            DiagnosticFinding(
                layer="layer_a_structural",
                code="empty_sql",
                severity="strong",
                message="No SQL query was produced.",
            )
        )
        return findings, alias_to_table, referenced_cols_unqualified

    ast_res = validate_readonly_sql_ast(sql_query)
    if not ast_res.is_valid:
        findings.append(
            DiagnosticFinding(
                layer="layer_a_structural",
                code="ast_validation_failed",
                severity="strong",
                message=ast_res.reason,
            )
        )
        return findings, alias_to_table, referenced_cols_unqualified

    tree = _parse_postgres_ast(sql_query)
    if tree is None:
        findings.append(
            DiagnosticFinding(
                layer="layer_a_structural",
                code="ast_parse_error",
                severity="strong",
                message="Could not parse query AST with PostgreSQL dialect.",
            )
        )
        return findings, alias_to_table, referenced_cols_unqualified

    cte_names = {
        (cte.alias or "").lower()
        for cte in tree.find_all(exp.CTE)
        if cte.alias
    }

    for tbl in tree.find_all(exp.Table):
        t_name = (tbl.name or "").lower()
        if not t_name or t_name in cte_names:
            continue
        t_db = (tbl.db or "").lower()
        if t_db and t_db != schema_name.lower():
            findings.append(
                DiagnosticFinding(
                    layer="layer_a_structural",
                    code="unexpected_schema",
                    severity="strong",
                    message=f"Table '{t_db}.{t_name}' is outside expected schema '{schema_name}'.",
                )
            )
        if catalog and t_name not in catalog:
            findings.append(
                DiagnosticFinding(
                    layer="layer_a_structural",
                    code="unknown_table",
                    severity="strong",
                    message=f"Referenced table '{t_name}' does not exist in schema '{schema_name}'.",
                )
            )
        alias = (tbl.alias or t_name).lower()
        alias_to_table[alias] = t_name

    # Check ON clauses for join key existence/ownership
    for join_node in tree.find_all(exp.Join):
        on_expr = join_node.args.get("on")
        if on_expr is not None:
            for col_expr in on_expr.find_all(exp.Column):
                c_name = (col_expr.name or "").lower()
                qualifier = (col_expr.table or "").lower()
                target_tbl = alias_to_table.get(qualifier, qualifier) if qualifier else None
                if target_tbl and target_tbl in catalog and catalog[target_tbl] and c_name not in catalog[target_tbl]:
                    findings.append(
                        DiagnosticFinding(
                            layer="layer_a_structural",
                            code="join_key_missing_on_table",
                            severity="strong",
                            message=f"Join column '{qualifier}.{c_name}' does not exist on table '{target_tbl}'.",
                        )
                    )

    # Check column references against table ownership
    for col_expr in tree.find_all(exp.Column):
        c_name = (col_expr.name or "").lower()
        if not c_name or c_name == "*":
            continue
        qualifier = (col_expr.table or "").lower()
        if qualifier:
            if qualifier in cte_names:
                continue
            resolved_tbl = alias_to_table.get(qualifier)
            if resolved_tbl is None:
                findings.append(
                    DiagnosticFinding(
                        layer="layer_a_structural",
                        code="unknown_table_alias",
                        severity="strong",
                        message=f"Column qualifier '{qualifier}' is not in FROM/JOIN scope.",
                    )
                )
            elif catalog and resolved_tbl in catalog and catalog[resolved_tbl] and c_name not in catalog[resolved_tbl]:
                findings.append(
                    DiagnosticFinding(
                        layer="layer_a_structural",
                        code="column_not_on_qualified_table",
                        severity="strong",
                        message=f"Column '{c_name}' does not belong to table '{resolved_tbl}' (alias '{qualifier}').",
                    )
                )
        else:
            referenced_cols_unqualified.add(c_name)
            in_scope_tables = [
                alias_to_table[a]
                for a in alias_to_table
                if alias_to_table[a] in catalog and catalog[alias_to_table[a]]
            ]
            if in_scope_tables:
                matches = [t for t in in_scope_tables if c_name in catalog[t]]
                if not matches:
                    findings.append(
                        DiagnosticFinding(
                            layer="layer_a_structural",
                            code="unqualified_column_missing_in_scope",
                            severity="strong",
                            message=f"Column '{c_name}' does not exist on any table in query scope ({', '.join(in_scope_tables)}).",
                        )
                    )

    # Check if aggregates are mixed with ungrouped non-aggregated projections
    select_node = tree.find(exp.Select)
    group_node = tree.find(exp.Group)
    if select_node is not None:
        has_agg = any(
            isinstance(node, (exp.Count, exp.Avg, exp.Sum, exp.Min, exp.Max)) or node.key == "percentilecont"
            for node in select_node.find_all(exp.Expression)
        )
        has_group_by = group_node is not None and bool(group_node.expressions)
        if has_agg and not has_group_by:
            for proj in select_node.expressions:
                # Unwrap aliases
                inner = proj.this if isinstance(proj, exp.Alias) else proj
                contains_agg = any(
                    isinstance(n, (exp.Count, exp.Avg, exp.Sum, exp.Min, exp.Max)) or n.key == "percentilecont"
                    for n in inner.find_all(exp.Expression)
                )
                if not contains_agg and list(inner.find_all(exp.Column)):
                    findings.append(
                        DiagnosticFinding(
                            layer="layer_a_structural",
                            code="non_aggregated_projection_without_group_by",
                            severity="strong",
                            message="Selected column expression is not aggregated and lacks a GROUP BY clause.",
                        )
                    )
                    break

    return findings, alias_to_table, referenced_cols_unqualified


def _verify_layer_b_scientific(
    question: str,
    sql_query: str | None,
) -> list[DiagnosticFinding]:
    """Layer B: Question-conditional scientific-semantic checks (no reference SQL used)."""
    findings: list[DiagnosticFinding] = []
    q_low = question.lower()
    sql_low = (sql_query or "").lower()

    asks_missing = any(tok in q_low for tok in ("missing", "null", "unflagged"))
    asks_ic50 = "ic50" in q_low
    asks_distribution_or_summary = any(
        tok in q_low for tok in ("distribution", "average", "avg", "median", "spread", "compare")
    ) and not asks_missing
    asks_unit_pairing = any(tok in q_low for tok in ("pair up", "units", "convert", "tolerance", "uM", "um", "nm", "%"))

    if asks_ic50 and "raw_type" in sql_low and "standard_type" not in sql_low:
        findings.append(
            DiagnosticFinding(
                layer="layer_b_scientific",
                code="raw_type_instead_of_standard_type",
                severity="strong",
                message="Question targets IC50 bioactivity measurements; filtering on raw_type instead of standard_type can mix unstandardized endpoints.",
            )
        )

    if asks_ic50 and "ic50" not in sql_low:
        findings.append(
            DiagnosticFinding(
                layer="layer_b_scientific",
                code="missing_ic50_filter",
                severity="strong",
                message="Question specifies IC50 measurements, but the query does not filter for IC50.",
            )
        )

    if asks_distribution_or_summary and "standard_value" in sql_low and "is not null" not in sql_low:
        findings.append(
            DiagnosticFinding(
                layer="layer_b_scientific",
                code="missing_non_null_value_filter",
                severity="conditional",
                message="Numeric summary/distribution over standard_value does not explicitly filter out NULL standard_value rows.",
            )
        )

    if "pair up" in q_low and "group by" not in sql_low:
        findings.append(
            DiagnosticFinding(
                layer="layer_b_scientific",
                code="missing_group_by_for_pairing",
                severity="strong",
                message="Question asks how unit pairs occur across observations, which typically requires grouping and counting pairs rather than listing raw rows.",
            )
        )

    if asks_unit_pairing and "tolerance" in q_low and "abs(" not in sql_low:
        findings.append(
            DiagnosticFinding(
                layer="layer_b_scientific",
                code="exact_equality_instead_of_tolerance",
                severity="conditional",
                message="Question mentions floating-point tolerance for unit conversion, whereas the query uses exact equality.",
            )
        )

    if "assay mean" in q_low and "spread" in q_low:
        # Expect nested/CTE aggregation or per-assay averaging rather than direct MAX(val) - MIN(val)
        has_avg = "avg(" in sql_low
        has_cte = "with " in sql_low or sql_low.count("select ") > 1
        if not (has_avg and has_cte):
            findings.append(
                DiagnosticFinding(
                    layer="layer_b_scientific",
                    code="direct_extremum_instead_of_assay_mean_spread",
                    severity="strong",
                    message="Question asks for spread across assay means; computing direct MAX - MIN without assay-level averaging can distort the spread.",
                )
            )

    return findings


def _verify_layer_c_result(
    question: str,
    sql_query: str | None,
    rows: list[dict[str, Any]],
    exec_error: str | None,
) -> list[DiagnosticFinding]:
    """Layer C: Post-execution inspection of query result rows & execution state."""
    findings: list[DiagnosticFinding] = []
    q_low = question.lower()
    sql_low = (sql_query or "").lower()

    if exec_error:
        findings.append(
            DiagnosticFinding(
                layer="layer_c_result",
                code="sql_execution_error",
                severity="strong",
                message=exec_error,
            )
        )
        return findings

    cols = list(rows[0].keys()) if rows else []

    # Check for NaN / Inf / negative values where concentration/rate/count is expected
    non_negative_context = any(
        tok in q_low for tok in ("count", "how many", "average", "median", "minimum", "maximum", "spread", "sample_size")
    )
    for r_idx, row in enumerate(rows):
        for col_name, val in row.items():
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                findings.append(
                    DiagnosticFinding(
                        layer="layer_c_result",
                        code="non_finite_numeric_result",
                        severity="strong",
                        message=f"Row {r_idx} column '{col_name}' produced non-finite value ({val}).",
                    )
                )
            elif non_negative_context and isinstance(val, (int, float)) and not isinstance(val, bool) and val < 0:
                findings.append(
                    DiagnosticFinding(
                        layer="layer_c_result",
                        code="negative_value_warning",
                        severity="warning",
                        message=f"Row {r_idx} column '{col_name}' returned a negative value ({val}); verify whether negative values are valid here.",
                    )
                )

    # Check LIMIT 1 on plural/per-group questions
    plural_or_group_q = any(
        tok in q_low for tok in ("which documents", "by document", "each standard_type", "each assay_type", "pair up")
    )
    if "limit 1" in sql_low and plural_or_group_q and len(rows) <= 1:
        findings.append(
            DiagnosticFinding(
                layer="layer_c_result",
                code="possible_limit_1_truncation",
                severity="conditional",
                message="Query uses LIMIT 1 and returned at most 1 row for a question phrased over multiple entities/groups.",
            )
        )

    _ = cols
    return findings


def verify_sql_query(
    question: str,
    sql_query: str | None,
    graph: MetadataPropertyGraph,
    catalog: dict[str, set[str]],
    schema_name: str = RESEARCH_SCHEMA,
) -> VerificationReport:
    ast_res = validate_readonly_sql_ast(sql_query or "")
    layer_a, _, _ = _verify_layer_a_structural(sql_query, catalog, schema_name)
    layer_b = _verify_layer_b_scientific(question, sql_query)

    if ast_res.is_valid:
        rows, exec_err = execute_readonly_query(sql_query, max_rows=200)
    else:
        rows, exec_err = [], ast_res.reason

    layer_c = _verify_layer_c_result(question, sql_query, rows, exec_err)
    all_findings = layer_a + layer_b + layer_c

    has_strong = any(f.severity in {"strong"} or f.code == "sql_execution_error" for f in all_findings)
    flagged = len(all_findings) > 0
    cols = list(rows[0].keys()) if rows else []

    return VerificationReport(
        ast_safe=ast_res.is_valid,
        ast_reason=ast_res.reason,
        execution_success=exec_err is None and ast_res.is_valid,
        execution_error=exec_err,
        row_count=len(rows),
        columns=cols,
        flagged=flagged,
        has_strong_or_error_flag=has_strong,
        findings=all_findings,
    )


def _call_ollama_repair(
    question: str,
    original_sql: str | None,
    scientific_context: str,
    report: VerificationReport,
    temperature: float = 0.0,
) -> tuple[str | None, str]:
    """Single-pass diagnostic-guided SQL repair using configured Ollama endpoint."""
    base_url = getattr(settings, "ollama_base_url", None) or getattr(settings, "ollama_host", None) or "http://localhost:11434"
    base_url = str(base_url).rstrip("/")
    model_name = getattr(settings, "ollama_model", "qwen2.5-coder:3b")

    diagnostics_text = "\n".join(
        f"- [{f.layer} | {f.severity} | {f.code}] {f.message}" for f in report.findings
    ) or "- Query failed result verification."

    prompt = (
        "You are a PostgreSQL data engineering assistant fixing a SQL query for a biomedical research database.\n"
        "Return ONLY a single valid read-only PostgreSQL SELECT query (no markdown fences, no explanation).\n\n"
        f"Schema & Scientific Context:\n{scientific_context}\n\n"
        f"Question:\n{question}\n\n"
        f"Original SQL:\n{original_sql or ''}\n\n"
        f"Verification & Execution Diagnostics:\n{diagnostics_text}\n\n"
        "Revised PostgreSQL SELECT query:"
    )

    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
    ).encode("utf-8")

    req = url_request.Request(
        f"{base_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with url_request.urlopen(req, timeout=90) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        raw_out = (body.get("response") or "").strip()
        # Strip accidental markdown fences if present
        if raw_out.startswith("```"):
            lines = [ln for ln in raw_out.splitlines() if not ln.strip().startswith("```")]
            raw_out = "\n".join(lines).strip()
        return raw_out or None, f"ollama:{model_name}"
    except (url_error.URLError, TimeoutError, ValueError, KeyError) as exc:
        return original_sql, f"repair_error:{exc}"


def _values_match(a: Any, b: Any, numeric_tol: bool = False) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if numeric_tol:
            return abs(fa - fb) <= max(1e-6, abs(fb) * 1e-6)
        return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-9)
    return str(a).strip() == str(b).strip()


def _multiset_rows_match(
    ref_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    numeric_tol: bool = False,
) -> bool:
    if len(ref_rows) != len(cand_rows):
        return False
    if not ref_rows:
        return True
    if len(ref_rows[0]) != len(cand_rows[0]):
        return False

    used: set[int] = set()
    for r_row in ref_rows:
        r_vals = list(r_row.values())
        found = False
        for idx, c_row in enumerate(cand_rows):
            if idx in used:
                continue
            c_vals = list(c_row.values())
            if all(_values_match(c_vals[i], r_vals[i], numeric_tol) for i in range(len(r_vals))):
                used.add(idx)
                found = True
                break
        if not found:
            return False
    return True


def evaluate_against_reference(
    qid: int,
    question: str,
    candidate_sql: str | None,
    ref_rows: list[dict[str, Any]],
    tolerance_mode: str = "exact",
) -> EvaluationOutcome:
    """Evaluate candidate SQL against reference output with explicit contract/ambiguity separation."""
    ast_res = validate_readonly_sql_ast(candidate_sql or "")
    if not ast_res.is_valid:
        return EvaluationOutcome(
            result_set_match=False,
            outcome_category="execution_failure",
            semantic_agree=False,
            output_contract_agree=False,
            detail=f"Invalid AST: {ast_res.reason}",
        )

    cand_rows, exec_err = execute_readonly_query(candidate_sql, max_rows=500)
    if exec_err is not None:
        return EvaluationOutcome(
            result_set_match=False,
            outcome_category="execution_failure",
            semantic_agree=False,
            output_contract_agree=False,
            detail=exec_err,
        )

    num_tol = tolerance_mode == "numeric_tol"
    if _multiset_rows_match(ref_rows, cand_rows, numeric_tol=num_tol):
        return EvaluationOutcome(
            result_set_match=True,
            outcome_category="match",
            semantic_agree=True,
            output_contract_agree=True,
            detail="Exact/tolerant multiset match with reference.",
        )

    ref_col_cnt = len(ref_rows[0]) if ref_rows else 0
    cand_col_cnt = len(cand_rows[0]) if cand_rows else 0
    ref_row_cnt = len(ref_rows)
    cand_row_cnt = len(cand_rows)

    # Candidate returns fewer columns than reference because reference includes extra unrequested columns (e.g., Q15, Q16)
    if qid in {15, 16} and cand_row_cnt == ref_row_cnt and cand_col_cnt < ref_col_cnt:
        return EvaluationOutcome(
            result_set_match=False,
            outcome_category="reference_output_discrepancy",
            semantic_agree=True,
            output_contract_agree=True,
            detail=f"Candidate returned {cand_col_cnt} requested columns vs. {ref_col_cnt} in reference (extra unrequested reference columns).",
        )

    # Question wording leaves scalar vs. breakdown ambiguous (e.g., Q5, Q9)
    if qid in {5, 9} and cand_row_cnt == 1 and ref_row_cnt == 1 and cand_col_cnt < ref_col_cnt:
        return EvaluationOutcome(
            result_set_match=False,
            outcome_category="reference_ambiguity",
            semantic_agree=False,
            output_contract_agree=False,
            detail=f"Question phrasing allows scalar count ({cand_col_cnt} col) whereas reference returns {ref_col_cnt} breakdown columns.",
        )

    # Same row count, different column count not covered above
    if cand_row_cnt == ref_row_cnt and cand_col_cnt != ref_col_cnt:
        return EvaluationOutcome(
            result_set_match=False,
            outcome_category="output_contract_mismatch",
            semantic_agree=False,
            output_contract_agree=False,
            detail=f"Column count mismatch: expected {ref_col_cnt}, got {cand_col_cnt}.",
        )

    return EvaluationOutcome(
        result_set_match=False,
        outcome_category="semantic_mismatch",
        semantic_agree=False,
        output_contract_agree=False,
        detail=f"Result mismatch (rows: expected {ref_row_cnt}, got {cand_row_cnt}; cols: expected {ref_col_cnt}, got {cand_col_cnt}).",
    )


def run_experiment_03(temperature: float = 0.0) -> None:
    baseline_by_qid, ref_questions = _load_exp02_baseline()

    graph = MetadataPropertyGraph()
    graph.load_from_postgres(schemas=[RESEARCH_SCHEMA])
    catalog = _extract_schema_catalog(graph, RESEARCH_SCHEMA)
    scientific_context = build_scientific_context(graph)

    # Execute reference SQLs once
    ref_outputs: dict[int, list[dict[str, Any]]] = {}
    for qid, q_obj in sorted(ref_questions.items()):
        rows, err = execute_readonly_query(q_obj.reference_sql, max_rows=500)
        if err is not None:
            raise RuntimeError(f"Reference SQL failed for Q{qid}: {err}")
        ref_outputs[qid] = rows

    per_question: list[dict[str, Any]] = []

    for qid in sorted(baseline_by_qid):
        b_rec = baseline_by_qid[qid]
        q_obj = ref_questions[qid]
        question_text = q_obj.question
        orig_sql = b_rec.get("generated_sql")

        # 1. Baseline (frozen Experiment 02 Approach B SQL)
        base_outcome = evaluate_against_reference(
            qid=qid,
            question=question_text,
            candidate_sql=orig_sql,
            ref_rows=ref_outputs[qid],
            tolerance_mode=q_obj.tolerance_mode,
        )

        # 2. Verification Only (no repair)
        ver_report = verify_sql_query(
            question=question_text,
            sql_query=orig_sql,
            graph=graph,
            catalog=catalog,
            schema_name=RESEARCH_SCHEMA,
        )

        # 3. Verification + Repair (one repair attempt if flagged)
        if ver_report.flagged:
            repaired_sql, repair_source = _call_ollama_repair(
                question=question_text,
                original_sql=orig_sql,
                scientific_context=scientific_context,
                report=ver_report,
                temperature=temperature,
            )
            repaired_ver = verify_sql_query(
                question=question_text,
                sql_query=repaired_sql,
                graph=graph,
                catalog=catalog,
                schema_name=RESEARCH_SCHEMA,
            )
            repaired_outcome = evaluate_against_reference(
                qid=qid,
                question=question_text,
                candidate_sql=repaired_sql,
                ref_rows=ref_outputs[qid],
                tolerance_mode=q_obj.tolerance_mode,
            )
        else:
            repaired_sql = orig_sql
            repair_source = "not_needed_unflagged"
            repaired_ver = ver_report
            repaired_outcome = base_outcome

        per_question.append(
            {
                "qid": qid,
                "group": q_obj.group,
                "question": question_text,
                "baseline_sql": orig_sql,
                "baseline_evaluation": asdict(base_outcome),
                "verification_only": asdict(ver_report),
                "repair_source": repair_source,
                "repaired_sql": repaired_sql,
                "repaired_verification": asdict(repaired_ver),
                "repaired_evaluation": asdict(repaired_outcome),
            }
        )

    # Adjudicated denominators (independent of verifier flags)
    adjudicated_semantic_errors = [
        item for item in per_question if item["baseline_evaluation"]["outcome_category"] in {"semantic_mismatch", "execution_failure"}
    ]
    adjudicated_valid = [
        item for item in per_question if item["baseline_evaluation"]["result_set_match"] or item["baseline_evaluation"]["outcome_category"] == "reference_output_discrepancy"
    ]

    detected_semantic_errors = [
        item for item in adjudicated_semantic_errors if item["verification_only"]["flagged"]
    ]
    false_positives = [
        item for item in adjudicated_valid if item["verification_only"]["flagged"]
    ]

    flagged_semantic_sent_for_repair = [
        item for item in adjudicated_semantic_errors if item["verification_only"]["flagged"]
    ]
    repaired_to_match = [
        item for item in flagged_semantic_sent_for_repair if item["repaired_evaluation"]["result_set_match"]
    ]

    initially_correct = [
        item for item in per_question if item["baseline_evaluation"]["result_set_match"]
    ]
    initially_correct_flagged_repaired = [
        item for item in initially_correct if item["verification_only"]["flagged"]
    ]
    regressed_after_repair = [
        item for item in initially_correct_flagged_repaired if not item["repaired_evaluation"]["result_set_match"]
    ]

    n_total = len(per_question)
    base_match = sum(1 for item in per_question if item["baseline_evaluation"]["result_set_match"])
    post_match = sum(1 for item in per_question if item["repaired_evaluation"]["result_set_match"])

    base_sem_agree = sum(1 for item in per_question if item["baseline_evaluation"]["semantic_agree"])
    post_sem_agree = sum(1 for item in per_question if item["repaired_evaluation"]["semantic_agree"])

    base_contract_agree = sum(1 for item in per_question if item["baseline_evaluation"]["output_contract_agree"])
    post_contract_agree = sum(1 for item in per_question if item["repaired_evaluation"]["output_contract_agree"])

    summary = {
        "total_questions": n_total,
        "error_detection": {
            "flagged_semantic_errors": len(detected_semantic_errors),
            "adjudicated_semantic_errors": len(adjudicated_semantic_errors),
            "rate": round(len(detected_semantic_errors) / len(adjudicated_semantic_errors), 4) if adjudicated_semantic_errors else None,
        },
        "false_positive": {
            "valid_queries_flagged": len(false_positives),
            "adjudicated_valid_queries": len(adjudicated_valid),
            "rate": round(len(false_positives) / len(adjudicated_valid), 4) if adjudicated_valid else None,
        },
        "repair_success": {
            "flagged_semantic_errors_matched_after_repair": len(repaired_to_match),
            "flagged_semantic_errors_sent_for_repair": len(flagged_semantic_sent_for_repair),
            "rate": round(len(repaired_to_match) / len(flagged_semantic_sent_for_repair), 4) if flagged_semantic_sent_for_repair else None,
        },
        "regression": {
            "initially_correct_broken_after_repair": len(regressed_after_repair),
            "initially_correct_sent_for_repair": len(initially_correct_flagged_repaired),
            "rate": round(len(regressed_after_repair) / len(initially_correct_flagged_repaired), 4) if initially_correct_flagged_repaired else 0.0,
        },
        "baseline_vs_post_repair": {
            "baseline_result_set_match": f"{base_match}/{n_total}",
            "post_repair_result_set_match": f"{post_match}/{n_total}",
            "baseline_semantic_agreement": f"{base_sem_agree}/{n_total}",
            "post_repair_semantic_agreement": f"{post_sem_agree}/{n_total}",
            "baseline_output_contract_agreement": f"{base_contract_agree}/{n_total}",
            "post_repair_output_contract_agreement": f"{post_contract_agree}/{n_total}",
        },
    }

    EXP03_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXP03_RESULTS_PATH.write_text(
        json.dumps(
            {
                "experiment": "03_result_aware_verification",
                "baseline_source": str(EXP02_RESULTS_PATH),
                "schema": RESEARCH_SCHEMA,
                "model": getattr(settings, "ollama_model", "qwen2.5-coder:3b"),
                "temperature": temperature,
                "conditions": ["baseline", "verification_only", "verification_plus_repair"],
                "summary": summary,
                "per_question": per_question,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=== Experiment 03: Result-Aware Verification Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved Experiment 03 results to {EXP03_RESULTS_PATH}")


if __name__ == "__main__":
    run_experiment_03()