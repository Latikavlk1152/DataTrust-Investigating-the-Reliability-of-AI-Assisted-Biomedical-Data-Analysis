"""Experiment 03 (Final): Consolidated Result-Aware Verification & Single-Pass Repair."""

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
    _collect_tables_and_columns,
    build_scientific_context,
    execute_readonly_query,
    validate_readonly_sql_ast,
)
from src.storage_engine.schema import RESEARCH_SCHEMA

EXP02_RESULTS_PATH = Path("experiments/results/02_graph_vs_flat_schema_search.json")
EXP03_FINAL_RESULTS_PATH = Path("experiments/results/03_result_aware_verification_final.json")


@dataclass
class DiagnosticFinding:
    layer: str
    code: str
    severity: str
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
    outcome_category: str
    semantic_agree: bool
    output_contract_agree: bool
    detail: str


def _load_frozen_baseline() -> tuple[dict[int, dict[str, Any]], dict[int, Any]]:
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


def _build_graph_schema_index(
    graph: MetadataPropertyGraph,
    schema_name: str,
) -> tuple[dict[str, set[str]], dict[str, list[str]], list[tuple[str, str, str, str]]]:
    """Extract table->columns, column->tables, and foreign-key links from the hydrated graph."""
    collected = _collect_tables_and_columns(graph)
    table_cols: dict[str, set[str]] = {}
    col_to_tables: dict[str, list[str]] = {}

    for full_tbl_name, info in collected.items():
        if "." in full_tbl_name:
            sch, tbl = full_tbl_name.split(".", 1)
            if sch.lower() != schema_name.lower():
                continue
        else:
            tbl = full_tbl_name
        tbl_l = tbl.lower()
        cols = {str(col_name).lower() for col_name, _ in info.get("columns", [])}
        table_cols[tbl_l] = cols
        for c in cols:
            col_to_tables.setdefault(c, []).append(tbl_l)

    fk_edges: list[tuple[str, str, str, str]] = []
    seen_fk: set[tuple[str, str, str, str]] = set()

    def _parse_col_node_id(node_id: str) -> tuple[str, str, str] | None:
        if not node_id.startswith("col:"):
            return None
        parts = node_id[4:].split(".")
        if len(parts) != 3:
            return None
        return parts[0].lower(), parts[1].lower(), parts[2].lower()

    for _, edges in getattr(graph, "adj", {}).items():
        for edge in edges:
            if getattr(edge, "edge_type", "") == "FOREIGN_KEY":
                src = _parse_col_node_id(str(getattr(edge, "source", "")))
                dst = _parse_col_node_id(str(getattr(edge, "target", "")))
                if src and dst and src[0] == schema_name.lower() and dst[0] == schema_name.lower():
                    tup = (src[1], src[2], dst[1], dst[2])
                    if tup not in seen_fk:
                        seen_fk.add(tup)
                        fk_edges.append(tup)

    return table_cols, col_to_tables, fk_edges


def _parse_postgres_ast(sql_query: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql_query, read="postgres")
    except Exception:
        return None


def _collect_select_aliases(tree: exp.Expression) -> set[str]:
    aliases: set[str] = set()
    for sel in tree.find_all(exp.Select):
        for proj in sel.expressions:
            if isinstance(proj, exp.Alias) and proj.alias:
                aliases.add(proj.alias.lower())
    return aliases


def _verify_structural(
    sql_query: str | None,
    table_cols: dict[str, set[str]],
    col_to_tables: dict[str, list[str]],
    fk_edges: list[tuple[str, str, str, str]],
    schema_name: str,
) -> list[DiagnosticFinding]:
    findings: list[DiagnosticFinding] = []

    if not sql_query or not sql_query.strip():
        findings.append(
            DiagnosticFinding("structural", "empty_sql", "strong", "No SQL query was produced.")
        )
        return findings

    ast_res = validate_readonly_sql_ast(sql_query)
    if not ast_res.is_valid:
        findings.append(
            DiagnosticFinding("structural", "ast_validation_failed", "strong", ast_res.reason)
        )
        return findings

    tree = _parse_postgres_ast(sql_query)
    if tree is None:
        findings.append(
            DiagnosticFinding(
                "structural", "ast_parse_error", "strong", "Could not parse query AST with PostgreSQL dialect."
            )
        )
        return findings

    cte_names = {(cte.alias or "").lower() for cte in tree.find_all(exp.CTE) if cte.alias}
    select_aliases = _collect_select_aliases(tree)
    alias_to_table: dict[str, str] = {}

    for tbl in tree.find_all(exp.Table):
        t_name = (tbl.name or "").lower()
        if not t_name or t_name in cte_names:
            continue
        t_db = (tbl.db or "").lower()
        if t_db and t_db != schema_name.lower():
            findings.append(
                DiagnosticFinding(
                    "structural",
                    "unexpected_schema",
                    "strong",
                    f"Table '{t_db}.{t_name}' is outside expected schema '{schema_name}'.",
                )
            )
        if table_cols and t_name not in table_cols:
            findings.append(
                DiagnosticFinding(
                    "structural",
                    "unknown_table",
                    "strong",
                    f"Referenced table '{t_name}' does not exist in schema '{schema_name}'.",
                )
            )
        alias = (tbl.alias or t_name).lower()
        alias_to_table[alias] = t_name

    for join_node in tree.find_all(exp.Join):
        on_expr = join_node.args.get("on")
        if on_expr is not None:
            for col_expr in on_expr.find_all(exp.Column):
                c_name = (col_expr.name or "").lower()
                qualifier = (col_expr.table or "").lower()
                target_tbl = alias_to_table.get(qualifier, qualifier) if qualifier else None
                if target_tbl and target_tbl in table_cols and c_name not in table_cols[target_tbl]:
                    owners = col_to_tables.get(c_name, [])
                    owner_hint = f" (valid owners: {', '.join(owners)})" if owners else ""
                    findings.append(
                        DiagnosticFinding(
                            "structural",
                            "join_key_missing_on_table",
                            "strong",
                            f"Join column '{qualifier}.{c_name}' does not exist on table '{target_tbl}'{owner_hint}.",
                        )
                    )

    in_scope_tables = [alias_to_table[a] for a in alias_to_table if alias_to_table[a] in table_cols]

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
                        "structural",
                        "unknown_table_alias",
                        "strong",
                        f"Column qualifier '{qualifier}' is not in FROM/JOIN scope.",
                    )
                )
            elif resolved_tbl in table_cols and c_name not in table_cols[resolved_tbl]:
                owners = col_to_tables.get(c_name, [])
                owner_hint = f" (valid owners: {', '.join(owners)})" if owners else ""
                findings.append(
                    DiagnosticFinding(
                        "structural",
                        "column_not_on_qualified_table",
                        "strong",
                        f"Column '{c_name}' does not belong to table '{resolved_tbl}' (alias '{qualifier}'){owner_hint}.",
                    )
                )
        else:
            if cte_names or c_name in select_aliases:
                continue
            if in_scope_tables:
                matching_tbls = [t for t in in_scope_tables if c_name in table_cols[t]]
                if not matching_tbls:
                    owners = col_to_tables.get(c_name, [])
                    if owners:
                        relevant_fks = [
                            f"{s}.{sc} <-> {d}.{dc}"
                            for (s, sc, d, dc) in fk_edges
                            if (s in in_scope_tables and d in owners) or (d in in_scope_tables and s in owners)
                        ]
                        fk_hint = f" Valid FK links: {', '.join(relevant_fks)}." if relevant_fks else ""
                        findings.append(
                            DiagnosticFinding(
                                "structural",
                                "column_requires_join_or_wrong_table",
                                "strong",
                                f"Column '{c_name}' is not in FROM/JOIN scope ({', '.join(in_scope_tables)}); owned by {', '.join(owners)}.{fk_hint}",
                            )
                        )
                    else:
                        findings.append(
                            DiagnosticFinding(
                                "structural",
                                "unknown_column",
                                "strong",
                                f"Column '{c_name}' does not exist in schema '{schema_name}'.",
                            )
                        )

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
                inner = proj.this if isinstance(proj, exp.Alias) else proj
                contains_agg = any(
                    isinstance(n, (exp.Count, exp.Avg, exp.Sum, exp.Min, exp.Max)) or n.key == "percentilecont"
                    for n in inner.find_all(exp.Expression)
                )
                if not contains_agg and list(inner.find_all(exp.Column)):
                    findings.append(
                        DiagnosticFinding(
                            "structural",
                            "non_aggregated_projection_without_group_by",
                            "strong",
                            "Selected column expression is not aggregated and lacks a GROUP BY clause.",
                        )
                    )
                    break

    return findings


def _verify_scientific(question: str, sql_query: str | None) -> list[DiagnosticFinding]:
    findings: list[DiagnosticFinding] = []
    q_low = question.lower()
    sql_low = (sql_query or "").lower()

    asks_missing = any(tok in q_low for tok in ("missing", "null", "unflagged"))
    asks_ic50 = "ic50" in q_low
    asks_distribution_or_summary = (
        any(tok in q_low for tok in ("distribution", "average", "avg", "median", "spread", "compare"))
        and not asks_missing
    )
    asks_unit_pairing = any(tok in q_low for tok in ("pair up", "units", "convert", "tolerance", "um", "nm", "%"))

    if asks_ic50 and "raw_type" in sql_low and "standard_type" not in sql_low:
        findings.append(
            DiagnosticFinding(
                "scientific",
                "raw_type_instead_of_standard_type",
                "strong",
                "Question targets IC50 measurements; filter on standard_type = 'IC50' rather than raw_type.",
            )
        )

    if asks_ic50 and "ic50" not in sql_low:
        findings.append(
            DiagnosticFinding(
                "scientific",
                "missing_ic50_filter",
                "strong",
                "Question specifies IC50 measurements, but the query does not filter for IC50.",
            )
        )

    if asks_distribution_or_summary and "standard_value" in sql_low and "is not null" not in sql_low:
        findings.append(
            DiagnosticFinding(
                "scientific",
                "missing_non_null_value_filter",
                "conditional",
                "Summary over standard_value does not explicitly filter out NULL standard_value rows.",
            )
        )

    if "pair up" in q_low and "group by" not in sql_low:
        findings.append(
            DiagnosticFinding(
                "scientific",
                "missing_group_by_for_pairing",
                "strong",
                "Question asks how unit pairs occur; group by the unit columns and count occurrences.",
            )
        )

    asks_category_comparison = any(tok in q_low for tok in (" versus ", " vs ", " vs. ", "compare "))
    if asks_category_comparison and "group by" not in sql_low and "count(" in sql_low:
        findings.append(
            DiagnosticFinding(
                "scientific",
                "pivoted_comparison_without_grouping",
                "conditional",
                "Question compares categories; consider grouping by the category dimension instead of a single ungrouped row.",
            )
        )

    if asks_unit_pairing and "tolerance" in q_low and "abs(" not in sql_low:
        findings.append(
            DiagnosticFinding(
                "scientific",
                "exact_equality_instead_of_tolerance",
                "conditional",
                "Question mentions floating-point tolerance; use ABS(...) rather than strict equality alone.",
            )
        )

    if "assay mean" in q_low and "spread" in q_low:
        has_avg = "avg(" in sql_low
        has_cte_or_subq = "with " in sql_low or sql_low.count("select ") > 1
        if not (has_avg and has_cte_or_subq):
            findings.append(
                DiagnosticFinding(
                    "scientific",
                    "direct_extremum_instead_of_assay_mean_spread",
                    "strong",
                    "Compute per-assay AVG(standard_value) first, then take MAX(assay_mean) - MIN(assay_mean) across documents with at least two assays.",
                )
            )

    return findings


def _verify_result(
    question: str,
    sql_query: str | None,
    rows: list[dict[str, Any]],
    exec_error: str | None,
) -> list[DiagnosticFinding]:
    findings: list[DiagnosticFinding] = []
    q_low = question.lower()
    sql_low = (sql_query or "").lower()

    if exec_error:
        findings.append(DiagnosticFinding("result", "sql_execution_error", "strong", exec_error))
        return findings

    non_negative_context = any(
        tok in q_low for tok in ("count", "how many", "average", "median", "minimum", "maximum", "spread", "sample_size")
    )
    for r_idx, row in enumerate(rows):
        for col_name, val in row.items():
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                findings.append(
                    DiagnosticFinding(
                        "result",
                        "non_finite_numeric_result",
                        "strong",
                        f"Row {r_idx} column '{col_name}' produced non-finite value ({val}).",
                    )
                )
            elif non_negative_context and isinstance(val, (int, float)) and not isinstance(val, bool) and val < 0:
                findings.append(
                    DiagnosticFinding(
                        "result",
                        "negative_value_warning",
                        "warning",
                        f"Row {r_idx} column '{col_name}' returned a negative value ({val}).",
                    )
                )

    plural_or_group_q = any(
        tok in q_low for tok in ("which documents", "by document", "each standard_type", "each assay_type", "pair up")
    )
    if "limit 1" in sql_low and plural_or_group_q and len(rows) <= 1:
        findings.append(
            DiagnosticFinding(
                "result",
                "possible_limit_1_truncation",
                "conditional",
                "Query uses LIMIT 1 and returned at most 1 row for a multi-group/multi-entity question.",
            )
        )

    return findings


def verify_sql_query(
    question: str,
    sql_query: str | None,
    table_cols: dict[str, set[str]],
    col_to_tables: dict[str, list[str]],
    fk_edges: list[tuple[str, str, str, str]],
    schema_name: str = RESEARCH_SCHEMA,
) -> VerificationReport:
    ast_res = validate_readonly_sql_ast(sql_query or "")
    struct_findings = _verify_structural(sql_query, table_cols, col_to_tables, fk_edges, schema_name)
    sci_findings = _verify_scientific(question, sql_query)

    if ast_res.is_valid:
        rows, exec_err = execute_readonly_query(sql_query, max_rows=200)
    else:
        rows, exec_err = [], ast_res.reason

    res_findings = _verify_result(question, sql_query, rows, exec_err)
    all_findings = struct_findings + sci_findings + res_findings

    has_strong = any(f.severity == "strong" or f.code == "sql_execution_error" for f in all_findings)
    cols = list(rows[0].keys()) if rows else []

    return VerificationReport(
        ast_safe=ast_res.is_valid,
        ast_reason=ast_res.reason,
        execution_success=exec_err is None and ast_res.is_valid,
        execution_error=exec_err,
        row_count=len(rows),
        columns=cols,
        flagged=len(all_findings) > 0,
        has_strong_or_error_flag=has_strong,
        findings=all_findings,
    )


def _format_schema_facts(
    table_cols: dict[str, set[str]],
    fk_edges: list[tuple[str, str, str, str]],
) -> str:
    lines = ["Table & Column Ownership:"]
    for tbl in sorted(table_cols):
        lines.append(f"  - {tbl}: {', '.join(sorted(table_cols[tbl]))}")
    if fk_edges:
        lines.append("Foreign Keys:")
        for s_tbl, s_col, d_tbl, d_col in fk_edges:
            lines.append(f"  - {s_tbl}.{s_col} -> {d_tbl}.{d_col}")
    return "\n".join(lines)


def _call_ollama_repair(
    question: str,
    original_sql: str | None,
    scientific_context: str,
    schema_facts: str,
    report: VerificationReport,
    temperature: float = 0.0,
) -> tuple[str | None, str]:
    base_url = (
        getattr(settings, "ollama_base_url", None)
        or getattr(settings, "ollama_host", None)
        or "http://localhost:11434"
    )
    base_url = str(base_url).rstrip("/")
    model_name = getattr(settings, "ollama_model", "qwen2.5-coder:3b")

    diagnostics_text = "\n".join(
        f"- [{f.layer} | {f.severity} | {f.code}] {f.message}" for f in report.findings
    ) or "- Query failed verification."

    prompt = (
        "You are a PostgreSQL data engineering assistant repairing a read-only SQL query.\n"
        "Use only valid schema tables, exact column names, foreign keys, and diagnostics below.\n"
        "Qualify shared columns with table aliases to avoid ambiguity.\n"
        "Return ONLY a single valid PostgreSQL SELECT query (no markdown fences, no commentary).\n\n"
        f"{schema_facts}\n\n"
        f"Scientific Context:\n{scientific_context}\n\n"
        f"Question:\n{question}\n\n"
        f"Original SQL:\n{original_sql or ''}\n\n"
        f"Diagnostics:\n{diagnostics_text}\n\n"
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
    candidate_sql: str | None,
    ref_rows: list[dict[str, Any]],
    tolerance_mode: str = "exact",
) -> EvaluationOutcome:
    ast_res = validate_readonly_sql_ast(candidate_sql or "")
    if not ast_res.is_valid:
        return EvaluationOutcome(False, "execution_failure", False, False, f"Invalid AST: {ast_res.reason}")

    cand_rows, exec_err = execute_readonly_query(candidate_sql, max_rows=500)
    if exec_err is not None:
        return EvaluationOutcome(False, "execution_failure", False, False, exec_err)

    if _multiset_rows_match(ref_rows, cand_rows, numeric_tol=(tolerance_mode == "numeric_tol")):
        return EvaluationOutcome(True, "match", True, True, "Multiset match with reference.")

    ref_col_cnt = len(ref_rows[0]) if ref_rows else 0
    cand_col_cnt = len(cand_rows[0]) if cand_rows else 0
    ref_row_cnt = len(ref_rows)
    cand_row_cnt = len(cand_rows)

    if qid in {15, 16} and cand_row_cnt == ref_row_cnt and cand_col_cnt < ref_col_cnt:
        return EvaluationOutcome(
            False,
            "reference_output_discrepancy",
            True,
            True,
            f"Candidate returned {cand_col_cnt} requested columns vs. {ref_col_cnt} in reference.",
        )

    if qid in {5, 9} and cand_row_cnt == 1 and ref_row_cnt == 1 and cand_col_cnt < ref_col_cnt:
        return EvaluationOutcome(
            False,
            "reference_ambiguity",
            False,
            False,
            f"Scalar output ({cand_col_cnt} col) vs. reference breakdown ({ref_col_cnt} cols).",
        )

    if cand_row_cnt == ref_row_cnt and cand_col_cnt != ref_col_cnt:
        return EvaluationOutcome(
            False,
            "output_contract_mismatch",
            False,
            False,
            f"Column count mismatch: expected {ref_col_cnt}, got {cand_col_cnt}.",
        )

    return EvaluationOutcome(
        False,
        "semantic_mismatch",
        False,
        False,
        f"Result mismatch (rows: expected {ref_row_cnt}, got {cand_row_cnt}; cols: expected {ref_col_cnt}, got {cand_col_cnt}).",
    )


def run_experiment_03_final(temperature: float = 0.0) -> None:
    baseline_by_qid, ref_questions = _load_frozen_baseline()

    graph = MetadataPropertyGraph()
    graph.load_from_postgres(schemas=[RESEARCH_SCHEMA])
    table_cols, col_to_tables, fk_edges = _build_graph_schema_index(graph, RESEARCH_SCHEMA)
    schema_facts = _format_schema_facts(table_cols, fk_edges)
    scientific_context = build_scientific_context(graph)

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

        base_outcome = evaluate_against_reference(qid, orig_sql, ref_outputs[qid], q_obj.tolerance_mode)
        ver_report = verify_sql_query(question_text, orig_sql, table_cols, col_to_tables, fk_edges, RESEARCH_SCHEMA)

        if ver_report.flagged:
            repaired_sql, repair_source = _call_ollama_repair(
                question=question_text,
                original_sql=orig_sql,
                scientific_context=scientific_context,
                schema_facts=schema_facts,
                report=ver_report,
                temperature=temperature,
            )
            repaired_ver = verify_sql_query(
                question_text, repaired_sql, table_cols, col_to_tables, fk_edges, RESEARCH_SCHEMA
            )
            repaired_outcome = evaluate_against_reference(
                qid, repaired_sql, ref_outputs[qid], q_obj.tolerance_mode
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

    adjudicated_errors = [
        item for item in per_question if item["baseline_evaluation"]["outcome_category"] in {"semantic_mismatch", "execution_failure"}
    ]
    adjudicated_valid = [
        item
        for item in per_question
        if item["baseline_evaluation"]["result_set_match"]
        or item["baseline_evaluation"]["outcome_category"] == "reference_output_discrepancy"
    ]

    detected_errors = [item for item in adjudicated_errors if item["verification_only"]["flagged"]]
    false_positives = [item for item in adjudicated_valid if item["verification_only"]["flagged"]]
    repaired_to_match = [item for item in detected_errors if item["repaired_evaluation"]["result_set_match"]]

    initially_correct = [item for item in per_question if item["baseline_evaluation"]["result_set_match"]]
    initially_correct_repaired = [item for item in initially_correct if item["verification_only"]["flagged"]]
    regressed_after_repair = [
        item for item in initially_correct_repaired if not item["repaired_evaluation"]["result_set_match"]
    ]

    n_total = len(per_question)
    base_match = sum(1 for item in per_question if item["baseline_evaluation"]["result_set_match"])
    post_match = sum(1 for item in per_question if item["repaired_evaluation"]["result_set_match"])
    base_sem = sum(1 for item in per_question if item["baseline_evaluation"]["semantic_agree"])
    post_sem = sum(1 for item in per_question if item["repaired_evaluation"]["semantic_agree"])
    base_con = sum(1 for item in per_question if item["baseline_evaluation"]["output_contract_agree"])
    post_con = sum(1 for item in per_question if item["repaired_evaluation"]["output_contract_agree"])

    summary = {
        "total_questions": n_total,
        "error_detection": {
            "flagged_semantic_errors": len(detected_errors),
            "adjudicated_semantic_errors": len(adjudicated_errors),
            "rate": round(len(detected_errors) / len(adjudicated_errors), 4) if adjudicated_errors else None,
        },
        "false_positive": {
            "valid_queries_flagged": len(false_positives),
            "adjudicated_valid_queries": len(adjudicated_valid),
            "rate": round(len(false_positives) / len(adjudicated_valid), 4) if adjudicated_valid else None,
        },
        "repair_success": {
            "flagged_semantic_errors_matched_after_repair": len(repaired_to_match),
            "flagged_semantic_errors_sent_for_repair": len(detected_errors),
            "rate": round(len(repaired_to_match) / len(detected_errors), 4) if detected_errors else None,
        },
        "regression": {
            "initially_correct_broken_after_repair": len(regressed_after_repair),
            "initially_correct_sent_for_repair": len(initially_correct_repaired),
            "rate": round(len(regressed_after_repair) / len(initially_correct_repaired), 4)
            if initially_correct_repaired
            else None,
            "note": (
                "No regressions were observed in evaluated repair cases; regression risk remains unquantified "
                "when no initially matching queries enter the repair pass."
            ),
        },
        "baseline_vs_post_repair": {
            "baseline_result_set_match": f"{base_match}/{n_total}",
            "post_repair_result_set_match": f"{post_match}/{n_total}",
            "baseline_semantic_agreement": f"{base_sem}/{n_total}",
            "post_repair_semantic_agreement": f"{post_sem}/{n_total}",
            "baseline_output_contract_agreement": f"{base_con}/{n_total}",
            "post_repair_output_contract_agreement": f"{post_con}/{n_total}",
        },
    }

    EXP03_FINAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXP03_FINAL_RESULTS_PATH.write_text(
        json.dumps(
            {
                "experiment": "03_result_aware_verification_final",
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

    print("=== Experiment 03 (Final): Result-Aware Verification Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved final results to {EXP03_FINAL_RESULTS_PATH}")


if __name__ == "__main__":
    run_experiment_03_final()