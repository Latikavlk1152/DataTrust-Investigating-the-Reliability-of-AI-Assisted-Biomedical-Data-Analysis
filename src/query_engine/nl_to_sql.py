"""Graph-grounded natural language to SQL engine with sqlglot AST guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import sqlglot
from sqlglot import exp
from sqlalchemy import create_engine, text

from config.settings import settings
from src.graph_discovery.metadata_graph import MetadataPropertyGraph

try:
    import ollama
except ImportError:  # pragma: no cover
    ollama = None


ContextMode = Literal["flat", "scientific"]

FORBIDDEN_AST_NODES = (
    exp.Drop,
    exp.Delete,
    exp.Update,
    exp.Insert,
    exp.Alter,
    exp.TruncateTable,
    exp.Create,
    exp.Grant,
    exp.Revoke,
)


@dataclass
class SQLValidationResult:
    is_valid: bool
    reason: str
    normalized_sql: str | None = None


def validate_readonly_sql_ast(sql_query: str, dialect: str = "postgres") -> SQLValidationResult:
    """Parse SQL into an AST via sqlglot and enforce single-statement read-only SELECT/CTE safety."""
    cleaned = (sql_query or "").strip()
    if not cleaned:
        return SQLValidationResult(False, "Empty SQL query.")

    try:
        statements = sqlglot.parse(cleaned, read=dialect)
    except Exception as exc:
        return SQLValidationResult(False, f"SQL parse error: {exc}")

    valid_stmts = [s for s in statements if s is not None]
    if len(valid_stmts) != 1:
        return SQLValidationResult(False, "Only a single SQL statement is permitted.")

    stmt = valid_stmts[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        return SQLValidationResult(
            False,
            f"Statement type '{type(stmt).__name__}' is not allowed; only SELECT is permitted.",
        )

    for node in stmt.walk():
        if isinstance(node, FORBIDDEN_AST_NODES):
            return SQLValidationResult(False, f"Forbidden SQL operation detected: {type(node).__name__}.")

    normalized = stmt.sql(dialect=dialect, pretty=True)
    return SQLValidationResult(True, "Valid read-only SELECT query.", normalized_sql=normalized)


def _collect_tables_and_columns(graph: MetadataPropertyGraph) -> dict[str, dict[str, Any]]:
    tables: dict[str, dict[str, Any]] = {}
    for node_id, node in graph.nodes.items():
        if node.node_type == "table":
            tbl_name = f"{node.attributes.get('schema', '')}.{node.name}".lstrip(".")
            tables.setdefault(
                tbl_name,
                {
                    "description": node.attributes.get("description", ""),
                    "hierarchy_level": node.attributes.get("hierarchy_level", ""),
                    "columns": [],
                },
            )
            if node.attributes.get("description"):
                tables[tbl_name]["description"] = node.attributes["description"]
            if node.attributes.get("hierarchy_level"):
                tables[tbl_name]["hierarchy_level"] = node.attributes["hierarchy_level"]
        elif node.node_type == "column":
            tbl_name = f"{node.attributes.get('schema', '')}.{node.attributes.get('table', '')}".lstrip(".")
            tables.setdefault(
                tbl_name,
                {"description": "", "hierarchy_level": "", "columns": []},
            )
            tables[tbl_name]["columns"].append((node.name, node.attributes))
    return tables


def build_flat_schema_context(graph: MetadataPropertyGraph) -> str:
    """Approach A: table names, column names, SQL data types, and basic table descriptions."""
    tables = _collect_tables_and_columns(graph)
    lines = ["Flat Database Schema (Tables, Columns, Data Types):"]
    for tbl_name in sorted(tables):
        info = tables[tbl_name]
        desc = info["description"] or "Database table."
        col_specs = [f"{col_name} ({attrs.get('data_type', 'unknown')})" for col_name, attrs in info["columns"]]
        lines.append(f"- {tbl_name}: {desc}")
        lines.append(f"  Columns: {', '.join(col_specs)}")
    return "\n".join(lines)


def build_scientific_context(graph: MetadataPropertyGraph) -> str:
    """Approach B: flat schema plus FKs, document->assay->observation hierarchy, units & validity flags."""
    flat_part = build_flat_schema_context(graph)
    tables = _collect_tables_and_columns(graph)

    fk_links: list[str] = []
    seen_fk: set[tuple[str, str]] = set()
    hierarchy_links: list[str] = []

    for _, edges in graph.adj.items():
        for edge in edges:
            if edge.edge_type == "FOREIGN_KEY" and edge.source.startswith("col:"):
                pair = tuple(sorted([edge.source, edge.target]))
                if pair not in seen_fk:
                    seen_fk.add(pair)
                    fk_links.append(f"{edge.source.removeprefix('col:')} = {edge.target.removeprefix('col:')}")
            elif edge.edge_type == "SCIENTIFIC_HIERARCHY":
                src_name = edge.source.removeprefix("table:")
                dst_name = edge.target.removeprefix("table:")
                rel = edge.metadata.get("relation", "hierarchy")
                hierarchy_links.append(f"{src_name} -> {dst_name} ({rel})")

    role_notes: list[str] = []
    for tbl_name in sorted(tables):
        for col_name, attrs in tables[tbl_name]["columns"]:
            role = attrs.get("scientific_role")
            note = attrs.get("context_note")
            if role or note:
                role_notes.append(f"  * {tbl_name}.{col_name} [{role or 'attribute'}]: {note or ''}")

    lines = [
        flat_part,
        "\nForeign-Key Join Keys:",
    ]
    lines.extend([f"- {link}" for link in fk_links] or ["- None declared"])

    lines.append("\nScientific Hierarchy & Domain Rules:")
    lines.append("- Hierarchy is dim_documents (1) -> dim_assays (many) -> fact_bioactivities (many).")
    lines.append("- fact_bioactivities links to dim_assays via assay_chembl_id; reach dim_documents by joining dim_assays.")
    lines.append("- Preserve NULL values in raw_value/standard_value rather than treating missing measurements as zero.")
    lines.append("- Distinguish measurement endpoints (standard_type: IC50, Ki, Inhibition, kon, k_off, Ratio IC50) and compare raw_units vs. standard_units (e.g., uM vs. nM).")
    lines.append("- data_validity_comment records ChEMBL curation flags (e.g., 'Outside typical range', 'Potential transcription error'); NULL means unflagged, not guaranteed error-free.")
    lines.extend([f"- {h}" for h in hierarchy_links])

    if role_notes:
        lines.append("\nColumn Scientific Semantics:")
        lines.extend(role_notes)

    return "\n".join(lines)


def build_schema_context_from_graph(graph: MetadataPropertyGraph, context_mode: ContextMode = "scientific") -> str:
    """Return schema context string for either 'flat' (Approach A) or 'scientific' (Approach B)."""
    if context_mode == "flat":
        return build_flat_schema_context(graph)
    if context_mode == "scientific":
        return build_scientific_context(graph)
    raise ValueError(f"Unsupported context_mode: {context_mode}")


def generate_sql_from_question(
    question: str,
    graph: MetadataPropertyGraph,
    *,
    context_mode: ContextMode = "scientific",
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Generate and AST-validate a read-only PostgreSQL query without fabricating retail fallbacks."""
    schema_ctx = build_schema_context_from_graph(graph, context_mode=context_mode)
    prompt = (
        "You are a PostgreSQL biomedical data analyst. Generate ONLY a single read-only SELECT query "
        "using the exact schema provided below. Do not include markdown fences, commentary, or DML/DDL.\n\n"
        f"{schema_ctx}\n\n"
        f"Question: {question}\nSQL:"
    )

    if ollama is None:
        return {
            "question": question,
            "context_mode": context_mode,
            "model": settings.ollama_model,
            "temperature": temperature,
            "sql": None,
            "raw_response": None,
            "is_valid": False,
            "validation_message": "Ollama client is not installed; no fallback query generated.",
            "source_mode": "unavailable",
        }

    try:
        resp = ollama.generate(
            model=settings.ollama_model,
            prompt=prompt,
            options={"temperature": temperature},
        )
        raw_response = (resp.get("response") or "").strip()
    except Exception as exc:
        return {
            "question": question,
            "context_mode": context_mode,
            "model": settings.ollama_model,
            "temperature": temperature,
            "sql": None,
            "raw_response": None,
            "is_valid": False,
            "validation_message": f"Ollama generation failed: {exc}",
            "source_mode": "generation-error",
        }

    candidate = raw_response.removeprefix("```sql").removeprefix("```").removesuffix("```").strip()
    validation = validate_readonly_sql_ast(candidate)

    return {
        "question": question,
        "context_mode": context_mode,
        "model": settings.ollama_model,
        "temperature": temperature,
        "sql": validation.normalized_sql if validation.is_valid else candidate,
        "raw_response": raw_response,
        "is_valid": validation.is_valid,
        "validation_message": validation.reason,
        "source_mode": f"ollama:{settings.ollama_model}",
    }


def execute_readonly_query(sql_query: str | None, max_rows: int = 100) -> tuple[list[dict[str, Any]], str | None]:
    """Validate SQL AST and execute against PostgreSQL if valid."""
    if not sql_query:
        return [], "Blocked: no SQL query provided."

    check = validate_readonly_sql_ast(sql_query)
    if not check.is_valid or not check.normalized_sql:
        return [], f"Blocked by AST guardrail: {check.reason}"

    bounded_sql = f"SELECT * FROM ({check.normalized_sql.rstrip(';')}) AS safe_subq LIMIT {int(max_rows)};"
    try:
        engine = create_engine(settings.database_url)
        with engine.connect() as conn:
            rows = conn.execute(text(bounded_sql)).mappings().all()
        return [dict(r) for r in rows], None
    except Exception as exc:
        return [], f"Execution error: {exc}"