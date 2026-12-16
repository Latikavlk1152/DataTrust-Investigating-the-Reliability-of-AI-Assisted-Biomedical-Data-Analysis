"""Metadata property graph, BFS/DFS pathfinding, and column entity matching."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import time
from typing import Any

import numpy as np
from sqlalchemy import create_engine, text

from config.settings import settings
from src.storage_engine.schema import RESEARCH_SCHEMA

try:
    import ollama
except ImportError:  # pragma: no cover
    ollama = None


SCIENTIFIC_COLUMN_ROLES: dict[str, dict[str, str]] = {
    "document_chembl_id": {
        "scientific_role": "study_identifier",
        "hierarchy_level": "document",
        "context_note": "Publication/study grouping; one document may contain multiple assays.",
    },
    "assay_chembl_id": {
        "scientific_role": "assay_identifier",
        "hierarchy_level": "assay",
        "context_note": "Experimental assay condition; links observations to a single document.",
    },
    "activity_id": {
        "scientific_role": "observation_identifier",
        "hierarchy_level": "bioactivity",
        "context_note": "Source ChEMBL activity record identifier.",
    },
    "molecule_chembl_id": {
        "scientific_role": "compound_identifier",
        "hierarchy_level": "bioactivity",
        "context_note": "Tested compound identifier.",
    },
    "raw_type": {
        "scientific_role": "measurement_type_raw",
        "hierarchy_level": "bioactivity",
        "context_note": "Reported activity endpoint type prior to standardization.",
    },
    "raw_relation": {
        "scientific_role": "measurement_relation_raw",
        "hierarchy_level": "bioactivity",
        "context_note": "Reported relational operator (=, >, <, etc.).",
    },
    "raw_value": {
        "scientific_role": "measurement_value_raw",
        "hierarchy_level": "bioactivity",
        "context_note": "Original reported numeric measurement; NULL preserves missingness.",
    },
    "raw_units": {
        "scientific_role": "measurement_unit_raw",
        "hierarchy_level": "bioactivity",
        "context_note": "Original unit string (e.g., uM, nM, %, s-1, M-1-s-1).",
    },
    "standard_type": {
        "scientific_role": "measurement_type_standardized",
        "hierarchy_level": "bioactivity",
        "context_note": "Standardized endpoint type (e.g., IC50, Ki, Inhibition, kon, k_off); do not pool across incompatible types blindly.",
    },
    "standard_relation": {
        "scientific_role": "measurement_relation_standardized",
        "hierarchy_level": "bioactivity",
        "context_note": "Standardized relational operator.",
    },
    "standard_value": {
        "scientific_role": "measurement_value_standardized",
        "hierarchy_level": "bioactivity",
        "context_note": "Standardized numeric activity value; NULL indicates missing or unstandardized value.",
    },
    "standard_units": {
        "scientific_role": "measurement_unit_standardized",
        "hierarchy_level": "bioactivity",
        "context_note": "Standardized unit (e.g., nM, %); check alongside standard_type and raw_units.",
    },
    "data_validity_comment": {
        "scientific_role": "validity_flag",
        "hierarchy_level": "bioactivity",
        "context_note": "ChEMBL curation flag (e.g., Outside typical range, Potential transcription error); NULL means unflagged, not guaranteed error-free.",
    },
    "data_validity_description": {
        "scientific_role": "validity_explanation",
        "hierarchy_level": "bioactivity",
        "context_note": "Detailed explanation of ChEMBL data_validity_comment.",
    },
}

TABLE_SCIENTIFIC_METADATA: dict[str, dict[str, str]] = {
    "dim_documents": {
        "hierarchy_level": "document",
        "description": "Biomedical publications/studies linked to ChEMBL target bioactivity records.",
    },
    "dim_assays": {
        "hierarchy_level": "assay",
        "description": "Experimental assays belonging to a parent document (dim_documents.document_chembl_id).",
    },
    "fact_bioactivities": {
        "hierarchy_level": "bioactivity",
        "description": "Activity measurements linked to dim_assays via assay_chembl_id; document is reached via dim_assays.",
    },
    "dataset_provenance": {
        "hierarchy_level": "provenance",
        "description": "Snapshot retrieval metadata, API endpoint, target ID, sample size, and license/terms.",
    },
    "experiment_perturbations": {
        "hierarchy_level": "experiment_audit",
        "description": "Controlled error-injection records kept separate from unmodified fact_bioactivities rows.",
    },
}


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    node_type: str  # "schema" | "table" | "column"
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source: str
    target: str
    edge_type: str  # "HAS_TABLE" | "HAS_COLUMN" | "FOREIGN_KEY" | "SCIENTIFIC_HIERARCHY" | "SEMANTIC_MATCH"
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class MetadataPropertyGraph:
    """Directed property graph backed by hash-table node lookup and adjacency lists."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.adj: dict[str, list[GraphEdge]] = {}
        self._embeddings: dict[str, np.ndarray] = {}

    def add_node(self, node: GraphNode) -> None:
        self.nodes[node.node_id] = node
        self.adj.setdefault(node.node_id, [])

    def add_edge(self, edge: GraphEdge) -> None:
        if edge.source not in self.nodes:
            raise KeyError(f"Source node '{edge.source}' not present in graph.")
        if edge.target not in self.nodes:
            raise KeyError(f"Target node '{edge.target}' not present in graph.")
        self.adj.setdefault(edge.source, []).append(edge)

    def bfs_shortest_path(self, start_id: str, goal_id: str) -> list[str]:
        """Find shortest path between two metadata nodes using BFS. Time: O(V + E)."""
        if start_id not in self.nodes or goal_id not in self.nodes:
            return []
        if start_id == goal_id:
            return [start_id]

        queue: deque[str] = deque([start_id])
        parent: dict[str, str | None] = {start_id: None}

        while queue:
            current = queue.popleft()
            if current == goal_id:
                path: list[str] = []
                node: str | None = current
                while node is not None:
                    path.append(node)
                    node = parent[node]
                path.reverse()
                return path

            for edge in self.adj.get(current, []):
                nxt = edge.target
                if nxt not in parent:
                    parent[nxt] = current
                    queue.append(nxt)

        return []

    def dfs_lineage(self, start_id: str, edge_types: set[str] | None = None) -> list[str]:
        """Traverse reachable lineage/dependency nodes using iterative DFS. Time: O(V + E)."""
        if start_id not in self.nodes:
            return []

        visited: set[str] = set()
        traversal_order: list[str] = []
        stack: list[str] = [start_id]

        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            traversal_order.append(current)

            neighbors = self.adj.get(current, [])
            for edge in reversed(neighbors):
                if edge_types is None or edge.edge_type in edge_types:
                    if edge.target not in visited:
                        stack.append(edge.target)

        return traversal_order

    @staticmethod
    def _token_set(identifier: str) -> set[str]:
        normalized = identifier.replace(".", "_").replace("-", "_").lower()
        return {tok for tok in normalized.split("_") if tok}

    @staticmethod
    def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
        if denom == 0.0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / denom)

    def _get_embedding(self, text_repr: str) -> np.ndarray | None:
        if text_repr in self._embeddings:
            return self._embeddings[text_repr]
        if ollama is None:
            return None
        try:
            resp = ollama.embeddings(model=settings.embedding_model, prompt=text_repr)
            emb = np.array(resp["embedding"], dtype=np.float64)
            self._embeddings[text_repr] = emb
            return emb
        except Exception:
            return None

    def compute_column_similarity(self, col_a_id: str, col_b_id: str) -> float:
        """Compute hybrid similarity (token Jaccard + sequence ratio + optional embedding cosine)."""
        node_a = self.nodes[col_a_id]
        node_b = self.nodes[col_b_id]

        tokens_a = self._token_set(node_a.name)
        tokens_b = self._token_set(node_b.name)
        union = tokens_a | tokens_b
        jaccard = (len(tokens_a & tokens_b) / len(union)) if union else 0.0

        seq_ratio = SequenceMatcher(None, node_a.name.lower(), node_b.name.lower()).ratio()

        dtype_a = str(node_a.attributes.get("data_type", "")).lower()
        dtype_b = str(node_b.attributes.get("data_type", "")).lower()
        type_bonus = 0.1 if (dtype_a and dtype_a == dtype_b) else 0.0

        base_score = min(1.0, 0.55 * jaccard + 0.35 * seq_ratio + type_bonus)

        emb_a = self._get_embedding(f"{node_a.node_id} ({dtype_a})")
        emb_b = self._get_embedding(f"{node_b.node_id} ({dtype_b})")
        if emb_a is not None and emb_b is not None:
            cos_sim = max(0.0, self._cosine_similarity(emb_a, emb_b))
            return round(0.65 * base_score + 0.35 * cos_sim, 4)

        return round(base_score, 4)

    def discover_candidate_links(self, threshold: float = 0.45) -> list[tuple[str, str, float]]:
        """Greedy candidate entity-matching pass across cross-table columns."""
        col_ids = [nid for nid, n in self.nodes.items() if n.node_type == "column"]
        candidates: list[tuple[str, str, float]] = []

        for i in range(len(col_ids)):
            for j in range(i + 1, len(col_ids)):
                id_a, id_b = col_ids[i], col_ids[j]
                tbl_a = self.nodes[id_a].attributes.get("table")
                tbl_b = self.nodes[id_b].attributes.get("table")
                if tbl_a == tbl_b:
                    continue
                score = self.compute_column_similarity(id_a, id_b)
                if score >= threshold:
                    candidates.append((id_a, id_b, score))

        candidates.sort(key=lambda item: item[2], reverse=True)
        return candidates

    def load_from_postgres(self, schemas: list[str] | tuple[str, ...] | None = None) -> None:
        """Dynamically hydrate metadata graph from PostgreSQL information_schema and foreign keys."""
        target_schemas = list(schemas) if schemas else [RESEARCH_SCHEMA]
        engine = create_engine(settings.database_url)

        col_query = text(
            """
            SELECT
                c.table_schema,
                c.table_name,
                c.column_name,
                c.data_type,
                c.is_nullable,
                pg_catalog.col_description(format('%I.%I', c.table_schema, c.table_name)::regclass, c.ordinal_position) AS col_comment
            FROM information_schema.columns AS c
            WHERE c.table_schema = ANY(:schemas)
            ORDER BY c.table_schema, c.table_name, c.ordinal_position;
            """
        )
        fk_query = text(
            """
            SELECT
                tc.table_schema AS src_schema,
                tc.table_name AS src_table,
                kcu.column_name AS src_col,
                ccu.table_schema AS dst_schema,
                ccu.table_name AS dst_table,
                ccu.column_name AS dst_col
            FROM information_schema.table_constraints AS tc
            JOIN information_schema.key_column_usage AS kcu
                ON tc.constraint_name = kcu.constraint_name
                AND tc.table_schema = kcu.table_schema
            JOIN information_schema.constraint_column_usage AS ccu
                ON ccu.constraint_name = tc.constraint_name
                AND ccu.table_schema = tc.table_schema
            WHERE tc.constraint_type = 'FOREIGN KEY'
              AND tc.table_schema = ANY(:schemas);
            """
        )

        with engine.connect() as conn:
            col_rows = conn.execute(col_query, {"schemas": target_schemas}).fetchall()
            fk_rows = conn.execute(fk_query, {"schemas": target_schemas}).fetchall()

        for schema_name, table_name, col_name, data_type, is_nullable, col_comment in col_rows:
            schema_id = f"schema:{schema_name}"
            table_id = f"table:{schema_name}.{table_name}"
            col_id = f"col:{schema_name}.{table_name}.{col_name}"

            if schema_id not in self.nodes:
                self.add_node(GraphNode(schema_id, "schema", schema_name))
            if table_id not in self.nodes:
                tbl_meta = dict(TABLE_SCIENTIFIC_METADATA.get(table_name, {}))
                tbl_meta["schema"] = schema_name
                self.add_node(GraphNode(table_id, "table", table_name, tbl_meta))
                self.add_edge(GraphEdge(schema_id, table_id, "HAS_TABLE"))

            col_attrs: dict[str, Any] = {
                "schema": schema_name,
                "table": table_name,
                "data_type": data_type,
                "is_nullable": is_nullable,
            }
            if col_comment:
                col_attrs["db_comment"] = col_comment
            if col_name in SCIENTIFIC_COLUMN_ROLES:
                col_attrs.update(SCIENTIFIC_COLUMN_ROLES[col_name])

            self.add_node(GraphNode(col_id, "column", col_name, col_attrs))
            self.add_edge(GraphEdge(table_id, col_id, "HAS_COLUMN"))

        for src_schema, src_table, src_col, dst_schema, dst_table, dst_col in fk_rows:
            src_col_id = f"col:{src_schema}.{src_table}.{src_col}"
            dst_col_id = f"col:{dst_schema}.{dst_table}.{dst_col}"
            src_tbl_id = f"table:{src_schema}.{src_table}"
            dst_tbl_id = f"table:{dst_schema}.{dst_table}"

            if src_col_id in self.nodes and dst_col_id in self.nodes:
                self.add_edge(GraphEdge(src_col_id, dst_col_id, "FOREIGN_KEY", weight=1.0))
                self.add_edge(GraphEdge(dst_col_id, src_col_id, "FOREIGN_KEY", weight=1.0))
            if src_tbl_id in self.nodes and dst_tbl_id in self.nodes:
                self.add_edge(GraphEdge(src_tbl_id, dst_tbl_id, "FOREIGN_KEY", weight=1.0))
                self.add_edge(GraphEdge(dst_tbl_id, src_tbl_id, "FOREIGN_KEY", weight=1.0))

        # Add explicit scientific hierarchy edges for document -> assay -> bioactivity when present
        for sch in target_schemas:
            doc_tbl = f"table:{sch}.dim_documents"
            assay_tbl = f"table:{sch}.dim_assays"
            bio_tbl = f"table:{sch}.fact_bioactivities"
            if doc_tbl in self.nodes and assay_tbl in self.nodes:
                self.add_edge(
                    GraphEdge(
                        doc_tbl,
                        assay_tbl,
                        "SCIENTIFIC_HIERARCHY",
                        weight=1.0,
                        metadata={"relation": "1_to_many_document_to_assay"},
                    )
                )
            if assay_tbl in self.nodes and bio_tbl in self.nodes:
                self.add_edge(
                    GraphEdge(
                        assay_tbl,
                        bio_tbl,
                        "SCIENTIFIC_HIERARCHY",
                        weight=1.0,
                        metadata={"relation": "1_to_many_assay_to_bioactivity"},
                    )
                )

    def flat_catalog_search(self, keyword: str) -> list[str]:
        """Linear O(V) scan over all metadata nodes matching a keyword."""
        needle = keyword.lower()
        return [
            nid
            for nid, node in self.nodes.items()
            if needle in node.name.lower() or needle in nid.lower()
        ]

    def graph_guided_search(self, start_id: str, target_keyword: str) -> dict[str, Any]:
        """Graph traversal search using BFS from a start node to locate matching metadata nodes."""
        t0 = time.perf_counter()
        visited_count = 0
        matched_paths: list[list[str]] = []

        if start_id not in self.nodes:
            return {"matches": [], "visited_nodes": 0, "elapsed_ms": 0.0}

        needle = target_keyword.lower()
        queue: deque[tuple[str, list[str]]] = deque([(start_id, [start_id])])
        visited: set[str] = {start_id}

        while queue:
            current, path = queue.popleft()
            visited_count += 1
            node = self.nodes[current]
            if needle in node.name.lower() or needle in current.lower():
                matched_paths.append(path)

            for edge in self.adj.get(current, []):
                if edge.target not in visited:
                    visited.add(edge.target)
                    queue.append((edge.target, path + [edge.target]))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "matches": matched_paths,
            "visited_nodes": visited_count,
            "elapsed_ms": round(elapsed_ms, 4),
        }