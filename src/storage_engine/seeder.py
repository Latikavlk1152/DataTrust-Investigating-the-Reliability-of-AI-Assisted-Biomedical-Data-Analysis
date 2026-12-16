"""Snapshot loader and integrity verifier for DataTrust 2.0 ChEMBL discovery data."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import Session

from config.settings import settings
from src.storage_engine.schema import (
    RESEARCH_SCHEMA,
    Base,
    DatasetProvenance,
    DimAssay,
    DimDocument,
    ExperimentPerturbation,
    FactBioactivity,
    init_database,
)

DEFAULT_SNAPSHOT_PATH = Path("data/discovery/chembl_expanded_sample.json")
CHEMBL_ACTIVITY_ENDPOINT = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
CHEMBL_LICENSE_NOTE = (
    "EMBL-EBI ChEMBL data reuse is governed by EMBL-EBI Terms of Use and dataset-specific "
    "licences (commonly CC BY-SA 3.0 / CC BY 4.0); verify per-dataset licence before redistribution."
)


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s != "" else None


def _clean_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _clean_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def extract_records_from_snapshot(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract deduplicated activity records while preserving original IDs and missing values."""
    raw_rows: list[dict[str, Any]] = []
    pages = payload.get("pages")
    if isinstance(pages, list):
        for page in pages:
            if isinstance(page, dict) and isinstance(page.get("activities"), list):
                raw_rows.extend(page["activities"])
    elif isinstance(payload.get("activities"), list):
        raw_rows.extend(payload["activities"])
    elif isinstance(payload.get("response"), dict) and isinstance(payload["response"].get("activities"), list):
        raw_rows.extend(payload["response"]["activities"])

    seen_ids: set[int] = set()
    duplicate_count = 0
    deduped: list[dict[str, Any]] = []

    for row in raw_rows:
        aid = _clean_int(row.get("activity_id"))
        if aid is None:
            raise ValueError("Encountered ChEMBL activity record missing a valid integer activity_id.")
        if aid in seen_ids:
            duplicate_count += 1
            continue
        seen_ids.add(aid)
        deduped.append(row)

    if duplicate_count:
        print(f"[info] Deduplicated {duplicate_count} repeated activity_id rows across snapshot pages.")
    return deduped


def _parse_retrieved_at(raw_ts: Any) -> datetime:
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.strip())
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def reset_research_schema(*, drop_first: bool = True) -> None:
    """Optionally drop and recreate bio_research tables cleanly."""
    engine = create_engine(settings.database_url)
    with engine.connect() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {RESEARCH_SCHEMA};"))
        conn.commit()
    if drop_first:
        Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def run_integrity_checks(session: Session, expected_activities: int) -> dict[str, Any]:
    """Verify primary/foreign keys, null preservation, and snapshot row counts."""
    doc_count = session.scalar(select(func.count()).select_from(DimDocument)) or 0
    assay_count = session.scalar(select(func.count()).select_from(DimAssay)) or 0
    act_count = session.scalar(select(func.count()).select_from(FactBioactivity)) or 0
    prov_count = session.scalar(select(func.count()).select_from(DatasetProvenance)) or 0
    pert_count = session.scalar(select(func.count()).select_from(ExperimentPerturbation)) or 0

    orphan_assays = session.execute(
        text(
            f"""
            SELECT COUNT(*)
            FROM {RESEARCH_SCHEMA}.dim_assays a
            LEFT JOIN {RESEARCH_SCHEMA}.dim_documents d
              ON a.document_chembl_id = d.document_chembl_id
            WHERE d.document_chembl_id IS NULL;
            """
        )
    ).scalar_one()

    orphan_activities = session.execute(
        text(
            f"""
            SELECT COUNT(*)
            FROM {RESEARCH_SCHEMA}.fact_bioactivities f
            LEFT JOIN {RESEARCH_SCHEMA}.dim_assays a
              ON f.assay_chembl_id = a.assay_chembl_id
            WHERE a.assay_chembl_id IS NULL;
            """
        )
    ).scalar_one()

    null_raw_val = session.scalar(
        select(func.count()).select_from(FactBioactivity).where(FactBioactivity.raw_value.is_(None))
    ) or 0
    null_std_val = session.scalar(
        select(func.count()).select_from(FactBioactivity).where(FactBioactivity.standard_value.is_(None))
    ) or 0

    if act_count != expected_activities:
        raise RuntimeError(
            f"Row count mismatch: loaded {act_count} fact_bioactivities rows, expected {expected_activities}."
        )
    if orphan_assays > 0 or orphan_activities > 0:
        raise RuntimeError(
            f"Foreign key integrity failure: orphan_assays={orphan_assays}, orphan_activities={orphan_activities}."
        )

    report = {
        "provenance_rows": prov_count,
        "documents": doc_count,
        "assays": assay_count,
        "bioactivities": act_count,
        "perturbations": pert_count,
        "orphan_assays": orphan_assays,
        "orphan_activities": orphan_activities,
        "null_raw_values": null_raw_val,
        "null_standard_values": null_std_val,
    }
    print("=== Integrity & Row-Count Verification ===")
    for k, v in report.items():
        print(f"  {k:22s}: {v}")
    return report


def seed_from_snapshot(
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    *,
    reset: bool = True,
) -> dict[str, Any]:
    """Load a ChEMBL discovery JSON snapshot into PostgreSQL without mutating source values."""
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {snapshot_path}")

    payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    records = extract_records_from_snapshot(payload)
    if not records:
        raise ValueError(f"No activity records found in snapshot: {snapshot_path}")

    init_database()
    if reset:
        reset_research_schema(drop_first=True)

    target_id = _clean_str(payload.get("target_chembl_id")) or _clean_str(records[0].get("target_chembl_id"))
    retrieved_at = _parse_retrieved_at(payload.get("fetched_at_utc"))
    page_meta = payload.get("page_meta") if isinstance(payload.get("page_meta"), dict) else {}

    engine = create_engine(settings.database_url)
    with Session(engine) as session:
        prov = DatasetProvenance(
            source_resource="EMBL-EBI ChEMBL",
            api_endpoint=CHEMBL_ACTIVITY_ENDPOINT,
            target_chembl_id=target_id,
            retrieved_at_utc=retrieved_at,
            reported_sample_size=len(records),
            query_params_json=json.dumps(
                {
                    "target_chembl_id": target_id,
                    "snapshot_total_count_meta": page_meta.get("total_count"),
                    "pages_count": len(payload.get("pages", [])) if isinstance(payload.get("pages"), list) else 1,
                }
            ),
            snapshot_filename=str(snapshot_path),
            license_terms=CHEMBL_LICENSE_NOTE,
        )
        session.add(prov)
        session.flush()

        seen_docs: set[str] = set()
        seen_assays: set[str] = set()
        doc_objs: list[DimDocument] = []
        assay_objs: list[DimAssay] = []
        activity_objs: list[FactBioactivity] = []

        for row in records:
            doc_id = _clean_str(row.get("document_chembl_id"))
            assay_id = _clean_str(row.get("assay_chembl_id"))
            if not doc_id or not assay_id:
                raise ValueError(
                    f"Record activity_id={row.get('activity_id')} is missing document_chembl_id or assay_chembl_id."
                )

            if doc_id not in seen_docs:
                seen_docs.add(doc_id)
                doc_objs.append(
                    DimDocument(
                        document_chembl_id=doc_id,
                        source_label="EMBL-EBI ChEMBL REST API",
                        target_chembl_id=_clean_str(row.get("target_chembl_id")) or target_id,
                        provenance_id=prov.provenance_id,
                    )
                )

            if assay_id not in seen_assays:
                seen_assays.add(assay_id)
                assay_objs.append(
                    DimAssay(
                        assay_chembl_id=assay_id,
                        document_chembl_id=doc_id,
                        target_chembl_id=_clean_str(row.get("target_chembl_id")) or target_id,
                        assay_type=_clean_str(row.get("assay_type")),
                        assay_description=_clean_str(row.get("assay_description")),
                    )
                )

            aid = _clean_int(row.get("activity_id"))
            assert aid is not None
            activity_objs.append(
                FactBioactivity(
                    activity_id=aid,
                    assay_chembl_id=assay_id,
                    molecule_chembl_id=_clean_str(row.get("molecule_chembl_id")),
                    raw_type=_clean_str(row.get("type")),
                    raw_relation=_clean_str(row.get("relation")),
                    raw_value=_clean_float(row.get("value")),
                    raw_units=_clean_str(row.get("units")),
                    standard_type=_clean_str(row.get("standard_type")),
                    standard_relation=_clean_str(row.get("standard_relation")),
                    standard_value=_clean_float(row.get("standard_value")),
                    standard_units=_clean_str(row.get("standard_units")),
                    data_validity_comment=_clean_str(row.get("data_validity_comment")),
                    data_validity_description=_clean_str(row.get("data_validity_description")),
                )
            )

        session.add_all(doc_objs)
        session.add_all(assay_objs)
        session.add_all(activity_objs)
        session.commit()

        return run_integrity_checks(session, expected_activities=len(activity_objs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed DataTrust bio_research schema from ChEMBL snapshot.")
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help="Path to ChEMBL discovery JSON snapshot.",
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Append/keep existing tables instead of resetting bio_research tables before seeding.",
    )
    args = parser.parse_args()

    seed_from_snapshot(snapshot_path=args.snapshot, reset=not args.no_reset)


if __name__ == "__main__":
    main()