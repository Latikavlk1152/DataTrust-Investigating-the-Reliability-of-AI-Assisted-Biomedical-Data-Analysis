"""Expanded discovery probe for ChEMBL activities across documents and assays."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

CHEMBL_ACTIVITY_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
DEFAULT_TARGET_CHEMBL_ID = "CHEMBL203"
OUTPUT_DIR = Path("data/discovery")


def fetch_json(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 60,
    retries: int = 3,
) -> dict[str, Any]:
    full_url = f"{url}?{urlencode(params)}" if params else url
    req = Request(
        full_url,
        headers={
            "Accept": "application/json",
            "User-Agent": "DataTrust-Discovery/0.2 (research-evaluation)",
        },
    )
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt < retries:
                wait_s = attempt * 2
                print(f"[warn] attempt {attempt}/{retries} failed ({exc}); retrying in {wait_s}s...")
                time.sleep(wait_s)
            else:
                break
    raise RuntimeError(f"Failed fetching {full_url} after {retries} attempts: {last_exc}") from last_exc


def to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    m = sum(values) / len(values)
    if len(values) == 1:
        return round(m, 4), 0.0
    var = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return round(m, 4), round(math.sqrt(var), 4)


def fetch_diverse_chembl_sample(
    target_chembl_id: str,
    target_sample_size: int = 400,
    page_size: int = 50,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fetch records across multiple pages and diversify across documents/assays when available."""
    first_page = fetch_json(
        CHEMBL_ACTIVITY_URL,
        params={"target_chembl_id": target_chembl_id, "limit": page_size, "offset": 0},
    )
    page_meta = first_page.get("page_meta", {})
    total_count = int(page_meta.get("total_count") or 0)

    collected: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()
    for row in first_page.get("activities", []):
        aid = row.get("activity_id")
        if aid is not None and aid in seen_ids:
            continue
        if aid is not None:
            seen_ids.add(aid)
        collected.append(row)

    raw_pages: list[dict[str, Any]] = [first_page]

    if total_count > len(collected) and target_sample_size > len(collected):
        max_offset = max(0, total_count - page_size)
        num_extra_pages = max(1, (target_sample_size - len(collected) + page_size - 1) // page_size)
        step = max(page_size, (max_offset // max(1, num_extra_pages)) if max_offset > 0 else page_size)
        offsets = sorted(
            {
                min(max_offset, i * step)
                for i in range(1, num_extra_pages + 2)
                if i * step <= max_offset
            }
        )

        for off in offsets:
            if len(collected) >= target_sample_size:
                break
            page = fetch_json(
                CHEMBL_ACTIVITY_URL,
                params={"target_chembl_id": target_chembl_id, "limit": page_size, "offset": off},
            )
            raw_pages.append(page)
            for row in page.get("activities", []):
                aid = row.get("activity_id")
                if aid is not None and aid in seen_ids:
                    continue
                if aid is not None:
                    seen_ids.add(aid)
                collected.append(row)
                if len(collected) >= target_sample_size:
                    break

    return {"target_chembl_id": target_chembl_id, "page_meta": page_meta, "pages": raw_pages}, collected


def load_records_from_cache(cache_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load cached discovery JSON so analysis can run offline when the API is slow or returning 5xx."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache file not found: {cache_path}")
    raw_data = json.loads(cache_path.read_text(encoding="utf-8"))

    records: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()

    pages = raw_data.get("pages")
    if isinstance(pages, list):
        for page in pages:
            for row in page.get("activities", []):
                aid = row.get("activity_id")
                if aid is not None and aid in seen_ids:
                    continue
                if aid is not None:
                    seen_ids.add(aid)
                records.append(row)
    elif isinstance(raw_data.get("response"), dict):
        records = raw_data["response"].get("activities", [])

    return raw_data, records


def analyze_chembl_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = len(records)
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    std_types = Counter((r.get("standard_type") or "<NULL>") for r in records)
    std_rels = Counter((r.get("standard_relation") or "<NULL>") for r in records)
    std_units = Counter((r.get("standard_units") or "<NULL>") for r in records)
    orig_types = Counter((r.get("type") or "<NULL>") for r in records)
    orig_rels = Counter((r.get("relation") or "<NULL>") for r in records)
    orig_units = Counter((r.get("units") or "<NULL>") for r in records)

    validity_comments = Counter((r.get("data_validity_comment") or "<NONE/NULL>") for r in records)
    validity_descs = Counter((r.get("data_validity_description") or "<NONE/NULL>") for r in records)

    assays_by_doc: dict[str, set[Any]] = defaultdict(set)
    obs_by_assay: dict[str, list[dict[str, Any]]] = defaultdict(list)
    obs_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    assay_types = Counter((r.get("assay_type") or "<NULL>") for r in records)

    key_fields = [
        "standard_type",
        "standard_relation",
        "standard_value",
        "standard_units",
        "type",
        "relation",
        "value",
        "units",
        "assay_chembl_id",
        "document_chembl_id",
        "assay_type",
        "data_validity_comment",
        "data_validity_description",
    ]
    null_counts = Counter()

    um_total = 0
    um_to_nm_expected_match = 0
    um_to_nm_mismatch = 0
    um_missing_std = 0

    for r in records:
        for fld in key_fields:
            v = r.get(fld)
            if v is None or (isinstance(v, str) and v.strip() == ""):
                null_counts[fld] += 1

        doc_id = str(r.get("document_chembl_id") or "<UNKNOWN_DOC>")
        assay_id = str(r.get("assay_chembl_id") or "<UNKNOWN_ASSAY>")
        assays_by_doc[doc_id].add(assay_id)
        obs_by_assay[assay_id].append(r)
        obs_by_doc[doc_id].append(r)

        raw_unit = (r.get("units") or "").strip()
        std_unit = (r.get("standard_units") or "").strip()
        raw_val = to_float(r.get("value"))
        std_val = to_float(r.get("standard_value"))

        unit_check_status = "not_applicable"
        if raw_unit in {"uM", "µM", "μM"}:
            um_total += 1
            if raw_val is None or std_val is None or not std_unit:
                um_missing_std += 1
                unit_check_status = "missing_value_or_std"
            elif std_unit == "nM":
                expected_nm = raw_val * 1000.0
                rel_err = abs(std_val - expected_nm) / max(abs(expected_nm), 1e-12)
                if rel_err <= 1e-4:
                    um_to_nm_expected_match += 1
                    unit_check_status = "ok_1000x_to_nM"
                else:
                    um_to_nm_mismatch += 1
                    unit_check_status = f"mismatch_expected_{expected_nm}_got_{std_val}"
            else:
                um_to_nm_mismatch += 1
                unit_check_status = f"unexpected_std_unit_{std_unit}"

        detail_rows.append(
            {
                "activity_id": r.get("activity_id"),
                "document_chembl_id": doc_id,
                "assay_chembl_id": assay_id,
                "assay_type": r.get("assay_type"),
                "type": r.get("type"),
                "relation": r.get("relation"),
                "value": r.get("value"),
                "units": r.get("units"),
                "standard_type": r.get("standard_type"),
                "standard_relation": r.get("standard_relation"),
                "standard_value": r.get("standard_value"),
                "standard_units": r.get("standard_units"),
                "data_validity_comment": r.get("data_validity_comment"),
                "data_validity_description": r.get("data_validity_description"),
                "um_to_nm_check": unit_check_status,
            }
        )

    assays_per_doc_counts = [len(s) for s in assays_by_doc.values()]
    obs_per_assay_counts = [len(rows) for rows in obs_by_assay.values()]
    avg_assays_per_doc, _ = mean_std([float(x) for x in assays_per_doc_counts])
    avg_obs_per_assay, _ = mean_std([float(x) for x in obs_per_assay_counts])

    flagged_vals = [
        to_float(r.get("standard_value"))
        for r in records
        if r.get("data_validity_comment") and to_float(r.get("standard_value")) is not None
    ]
    unflagged_vals = [
        to_float(r.get("standard_value"))
        for r in records
        if not r.get("data_validity_comment") and to_float(r.get("standard_value")) is not None
    ]
    flagged_mean, flagged_std = mean_std([x for x in flagged_vals if x is not None])
    unflagged_mean, unflagged_std = mean_std([x for x in unflagged_vals if x is not None])
    flagged_by_type = Counter(
        (r.get("standard_type") or "<NULL>") for r in records if r.get("data_validity_comment")
    )

    doc_means: list[float] = []
    within_doc_assay_spreads: list[float] = []
    for doc_id, d_rows in obs_by_doc.items():
        d_vals = [to_float(x.get("standard_value")) for x in d_rows]
        clean_d = [v for v in d_vals if v is not None]
        if clean_d:
            doc_means.append(sum(clean_d) / len(clean_d))

        per_assay_means: list[float] = []
        grouped_a: dict[str, list[float]] = defaultdict(list)
        for x in d_rows:
            sv = to_float(x.get("standard_value"))
            if sv is not None:
                grouped_a[str(x.get("assay_chembl_id"))].append(sv)
        for a_vals in grouped_a.values():
            if a_vals:
                per_assay_means.append(sum(a_vals) / len(a_vals))
        if len(per_assay_means) >= 2:
            within_doc_assay_spreads.append(max(per_assay_means) - min(per_assay_means))

    between_doc_mean, between_doc_std = mean_std(doc_means)
    avg_within_doc_assay_range, _ = mean_std(within_doc_assay_spreads)

    print("=== Expanded ChEMBL Discovery Summary ===")
    print(f"Sampled records:          {n}")
    print(f"Unique documents:         {len(obs_by_doc)}")
    print(f"Unique assays:            {len(obs_by_assay)}")
    print(f"Avg assays / document:    {avg_assays_per_doc}")
    print(f"Avg obs / assay:          {avg_obs_per_assay}")
    print(f"Assay types:              {assay_types.most_common()}")
    print(f"Standard types:           {std_types.most_common(6)}")
    print(f"Original units:           {orig_units.most_common(6)}")
    print(f"Standard units:           {std_units.most_common(6)}")
    print(f"Validity comments:        {validity_comments.most_common()}")
    print(f"Validity descriptions:    {validity_descs.most_common()}")
    print("\n--- Null Counts (out of sampled records) ---")
    for fld in key_fields:
        print(f"  {fld:26s}: {null_counts[fld]}/{n}")
    print("\n--- Investigation 1: uM -> nM Unit Standardization ---")
    print(f"  uM/µM rows: {um_total} | matched 1000x->nM: {um_to_nm_expected_match} | mismatches: {um_to_nm_mismatch} | missing std: {um_missing_std}")
    print("\n--- Investigation 2: Validity Flags vs Unflagged ---")
    print(f"  Flagged count: {len(flagged_vals)} | mean={flagged_mean}, sd={flagged_std} | by std_type={dict(flagged_by_type)}")
    print(f"  Unflagged count: {len(unflagged_vals)} | mean={unflagged_mean}, sd={unflagged_std}")
    print("\n--- Investigation 3: Study & Assay Variation (standard_value) ---")
    print(f"  Across-document mean={between_doc_mean}, sd={between_doc_std} | docs with >=2 assays: {len(within_doc_assay_spreads)}, mean max-min assay spread={avg_within_doc_assay_range}")

    for k, v in std_types.items():
        summary_rows.append({"category": "standard_type", "key": k, "value": v})
    for k, v in orig_units.items():
        summary_rows.append({"category": "raw_units", "key": k, "value": v})
    for k, v in std_units.items():
        summary_rows.append({"category": "standard_units", "key": k, "value": v})
    for k, v in validity_comments.items():
        summary_rows.append({"category": "validity_comment", "key": k, "value": v})
    for fld, cnt in null_counts.items():
        summary_rows.append({"category": "null_count", "key": fld, "value": cnt})
    summary_rows.extend(
        [
            {"category": "relationships", "key": "unique_documents", "value": len(obs_by_doc)},
            {"category": "relationships", "key": "unique_assays", "value": len(obs_by_assay)},
            {"category": "relationships", "key": "avg_assays_per_doc", "value": avg_assays_per_doc},
            {"category": "relationships", "key": "avg_obs_per_assay", "value": avg_obs_per_assay},
            {"category": "unit_check_um_to_nm", "key": "total_um_rows", "value": um_total},
            {"category": "unit_check_um_to_nm", "key": "matched_1000x_nm", "value": um_to_nm_expected_match},
            {"category": "unit_check_um_to_nm", "key": "mismatches", "value": um_to_nm_mismatch},
            {"category": "validity_comparison", "key": "flagged_std_value_mean", "value": flagged_mean},
            {"category": "validity_comparison", "key": "unflagged_std_value_mean", "value": unflagged_mean},
            {"category": "study_variation", "key": "across_doc_std_value_sd", "value": between_doc_std},
            {"category": "study_variation", "key": "within_doc_mean_assay_range", "value": avg_within_doc_assay_range},
        ]
    )
    return summary_rows, detail_rows


def write_outputs(
    raw_bundle: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    detail_rows: list[dict[str, Any]],
    *,
    overwrite_cache: bool = True,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(timezone.utc).isoformat()

    cache_path = OUTPUT_DIR / "chembl_expanded_sample.json"
    if overwrite_cache or not cache_path.exists():
        cache_path.write_text(
            json.dumps({"fetched_at_utc": fetched_at, **raw_bundle}, indent=2),
            encoding="utf-8",
        )

    with (OUTPUT_DIR / "chembl_expanded_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["fetched_at_utc", "category", "key", "value"])
        writer.writeheader()
        writer.writerows([{"fetched_at_utc": fetched_at, **r} for r in summary_rows])

    if detail_rows:
        with (OUTPUT_DIR / "chembl_expanded_records.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
            writer.writeheader()
            writer.writerows(detail_rows)

    print(f"\nSaved expanded outputs to: {OUTPUT_DIR.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover ChEMBL activity records.")
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="Analyze existing data/discovery/chembl_expanded_sample.json without calling the API.",
    )
    args = parser.parse_args()

    cache_file = OUTPUT_DIR / "chembl_expanded_sample.json"
    if args.from_cache:
        raw_bundle, records = load_records_from_cache(cache_file)
    else:
        raw_bundle, records = fetch_diverse_chembl_sample(
            target_chembl_id=DEFAULT_TARGET_CHEMBL_ID,
            target_sample_size=400,
            page_size=50,
        )

    summary_rows, detail_rows = analyze_chembl_records(records)
    write_outputs(raw_bundle, summary_rows, detail_rows, overwrite_cache=not args.from_cache)


if __name__ == "__main__":
    main()