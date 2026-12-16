import importlib
import json
from pathlib import Path

mod = importlib.import_module("experiments.02_graph_vs_flat_schema_search")
ref_map = {q.qid: q for q in mod.REFERENCE_QUESTIONS}

results_path = Path("experiments/results/02_graph_vs_flat_schema_search.json")
data = json.loads(results_path.read_text(encoding="utf-8"))

by_qid: dict[int, dict[str, dict]] = {}
for mode, recs in data["per_question_results"].items():
    for rec in recs:
        by_qid.setdefault(rec["qid"], {})[mode] = rec

mismatches = []
for qid in sorted(by_qid):
    modes = by_qid[qid]
    a_ok = modes.get("approach_a_flat", {}).get("result_set_match", False)
    b_ok = modes.get("approach_b_scientific", {}).get("result_set_match", False)
    if not (a_ok and b_ok):
        q = ref_map[qid]
        mismatches.append(
            {
                "qid": qid,
                "group": q.group,
                "question": q.question,
                "reference_sql": q.reference_sql.strip(),
                "approach_a_flat": modes.get("approach_a_flat"),
                "approach_b_scientific": modes.get("approach_b_scientific"),
            }
        )

out_path = Path("experiments/results/mismatches_only.json")
out_path.write_text(json.dumps(mismatches, indent=2), encoding="utf-8")
print(f"Wrote {len(mismatches)} mismatched questions to {out_path}")