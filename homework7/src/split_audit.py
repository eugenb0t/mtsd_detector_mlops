#!/usr/bin/env python3
"""Post-hoc stratified split diagnostics; NOT an independent holdout."""

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
qs = json.loads((ROOT / "data/MultiHopRAG.json").read_text())
rows = [
    json.loads(line)
    for line in (ROOT / "results/per_query.jsonl").read_text().splitlines()
]
# Stable 80/20 split inside each category using only query text; the whole official
# set has already informed feature/weight development, so this is diagnostic only.
val = set()
for typ in sorted({q["question_type"] for q in qs}):
    ids = [i for i, q in enumerate(qs) if q["question_type"] == typ]
    ids.sort(key=lambda i: hashlib.sha256(qs[i]["query"].encode()).hexdigest())
    val.update(ids[: round(0.2 * len(ids))])
by_system = collections.defaultdict(list)
for r in rows:
    by_system[r["system"]].append(r)
result = {
    "notice": (
        "Post-hoc diagnostic split only. All official questions were previously "
        "inspected during development; this is not an independent holdout and "
        "cannot support confirmatory claims."
    ),
    "method": (
        "Within each question_type, sort query text by SHA-256 and assign first "
        "round(20%) to validation; remaining rows diagnostic-test."
    ),
    "validation_queries": len(val),
    "diagnostic_test_queries": len(qs) - len(val),
    "systems": {},
}
for system, rs in by_system.items():
    result["systems"][system] = {}
    for split, indices in [
        ("validation", val),
        ("diagnostic_test", set(range(len(qs))) - val),
    ]:
        part = [rs[i] for i in sorted(indices) if rs[i]["type"] != "null_query"]
        result["systems"][system][split] = {
            "answerable_n": len(part),
            "recall@5": sum(x["at_k"]["5"]["recall"] for x in part) / len(part),
            "mrr@5": sum(x["at_k"]["5"]["mrr"] for x in part) / len(part),
            "context_tokens": sum(x["at_k"]["5"]["tokens"] for x in part) / len(part),
        }
(ROOT / "results/posthoc_split_audit.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
print(json.dumps(result, indent=2))
