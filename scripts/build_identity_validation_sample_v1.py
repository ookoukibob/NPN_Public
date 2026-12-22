"""Build a source-derived identity validation sample (Phase 3.9.5, Workstream B 3.4).

The sample is drawn from real frozen molecules and the full-population resolver output. Because
no independent human/authoritative adjudication has occurred, every case is marked
``PROVISIONAL_NOT_INDEPENDENTLY_VERIFIED``; the sample is a *review queue*, not independent
ground truth. It is separate from the frozen Phase 3.9.2 molecular_identity_v1 benchmark.

Usage: python -B scripts/build_identity_validation_sample_v1.py --records-jsonl <path>
       --output <path> [--seed 20261222]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.evidence_validation.models import IDENTITY_RESOLUTION_V1_VERSION  # noqa: E402

DEFAULT_JSONL = ROOT / "data/experiments/phase_3_9_5/identity_full/identity_resolution_records.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records-jsonl", type=Path, default=DEFAULT_JSONL)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--per-stratum", type=int, default=10)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows: list[dict] = []
    with args.records_jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    strata: dict[str, list[dict]] = {
        "exact_identity": [],
        "related_resolver_state": [],
        "ambiguous": [],
        "unavailable_or_parse_failed": [],
        "multi_fragment": [],
        "isotope": [],
        "parent_differs": [],
    }
    for rec in rows:
        outcome = rec.get("outcome")
        state = rec.get("resolver_state")
        if state == "EXACT_IDENTITY":
            strata["exact_identity"].append(rec)
        elif outcome == "RELATED_IDENTITY_ESTABLISHED":
            strata["related_resolver_state"].append(rec)
        elif state == "AMBIGUOUS_IDENTITY":
            strata["ambiguous"].append(rec)
        elif state in ("SOURCE_STRUCTURE_UNAVAILABLE", "PARSE_FAILED", "NOT_FOUND", "NO_MATCH"):
            strata["unavailable_or_parse_failed"].append(rec)
        if rec.get("multi_fragment"):
            strata["multi_fragment"].append(rec)
        if rec.get("isotope_flagged"):
            strata["isotope"].append(rec)
        if rec.get("parent_differs"):
            strata["parent_differs"].append(rec)
    cases: list[dict] = []
    for stratum, pool in strata.items():
        pool_sorted = sorted(pool, key=lambda r: str(r.get("molecule_id")))
        take = min(args.per_stratum, len(pool_sorted))
        picks = rng.sample(pool_sorted, take) if take < len(pool_sorted) else pool_sorted
        for rec in sorted(picks, key=lambda r: str(r.get("molecule_id"))):
            cases.append({
                "case_id": f"src-{stratum}-{rec.get('molecule_id')}",
                "stratum": stratum,
                "molecule_id": str(rec.get("molecule_id")),
                "raw_structure_smiles": rec.get("raw_structure_smiles"),
                "raw_structure_sha256": rec.get("raw_structure_sha256"),
                "source_status": rec.get("source_status"),
                "resolver_state": rec.get("resolver_state"),
                "resolver_outcome": rec.get("outcome"),
                "exact_candidate_ids": rec.get("exact_candidate_ids") or [],
                "related_candidates": rec.get("related_candidates") or [],
                "abstained": rec.get("abstained"),
                "abstention_reason": rec.get("abstention_reason"),
                "resolver_policy_version": rec.get("identity_policy_version"),
                "identity_index_version": rec.get("identity_index_version"),
                "validation_status": "PROVISIONAL_NOT_INDEPENDENTLY_VERIFIED",
                "independent_reference": None,
                "adjudication_question": "Confirm or refute the resolver outcome under the "
                "existing identity policy; record independent reference evidence and rationale.",
            })
        cases.extend([])
    # Recompute case_id uniqueness in case a molecule appears in multiple strata.
    seen: dict[str, int] = {}
    for case in cases:
        base = case["case_id"]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            case["case_id"] = f"{base}-{seen[base]}"
    doc = {
        "version": "npn-identity-validation-sample-1.0.0",
        "resolver_version": IDENTITY_RESOLUTION_V1_VERSION,
        "source_records_sha256": hashlib.sha256(
            args.records_jsonl.read_bytes()
        ).hexdigest(),
        "population_rows": len(rows),
        "strata_counts": {k: len(v) for k, v in sorted(strata.items())},
        "sample_size": len(cases),
        "validation_status": "PROVISIONAL_NOT_INDEPENDENTLY_VERIFIED",
        "note": (
            "Source-derived review sample. Expected outcomes are NOT independently established; "
            "the resolver output is the object under review, not its own ground truth. "
            "Separate from the frozen molecular_identity_v1 benchmark."
        ),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    args.output.write_text(text, encoding="utf-8")
    print(json.dumps({"sample_size": len(cases), "strata": doc["strata_counts"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
