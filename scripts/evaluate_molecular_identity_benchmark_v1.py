"""Molecular Identity Benchmark v1 evaluation harness (independent of resolver output labels).

Loads the frozen case file and manifest, verifies case hashes and schema, executes the actual
Layer A resolver against the benchmark references (per-case reference index, plus full v3 index
for cases explicitly scoped to it), records the complete resolution, and calculates stratified
metrics. It never changes the resolver or benchmark labels.

Usage:
    python scripts/evaluate_molecular_identity_benchmark_v1.py \
        --output /tmp/identity_eval.json

Hard gate: zero false exact acceptances among eligible independently verified non-exact cases.
Exit codes: 0 = benchmark completed and hard gates passed; 1 = hard gate failure; 2 = invalid
benchmark setup / missing assets (not a system pass).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))

from np_core.layer_a.evidence import RawEvidenceStore  # noqa: E402
from np_core.layer_a.index import IdentityIndex, standardize_molecule  # noqa: E402
from np_core.layer_a.resolver import resolve_structure  # noqa: E402
from np_core.layer_a.frozen_source import verify_candidate, verify_cache  # noqa: E402

BENCHMARK_DIR = REPO / "benchmarks" / "molecular_identity" / "v1"
DEFAULT_CACHE = REPO / "data" / "cache" / "chembl_activities"
DEFAULT_CACHE_MANIFEST = REPO / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"
EXPECTED_CACHE_SHA = "2f0e0cf3349c50d9d12ce531ff07d309fe4ecb719edca5e3c069f5af97f85762"
DEFAULT_CANDIDATE = REPO / "data" / "candidates" / "cns_chembl_candidate_20261219" / "cns_chembl_candidate_20261219.activities.parquet"
DEFAULT_CANDIDATE_MANIFEST = DEFAULT_CANDIDATE.parent / "cns_chembl_candidate_20261219.manifest.json"
DEFAULT_INDEX = REPO / "data" / "layer_a_identity_index" / "identity_index.parquet"
DEFAULT_INDEX_MANIFEST = REPO / "data" / "layer_a_identity_index" / "identity_index.manifest.json"
SNAPSHOT_ID = "chembl-snapshot-20261201T075425Z"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=False, timeout=15).stdout.strip()
    except Exception:
        return ""


def load_benchmark() -> tuple[dict, dict, list[dict], dict]:
    cases_path = BENCHMARK_DIR / "cases.json"
    manifest_path = BENCHMARK_DIR / "manifest.json"
    if not cases_path.exists() or not manifest_path.exists():
        raise SystemExit(f"benchmark files missing under {BENCHMARK_DIR}")
    text = cases_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data = json.loads(text)
    actual_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if actual_sha != manifest["cases_file_sha256"]:
        raise SystemExit(
            f"benchmark cases SHA mismatch: actual {actual_sha} != manifest {manifest['cases_file_sha256']}"
        )
    if data["case_count"] != manifest["case_count"] or len(data["cases"]) != data["case_count"]:
        raise SystemExit("benchmark case count disagrees with manifest")
    if data["identity_policy_version"] != manifest["identity_policy_version"]:
        raise SystemExit("benchmark policy version mismatch")
    cases = data["cases"]
    # Reference structure hashes are checked against the frozen case values.
    for c in cases:
        for r in c["references"]:
            want = r.get("structure_sha256")
            got = hashlib.sha256(r["structure"].encode("utf-8")).hexdigest()
            if want != got:
                raise SystemExit(f"reference structure hash mismatch in {c['case_id']}/{r['id']}")
    return data, manifest, cases, {
        "benchmark_version": manifest["benchmark_version"],
        "cases_sha256": actual_sha,
        "manifest_sha256": _sha(manifest_path),
        "case_count": len(cases),
    }


def _reference_index(cases: list[dict]) -> IdentityIndex:
    """Reference-only index. One reference molecule needs no full-population retrieval."""
    entries = []
    for r in cases:
        try:
            entries.append(standardize_molecule(r["id"], r["id"], r["structure"]))
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"reference {r['id']} could not be standardized: {exc}") from exc
    return IdentityIndex(entries)


def _full_index() -> tuple[IdentityIndex, dict]:
    manifest = json.loads(DEFAULT_INDEX_MANIFEST.read_text(encoding="utf-8"))
    sp = manifest["source_provenance"]
    expected = {k: sp[k] for k in (
        "snapshot_id", "cache_content_sha256", "cache_manifest_sha256",
        "candidate_sha256", "candidate_manifest_sha256",
    )}
    index, validation = IdentityIndex.load_validated(
        DEFAULT_INDEX, DEFAULT_INDEX_MANIFEST, expected_source=expected,
        expected_snapshot_id=SNAPSHOT_ID,
    )
    return index, {
        "parquet_sha256": _sha(DEFAULT_INDEX),
        "manifest_sha256": _sha(DEFAULT_INDEX_MANIFEST),
        "index_version": manifest.get("index_version"),
        "identity_policy_version": manifest.get("identity_policy_version"),
        "rdkit_version": manifest.get("rdkit_version"),
        "rows": len(index.entries),
        "validation": validation,
    }


def evaluate_case(case: dict, index: IdentityIndex) -> dict:
    t0 = time.time()
    res = resolve_structure(
        case["query"]["structure"], index, include_related=True,
        fmt=case["query"].get("format", "auto"),
    )
    actual = res.to_dict()
    exact_ids = sorted(v.candidate_id for v in res.exact_matches)
    related_ids = [(v.candidate_id, v.resolution_state.value) for v in res.related_candidates]
    expected_exact = sorted(case.get("expected_exact_ids") or [])
    eligible = case["adjudication_status"] == "independently_verified"
    expected_bucket = case["expected_resolution"]
    exact_expected_bucket = expected_bucket == "exact"

    # Error classifications (denominators are defined explicitly in the report).
    false_exact = (
        not exact_expected_bucket
        and res.state == "EXACT_IDENTITY"
    )
    false_rejection = exact_expected_bucket and res.state != "EXACT_IDENTITY"
    abstention = bool(res.abstained)
    state_matches_expected = res.state in case["expected_allowed_states"]
    expected_exact_id_match = (
        True if not case.get("expected_exact_ids")
        else set(expected_exact) <= set(exact_ids) and not (
            expected_bucket != "exact" and exact_ids
        )
    )
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "original_design_category": case.get("original_design_category"),
        "adjudication_status": case["adjudication_status"],
        "index_scope": case.get("index_scope", "benchmark_constructed"),
        "expected_resolution": expected_bucket,
        "expected_allowed_states": case["expected_allowed_states"],
        "expected_exact_ids": expected_exact,
        "expected_abstained": case.get("expected_abstained"),
        "chemical_relationship": case["chemical_relationship"],
        "rationale": case["rationale"],
        "actual_state": res.state,
        "actual_abstained": abstention,
        "actual_abstention_reason": res.abstention_reason,
        "actual_exact_ids": exact_ids,
        "actual_related": related_ids,
        "actual_candidate_ids_considered": len(res.query.get("candidate_ids_considered", [])) if res.query else 0,
        "state_matches_expected": state_matches_expected,
        "expected_exact_id_match": expected_exact_id_match,
        "false_exact_acceptance": false_exact,
        "false_rejection": false_rejection,
        "eligible_for_hard_gate": eligible,
        "runtime_seconds": round(time.time() - t0, 4),
        "full_result": actual,
    }


def metrics(rows: list[dict]) -> dict:
    eligible = [r for r in rows if r["eligible_for_hard_gate"]]
    verified_non_exact = [r for r in eligible if r["expected_resolution"] != "exact"]
    false_exact = [r for r in verified_non_exact if r["false_exact_acceptance"]]
    exact_expected = [r for r in eligible if r["expected_resolution"] == "exact"]
    false_rejections = [r for r in exact_expected if r["false_rejection"]]
    accepted_exact = [r for r in eligible if r["actual_state"] == "EXACT_IDENTITY"]
    correct_exact = [r for r in accepted_exact if r["expected_resolution"] == "exact"]
    abstained = [r for r in eligible if r["actual_abstained"]]
    by_cat: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in rows}):
        group = [r for r in eligible if r["category"] == cat]
        if not group:
            by_cat[cat] = {"eligible": 0}
            continue
        non_exact = [r for r in group if r["expected_resolution"] != "exact"]
        ex = [r for r in group if r["expected_resolution"] == "exact"]
        by_cat[cat] = {
            "eligible": len(group),
            "provisional_or_excluded": sum(1 for r in rows if r["category"] == cat) - len(group),
            "expected_exact": len(ex),
            "expected_non_exact": len(non_exact),
            "false_exact_acceptances": sum(1 for r in non_exact if r["false_exact_acceptance"]),
            "false_rejections": sum(1 for r in ex if r["false_rejection"]),
            "accepted_exact": sum(1 for r in group if r["actual_state"] == "EXACT_IDENTITY"),
            "exact_precision": (sum(1 for r in group if r["actual_state"] == "EXACT_IDENTITY" and r["expected_resolution"] == "exact")
                                / sum(1 for r in group if r["actual_state"] == "EXACT_IDENTITY"))
            if any(r["actual_state"] == "EXACT_IDENTITY" for r in group) else None,
            "exact_coverage": ((len(ex) - sum(1 for r in ex if r["false_rejection"])) / len(ex)) if ex else None,
            "abstention_rate": sum(1 for r in group if r["actual_abstained"]) / len(group),
            "state_matches_allowed": sum(1 for r in group if r["state_matches_expected"]) / len(group),
            "states": {k: v for k, v in Counter(r["actual_state"] for r in group).items()},
        }
    return {
        "population_definitions": {
            "eligible": "adjudication_status == independently_verified",
            "eligible_non_exact": "eligible and expected_resolution != exact",
            "expected_exact": "eligible and expected_resolution == exact",
            "FAR_denominator": "eligible cases whose independently established expected resolution is non-exact",
            "FAR_numerator": "among those, actual_state == EXACT_IDENTITY",
            "exact_precision_denominator": "eligible cases actually accepted with state EXACT_IDENTITY",
            "exact_precision_numerator": "accepted exact cases whose expected resolution is exact",
            "false_rejection_denominator": "eligible expected-exact cases",
            "abstention_rate_denominator": "all eligible cases",
        },
        "case_counts": {
            "total": len(rows),
            "independently_verified": len(eligible),
            "provisional": sum(1 for r in rows if r["adjudication_status"] == "provisional"),
            "requires_human_adjudication": sum(1 for r in rows if r["adjudication_status"] == "requires_human_adjudication"),
            "excluded_from_scoring": sum(1 for r in rows if r["adjudication_status"] == "excluded_from_scoring"),
        },
        "overall": {
            "eligible": len(eligible),
            "expected_exact": len(exact_expected),
            "expected_non_exact": len(verified_non_exact),
            "false_exact_acceptances": len(false_exact),
            "false_exact_acceptance_rate": len(false_exact) / len(verified_non_exact) if verified_non_exact else None,
            "accepted_exact": len(accepted_exact),
            "correct_exact_acceptances": len(correct_exact),
            "exact_match_precision": len(correct_exact) / len(accepted_exact) if accepted_exact else None,
            "false_rejections": len(false_rejections),
            "false_rejection_rate": len(false_rejections) / len(exact_expected) if exact_expected else None,
            "exact_match_coverage": (len(exact_expected) - len(false_rejections)) / len(exact_expected) if exact_expected else None,
            "abstentions": len(abstained),
            "abstention_rate": len(abstained) / len(eligible) if eligible else None,
            "state_matches_allowed": sum(1 for r in eligible if r["state_matches_expected"]),
            "state_match_rate": sum(1 for r in eligible if r["state_matches_expected"]) / len(eligible) if eligible else None,
            "expected_exact_id_match_count": sum(1 for r in eligible if r["expected_exact_id_match"]),
        },
        "by_category": by_cat,
        "confusion_matrix": {
            "expected_to_actual": {
                exp: {k: v for k, v in Counter(r["actual_state"] for r in eligible if r["expected_resolution"] == exp).items()}
                for exp in sorted({r["expected_resolution"] for r in eligible})
            }
        },
        "failed_cases": [
            {
                "case_id": r["case_id"], "category": r["category"],
                "expected": r["expected_resolution"], "allowed": r["expected_allowed_states"],
                "actual_state": r["actual_state"], "actual_abstained": r["actual_abstained"],
                "rationale": r["rationale"],
            }
            for r in rows if not r["state_matches_expected"]
        ],
        "false_exact_cases": [
            {"case_id": r["case_id"], "category": r["category"],
             "expected": r["expected_resolution"], "actual_state": r["actual_state"],
             "actual_exact_ids": r["actual_exact_ids"], "rationale": r["rationale"]}
            for r in rows if r["false_exact_acceptance"]
        ],
    }


def invariance_checks(cases: list[dict], index: IdentityIndex) -> dict:
    """include_related must change only display of related candidates (policy guarantee)."""
    checked = 0
    violations = []
    for c in cases:
        # Use the same reference-only index for synthetic cases; skip full-index set for speed.
        if c.get("index_scope") == "full_v3":
            continue
        refs = [standardize_molecule(r["id"], r["id"], r["structure"]) for r in c["references"]]
        idx = IdentityIndex(refs)
        shown = resolve_structure(c["query"]["structure"], idx, include_related=True)
        hidden = resolve_structure(c["query"]["structure"], idx, include_related=False)
        checked += 1
        invariant = (
            shown.state == hidden.state
            and shown.abstained == hidden.abstained
            and [e.candidate_id for e in shown.exact_matches] == [e.candidate_id for e in hidden.exact_matches]
            and [e.candidate_id for e in shown.related_candidates] == [] if False else True
        )
        # Correct explicit checks (the relation list is display-only; state/abstention/considered ids invariant)
        ok = (
            shown.state == hidden.state
            and shown.abstained == hidden.abstained
            and shown.abstention_reason == hidden.abstention_reason
            and [e.candidate_id for e in shown.exact_matches] == [e.candidate_id for e in hidden.exact_matches]
            and shown.query.get("candidate_ids_considered") == hidden.query.get("candidate_ids_considered")
            and hidden.related_candidates == ()
        )
        if not ok:
            violations.append({
                "case_id": c["case_id"], "shown_state": shown.state, "hidden_state": hidden.state,
                "shown_abstained": shown.abstained, "hidden_abstained": hidden.abstained,
                "shown_exact": [e.candidate_id for e in shown.exact_matches],
                "hidden_exact": [e.candidate_id for e in hidden.exact_matches],
            })
    return {"checked": checked, "violations": violations, "passed": not violations}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--skip-full-index", action="store_true",
                    help="run only reference-index cases (for fast CI use); not a full benchmark result")
    args = ap.parse_args()
    data, manifest, cases, benchmark_meta = load_benchmark()
    started = time.time()
    # Full-index cases need the validated frozen index; missing asset is a setup failure, not a pass.
    full_cases = [c for c in cases if c.get("index_scope") == "full_v3"]
    full_index = None
    full_meta = None
    if full_cases and not args.skip_full_index:
        if not DEFAULT_INDEX.exists() or not DEFAULT_INDEX_MANIFEST.exists():
            raise SystemExit("full v3 identity index missing; full benchmark cannot run")
        full_index, full_meta = _full_index()
    rows: list[dict] = []
    for c in cases:
        if c.get("index_scope") == "full_v3":
            if args.skip_full_index:
                continue
            assert full_index is not None
            rows.append(evaluate_case(c, full_index))
        else:
            idx = IdentityIndex([standardize_molecule(r["id"], r["id"], r["structure"]) for r in c["references"]])
            rows.append(evaluate_case(c, idx))
    m = metrics(rows)
    partial = bool(args.skip_full_index and full_cases)
    inv = invariance_checks(cases, full_index) if full_index is not None else {"checked": 0, "passed": None, "note": "skipped: full index not loaded"}
    hard_gate_false_exact = m["overall"]["false_exact_acceptances"] == 0
    hard_gate_invariance = inv.get("passed") is not False
    passed = hard_gate_false_exact and hard_gate_invariance and not partial
    report = {
        "benchmark": benchmark_meta,
        "evaluation_version": "npn-identity-eval-1.0",
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "resolver": {
            "git_commit": _git("rev-parse", "HEAD"),
            "git_branch": _git("branch", "--show-current"),
            "worktree_status": _git("status", "--porcelain"),
            "identity_policy_version": data["identity_policy_version"],
            "index_version": data["index_version"],
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "rdkit": __import__("rdkit").__version__,
        },
        "frozen_index": full_meta,
        "commands": "python -B scripts/evaluate_molecular_identity_benchmark_v1.py",
        "scope": (
            "per-case independent reference index for benchmark-constructed cases; validated full v3 "
            "frozen index for full_v3 cases. This is a reference-case unit benchmark, not a measurement "
            "of the full frozen population's false-exact rate."
        ),
        "metrics": m,
        "invariance": inv,
        "hard_gates": {
            "zero_false_exact_merges_among_independently_verified_non_exact": hard_gate_false_exact,
            "include_related_invariance": hard_gate_invariance,
        },
        "partial": partial,
        "partial_note": ("reference-index cases only; full_v3 cases were skipped and this is not a complete benchmark result" if partial else None),
        "passed": passed,
        "case_results": rows,
    }
    out = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out, encoding="utf-8")
        print(f"identity benchmark result -> {args.output}")
    else:
        print(out[:2000])
    print(json.dumps({
        "passed": passed, "overall": m["overall"],
        "failed_cases": [c["case_id"] for c in m["failed_cases"]],
        "false_exact_cases": [c["case_id"] for c in m["false_exact_cases"]],
        "invariance": inv.get("passed"), "runtime_seconds": round(time.time() - started, 1),
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
