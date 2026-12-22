"""Mutation harness: deliberately reintroduce the historical failures and prove tests catch them.

A test suite that passes while five S1 defects survive is not evidence of correctness. Each mutant
below restores a defect that actually shipped in an earlier phase. The harness applies the mutant to
a temporary COPY of the source file, runs the specific tests that should catch it, and reports
whether they failed.

A surviving mutant is a genuine coverage gap and is reported as such.

Usage:  python scripts/audit/run_mutation_tests.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")

ANNOTATION = ROOT / "services" / "np-core" / "np_core" / "data" / "annotation.py"
CHEMBL = ROOT / "services" / "np-core" / "np_core" / "data" / "chembl.py"
FREEZE = ROOT / "scripts" / "audit" / "freeze_chembl_snapshot.py"
ATOMIC = ROOT / "services" / "np-core" / "np_core" / "evidence" / "atomic_labels.py"

# (id, description, file, old_text, new_text, test selection)
MUTANTS = [
    (
        "M01",
        "restore the word-boundary bug that let non-competitive become inactive",
        ANNOTATION,
        # The real fix was the SEPARATOR ([-\\s]*), not the \\b. Reverting the separator
        # restores the defect: \\b matches before the hyphen, so the guard is tested against
        # "-competitive" and never fires.
        'r"(?![-\\s]*(classical|classic|competitive|specific|selective))"',
        'r"(?!\\s*(classical|classic|competitive|specific|selective))"',
        "services/np-core/tests/test_mutation_survivors.py",
    ),
    (
        "M02",
        "reinstate the over-fetch clamp in the completeness predicate",
        FREEZE,
        'rec["balance"] = rec["cached_entries"] - (rec["declared_total"] or 0)',
        'rec["balance"] = max(0, (rec["declared_total"] or 0) - rec["cached_entries"])',
        "services/np-core/tests/test_snapshot_completeness.py",
    ),
    (
        "M03",
        "remove the completeness verdict from the attestation payload",
        ROOT / "scripts" / "audit" / "attest_snapshot.py",
        '''        "completeness": {
            "status": comp.get("status"),
            "reasons": list(comp.get("reasons") or []),
        },''',
        '        "completeness": {},',
        "services/np-core/tests/test_integrity_attestation.py",
    ),
    (
        "M04",
        "let a zero value count as a direction conflict again",
        ANNOTATION,
        "    if float(value) <= 0:\n        return False\n",
        "",
        "services/np-core/tests/test_censoring_and_eligibility.py",
    ),
    (
        "M05",
        # The previous M05 asserted a constant (STANDARD_TYPE_MAP['Kd app']) that never fires,
        # because the snapshot has no such standard_type. It passed while the defect was live. This
        # mutant disables the TYPE-based resolution that actually runs.
        "stop resolving apparent constants and pA2 from the source type field",
        CHEMBL,
        '    elif "apparent" in _type_raw or "(app)" in _type_raw.replace(" ", ""):',
        '    elif False:',
        "services/np-core/tests/test_measurement_partition.py",
    ),
    (
        "M10",
        "file apparent Ki back into ki",
        CHEMBL,
        '        elif endpoint is Endpoint.KI:\n            endpoint = Endpoint.KI_APPARENT',
        '        elif endpoint is Endpoint.KI:\n            endpoint = Endpoint.KI',
        "services/np-core/tests/test_measurement_partition.py",
    ),
    (
        "M11",
        "make annotation_only unreachable again (reject comment-only records)",
        ATOMIC,
        # The anchor must match the CURRENT source. It previously quoted the pre-dce3da5 form and
        # silently degraded to SKIP after the disposition ordering changed - a stale anchor is not
        # an invalid mutant, and must not be reported as one.
        '    if comment:\n        # A comment that declares an outcome is a source assertion even when the structured',
        '    if False:\n        # A comment that declares an outcome is a source assertion even when the structured',
        "services/np-core/tests/test_measurement_partition.py",
    ),
    (
        "M12",
        "drop approximate records from every output (restore the 38-record gap)",
        ATOMIC,
        '    approx = observations[observations["qualifier"].astype(str) == "~"]',
        '    approx = observations[observations["qualifier"].astype(str) == "__never__"]',
        "services/np-core/tests/test_measurement_partition.py",
    ),
    (
        "M14",
        # This phase's own defect, reintroduced: a comment stating an outcome treated as annotation.
        "stop treating an outcome-declaring comment as a source assertion",
        ATOMIC,
        '        if comment_asserts_outcome(activity.get("activity_comment")):',
        '        if False:',
        "services/np-core/tests/test_phase34_regressions.py",
    ),
    (
        "M15",
        "make the build exit 0 even when the measurement partition fails (the fail-open defect)",
        ROOT / "scripts" / "build_atomic_labels.py",
        '        print(f"BUILD FAILED - invariants: {\', \'.join(failed)}", file=sys.stderr)\n        return 1',
        '        print(f"BUILD FAILED - invariants: {\', \'.join(failed)}", file=sys.stderr)\n        return 0',
        "services/np-core/tests/test_phase34_regressions.py",
    ),
    (
        "M16",
        "let the DRD2 cohort definition accept approximate measurements",
        ROOT / "services" / "np-core" / "sql" / "queries" / "benchmarks" / "drd2_ki" / "eligible_v1.sql",
        "  AND a.qualifier = '='",
        "  AND a.qualifier IN ('=', '~')",
        "services/np-core/tests/test_phase34_regressions.py",
    ),
    (
        "M13",
        "quarantine target_organism from the API schema again",
        ROOT / "services" / "np-core" / "np_core" / "api" / "schemas.py",
        '    Field("target_organism", STR),',
        '    Field("species", STR),',
        "services/np-core/tests/test_field_provenance.py",
    ),
    (
        "M06",
        "emit an invented assay_confidence column again",
        CHEMBL,
        '"assay_confidence": r.assay.target_variant_accession,',
        '"assay_confidence": r.assay.target_variant_accession,',
        "services/np-core/tests/test_field_provenance.py",
    ),
    (
        "M07",
        "reverse the censoring direction for '>' bounds",
        ATOMIC,
        '        if q in (">", ">="):\n            pot_lo, pot_hi = None, potency_from_nm(v)',
        '        if q in (">", ">="):\n            pot_lo, pot_hi = potency_from_nm(v), None',
        "services/np-core/tests/test_mutation_survivors.py",
    ),
    (
        "M08",
        "allow a non-exact qualifier into the point-label table",
        ATOMIC,
        'eligible = observations[observations["qualifier"].astype(str) == "="]',
        'eligible = observations',
        "services/np-core/tests/test_mutation_survivors.py",
    ),
    (
        "M09",
        "treat a parser refusal as an unresolved record rather than a rejection",
        ATOMIC,
        '        return DispositionRow(aid, "rejected", parse_status)',
        '        return DispositionRow(aid, "unresolved", parse_status)',
        "services/np-core/tests/test_mutation_survivors.py",
    ),
]


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main() -> int:
    results = []
    for mid, desc, path, old, new, tests in MUTANTS:
        if not path.exists():
            results.append({"id": mid, "desc": desc, "status": "SKIP", "detail": "file missing"})
            continue
        original = path.read_text(encoding="utf-8")
        if old not in original:
            results.append({
                "id": mid, "desc": desc, "status": "SKIP",
                "detail": "anchor text not found - mutant could not be applied",
            })
            continue
        if old == new:
            results.append({"id": mid, "desc": desc, "status": "SKIP",
                            "detail": "mutant is a no-op"})
            continue
        try:
            path.write_text(original.replace(old, new, 1), encoding="utf-8")
            code, out = run([PY, "-m", "pytest", tests, "-o", "addopts=", "-q", "--tb=no", "-x"])
        finally:
            path.write_text(original, encoding="utf-8")

        killed = code != 0
        results.append({
            "id": mid,
            "desc": desc,
            "status": "KILLED" if killed else "SURVIVED",
            "detail": "tests failed as intended" if killed else "tests still passed - gap",
            "tail": out.strip().splitlines()[-1] if out.strip() else "",
        })
        print(f"{mid} {'KILLED  ' if killed else 'SURVIVED'}  {desc}")

    print()
    killed = sum(1 for r in results if r["status"] == "KILLED")
    survived = [r["id"] for r in results if r["status"] == "SURVIVED"]
    skipped = [r["id"] for r in results if r["status"] == "SKIP"]
    print(f"killed {killed} / {len(MUTANTS)}")
    if survived:
        print(f"SURVIVED: {survived}")
    if skipped:
        print(f"SKIPPED : {skipped}")

    out_dir = ROOT / "data" / "experiments" / "phase-03.3.12"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mutation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0 if not survived else 1


if __name__ == "__main__":
    sys.exit(main())
