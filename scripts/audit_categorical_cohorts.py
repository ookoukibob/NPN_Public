"""Cohort-level categorical qualification audit.

Runs the **production** qualification logic (`np_core.data.cohort`) against the annotation
inventory, so the reported numbers and the shipped code cannot diverge.

    python scripts/audit_categorical_cohorts.py --data-root data
    python scripts/audit_categorical_cohorts.py --data-root data --json data/scratch/cohorts.json

Read-only. It writes nothing into the dataset and touches no artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from np_core.data.cohort import (
    CLASS_ACTIVE,
    CLASS_NOT_ACTIVE,
    R_MISSING_KEY,
    OutcomeScope,
    build_cohort_report,
    to_cohort_record,
)


def load_records(root: Path) -> list[dict]:
    cache = root / "cache"
    files = sorted(cache.rglob("chembl_act_*.json"))
    if not files:
        raise SystemExit(f"no activity cache under {cache}; pass --data-root")
    out: list[dict] = []
    for p in files:
        payload = json.loads(p.read_text(encoding="utf-8"))
        out.extend(payload.get("activities") or [])
    return out


def assay_level(records: list[dict]) -> dict:
    """The earlier '0 dual-class / N single-class' view, for reconciliation.

    Grouped by assay alone — a looser grouping than qualification uses, so it can only *overstate*
    the number of pairwise-comparable assays. Reported so the two views can be compared explicitly
    rather than appearing to contradict each other.
    """
    per_assay: dict[str, Counter] = defaultdict(Counter)
    for raw in records:
        rec, fields = to_cohort_record(raw)
        if rec is None or not rec.eligible_record or rec.has_numeric_value:
            continue
        if rec.outcome_class is None:
            continue
        per_assay[fields["assay_chembl_id"] or "?"][rec.outcome_class] += 1

    dual = {a: c for a, c in per_assay.items() if c[CLASS_ACTIVE] and c[CLASS_NOT_ACTIVE]}
    single = {
        a: c for a, c in per_assay.items()
        if bool(c[CLASS_ACTIVE]) ^ bool(c[CLASS_NOT_ACTIVE])
    }
    return {
        "assays_with_any_eligible_categorical_record": len(per_assay),
        "assays_with_both_classes": len(dual),
        "assays_with_one_class": len(single),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--json", default=None)
    ap.add_argument("--show", type=int, default=8, help="how many ineligible cohorts to print")
    args = ap.parse_args()

    records = load_records(Path(args.data_root))
    report = build_cohort_report(records)

    print(f"records scanned                : {len(records):,}")
    print(f"records without a cohort key   : {report.n_records_without_key:,}")
    print(f"cohorts                        : {len(report.cohorts):,}")
    print(f"  qualified                    : {len(report.qualified):,}")
    print(f"  ineligible                   : {len(report.ineligible):,}")
    print()

    print("=== ineligibility reasons (a cohort may have several) ===")
    for code, n in report.reason_tally.most_common():
        print(f"  {code:52} {n:6,d}")
    print()

    print("=== record outcome scope (each record counted once) ===")
    print("  The benchmark vocabulary is deliberately narrow: only exact 'Active' / 'Not Active'")
    print("  primary text outcomes are accepted. A taxonomy-recognised outcome outside that set")
    print("  is *out of scope*, which is not the same as unknown — and it is never mapped in.")
    scope_total = 0
    for scope in (
        OutcomeScope.ACCEPTED,
        OutcomeScope.ACCEPTED_BUT_INELIGIBLE,
        OutcomeScope.RECOGNISED_OUT_OF_SCOPE,
        OutcomeScope.COMMENT_ONLY,
        OutcomeScope.UNKNOWN_PRIMARY,
        OutcomeScope.ABSENT,
    ):
        n = report.scope_tally.get(scope.value, 0)
        scope_total += n
        print(f"  {scope.value:30} {n:7,d}")
    print(f"  {'TOTAL':30} {scope_total:7,d}")
    print(f"  (grouped records: {len(records) - report.n_records_without_key:,}; "
          f"records without a cohort key: {report.n_records_without_key:,})")
    print()

    print("=== assay-level reconciliation ===")
    al = assay_level(records)
    for k, v in al.items():
        print(f"  {k:48} {v:6,d}")
    print()

    if report.qualified:
        print("=== qualified cohorts ===")
        for c in report.qualified[: args.show]:
            print(f"  {c.key}  active={c.n_active} not_active={c.n_not_active}")
    else:
        print("=== NO COHORT QUALIFIES ===")
        print("  This is a finding, not an empty audit: the inventory was read in full")
        print("  and every cohort failed a stated rule. The corpus contains no usable")
        print("  generic binary categorical benchmark.")
        print()
        print("  largest ineligible cohorts by record count:")
        for c in sorted(report.ineligible, key=lambda c: -c.n_records)[: args.show]:
            print(
                f"    {c.key}  n={c.n_records:5d} active={c.n_active} "
                f"not_active={c.n_not_active} reasons={','.join(c.reason_codes)}"
            )

    payload = {
        "rule_version": report.rule_version,
        "records_scanned": len(records),
        "records_without_key": report.n_records_without_key,
        "n_cohorts": len(report.cohorts),
        "n_qualified": len(report.qualified),
        "n_ineligible": len(report.ineligible),
        "reason_tally": dict(report.reason_tally),
        "scope_tally": dict(report.scope_tally),
        "audit_schema_version": report.audit_schema_version,
        "assay_level": al,
        "cohorts": [c.to_dict() for c in report.cohorts],
    }
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"\n-> {out}")

    if len(records) == 0:
        # An empty inventory is not a successful zero-result audit.
        print("\nERROR: no records were read; this audit did not evaluate anything", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
