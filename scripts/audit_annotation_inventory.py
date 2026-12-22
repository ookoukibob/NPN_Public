"""Annotation inventory audit — every number in chembl-annotation-integrity.md.

    python scripts/audit_annotation_inventory.py
    python scripts/audit_annotation_inventory.py --data-root data \
        --json data/scratch/annotation_inventory.json

Reads the raw ChEMBL activity cache (read-only), classifies every record with
:func:`np_core.data.annotations.classify_annotation`, and prints the inventory:
original annotation string, taxonomy class, record count, U3 rule, training
eligibility under both task scopes, and whether the record needs review.

Also joins the built dataset on ``activity_id`` -> ``source_record_id`` to
re-derive the "``standard_relation = '='`` with an inactive comment" population,
because that number is easy to state and easy to get wrong.

Writes nothing except an optional JSON dump under the gitignored ``data/scratch``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "services" / "np-core") not in sys.path:
    sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.data.annotations import (  # noqa: E402
    CHECK_ORDER,
    TAXONOMY_VERSION,
    TASK_GENERIC_BINARY,
    TASK_SINGLE_CONC_FUNCTIONAL,
    U3_COMMENT,
    AnnotationResult,
    build_inventory_from_results,
    classify_annotation,
)

#: Comment spellings that assert inactivity. Exact value or a documented prefix;
#: never a substring — ``"active"`` is a substring of ``"inactive"``.
INACTIVE_EXACT = frozenset({"inactive", "not active"})
INACTIVE_PREFIXES = ("inactive at",)

#: Relational operators a finite value can carry.
RELATION_ORDER = ("=", ">", ">=", "<", "<=", "~", None)


def is_inactive_claim(comment: str | None) -> bool:
    """Case-folded exact match or documented prefix. No substring test."""
    folded = (comment or "").strip().casefold()
    return folded in INACTIVE_EXACT or folded.startswith(INACTIVE_PREFIXES)


def _clip(text: str | None, width: int) -> str:
    if text is None:
        return "-"
    flat = text.replace("\n", " ").replace("|", "/")
    return flat if len(flat) <= width else flat[: width - 1] + "\u2026"


def _table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    aligns = aligns or ["l"] * len(headers)

    def fmt(cells: list[str]) -> str:
        out = []
        for i, cell in enumerate(cells):
            out.append(cell.rjust(widths[i]) if aligns[i] == "r" else cell.ljust(widths[i]))
        return "  ".join(out).rstrip()

    lines = [fmt(headers), "  ".join("-" * w for w in widths)]
    lines.extend(fmt(row) for row in rows)
    return "\n".join(lines)


def audit(data_root: Path, top: int) -> dict[str, Any]:
    started = time.perf_counter()
    files = sorted((data_root / "cache").rglob("chembl_act_*.json"))

    records: list[dict[str, Any]] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        activities = payload.get("activities") if isinstance(payload, dict) else payload
        records.extend(activities or [])

    # ---- classify once, generic scope; re-classify only the U3 family --------
    results: list[AnnotationResult] = [
        classify_annotation(r, task_scope=TASK_GENERIC_BINARY) for r in records
    ]
    functional: list[AnnotationResult] = [
        classify_annotation(r, task_scope=TASK_SINGLE_CONC_FUNCTIONAL) for r in records
    ]
    seconds = time.perf_counter() - started

    class_counts = Counter(r.annotation_class.value for r in results)
    rule_counts = Counter(r.rule.value for r in results)
    basis_counts = Counter(r.classification_basis.value for r in results)
    review_counts = Counter(r.requires_review for r in results)
    eligible_generic = Counter(r.label_eligibility.eligible for r in results)
    eligible_functional = Counter(r.label_eligibility.eligible for r in functional)
    exclusion_counts = Counter(
        r.exclusion_reason for r in results if r.exclusion_reason is not None
    )

    inventory = build_inventory_from_results(zip(results, functional))
    total_records = len(records)

    # ---- U3 -----------------------------------------------------------------
    u3_results = [r for r in results if r.source.activity_comment == U3_COMMENT]
    u3_functional = [r for r in functional if r.source.activity_comment == U3_COMMENT]
    u3_rules = Counter(r.rule.value for r in u3_results)
    u3_reasons = Counter(
        r.exclusion_reason for r in u3_functional if r.exclusion_reason is not None
    )
    check_pass = {
        name: sum(1 for r in u3_functional if r.label_eligibility.checks.get(name))
        for name in CHECK_ORDER
    }
    u3_text_values = Counter(r.source.text_value for r in u3_results)
    u3_assay_types = Counter(r.source.assay_type for r in u3_results)
    u3_assays = sorted({r.source.assay_chembl_id for r in u3_results if r.source.assay_chembl_id})
    u3_targets = sorted({r.source.target_chembl_id for r in u3_results if r.source.target_chembl_id})

    # ---- inactive claims and the "=" conflict population --------------------
    inactive_records = [r for r in records if is_inactive_claim(r.get("activity_comment"))]
    inactive_results = [r for r in results if is_inactive_claim(r.source.activity_comment)]
    inactive_relation = Counter(r.source.standard_relation for r in inactive_results)
    eq_inactive = [r for r in inactive_results if r.source.standard_relation == "="]
    eq_relation_counts = Counter(
        (
            r.source.standard_type,
            r.source.standard_relation,
            r.source.standard_value is not None,
        )
        for r in inactive_results
    )

    # ---- built dataset join -------------------------------------------------
    built_path = data_root / "datasets" / "cns_chembl_v1.activities.parquet"
    built_rows = 0
    built_join_ok = 0
    built_eq_inactive = 0
    built_eq_by_raw_relation: dict[str, int] = {}
    built_relation_rewritten = 0
    if built_path.exists():
        import pandas as pd

        frame = pd.read_parquet(built_path, columns=["source_record_id", "qualifier"])
        built_rows = len(frame)
        raw_by_id = {str(r.get("activity_id")): r for r in inactive_records}
        joined = frame[frame["source_record_id"].astype(str).isin(set(raw_by_id))]
        built_join_ok = len(joined)
        eq = frame[frame["qualifier"] == "="]
        eq_with_inactive = eq[eq["source_record_id"].astype(str).isin(set(raw_by_id))]
        built_eq_inactive = len(eq_with_inactive)
        built_eq_by_raw_relation = dict(
            Counter(
                raw_by_id[aid].get("standard_relation")
                for aid in eq_with_inactive["source_record_id"].astype(str)
            )
        )
        # Did the build rewrite the relation? Compare each joined row's qualifier
        # against the raw operator. '=' is the build's EXACT; null raw relations are
        # mapped to EXACT by chembl._qualifier, which is not a rewrite of the payload
        # but is a change of meaning and is counted separately.
        mapping = {"=": "=", ">": ">", ">=": ">=", "<": "<", "<=": "<=", "~": "~"}
        for aid, qualifier in zip(
            eq_with_inactive["source_record_id"].astype(str),
            eq_with_inactive["qualifier"],
        ):
            raw_relation = raw_by_id[aid].get("standard_relation")
            if raw_relation is not None and mapping.get(raw_relation) != qualifier:
                built_relation_rewritten += 1

    # ---- text_value availability -------------------------------------------
    text_value_rows = [r for r in results if r.source.text_value]
    text_value_values = Counter(r.source.text_value for r in text_value_rows)
    text_value_vs_standard = sum(
        1 for r in results if r.source.text_value != r.source.standard_text_value
    )
    standard_types_null_value = Counter(
        r.source.standard_type for r in results if r.source.standard_value in (None, "")
    )

    summary = {
        "taxonomy_version": TAXONOMY_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_root": str(data_root),
        "files": len(files),
        "records": total_records,
        "targets": len({r.get("target_chembl_id") for r in records}),
        "distinct_non_empty_comments": len(
            {r.get("activity_comment") for r in records if (r.get("activity_comment") or "").strip()}
        ),
        "annotated_records": sum(
            1 for r in records if (r.get("activity_comment") or "").strip()
        ),
        "seconds": round(seconds, 2),
        "class_counts": dict(class_counts),
        "rule_counts": dict(rule_counts),
        "basis_counts": dict(basis_counts),
        "requires_review": dict(review_counts),
        "eligible_generic_binary": dict(eligible_generic),
        "eligible_functional_screen": dict(eligible_functional),
        "exclusion_reasons": dict(exclusion_counts),
        "text_value": {
            "populated": len(text_value_rows),
            "values": dict(text_value_values),
            "differs_from_standard_text_value": text_value_vs_standard,
        },
        "standard_type_with_null_standard_value": dict(standard_types_null_value),
        "inactive_claims": {
            "records": len(inactive_results),
            "unique_activity_ids": len(
                {str(r.source.activity_id) for r in inactive_results}
            ),
            "relation_counts": {
                (k if k is not None else "NULL"): v for k, v in inactive_relation.items()
            },
            "equal_relation_records": len(eq_inactive),
            "equal_relation_classes": dict(
                Counter(r.annotation_class.value for r in eq_inactive)
            ),
            "standard_type_x_relation": {
                f"{st}|{rel}|value={'yes' if has else 'no'}": count
                for (st, rel, has), count in sorted(
                    eq_relation_counts.items(),
                    key=lambda kv: (-kv[1], str(kv[0])),
                )
            },
        },
        "u3": {
            "comment": U3_COMMENT,
            "records": len(u3_results),
            "rules": dict(u3_rules),
            "eligible_generic_binary": sum(
                1 for r in u3_results if r.label_eligibility.eligible
            ),
            "eligible_functional_screen": sum(
                1 for r in u3_functional if r.label_eligibility.eligible
            ),
            "exclusion_reasons": dict(u3_reasons),
            "check_pass_counts": check_pass,
            "text_value": dict(u3_text_values),
            "assay_type": dict(u3_assay_types),
            "assays": u3_assays,
            "targets": u3_targets,
            "standard_value_present": sum(
                1 for r in u3_results if r.source.standard_value not in (None, "")
            ),
            "standard_relation_present": sum(
                1 for r in u3_results if r.source.standard_relation
            ),
        },
        "built_dataset": {
            "rows": built_rows,
            "joined_on_source_record_id": built_join_ok,
            "qualifier_equal_with_inactive_comment": built_eq_inactive,
            "qualifier_equal_by_raw_relation": {
                (k if k is not None else "NULL"): v
                for k, v in built_eq_by_raw_relation.items()
            },
            "relation_rewritten_by_build": built_relation_rewritten,
        },
        "inventory": [row.to_dict() for row in inventory],
        "inventory_rows": len(inventory),
    }
    return summary


def report(summary: dict[str, Any], top: int) -> str:
    out: list[str] = []
    add = out.append

    add("=" * 108)
    add("ChEMBL annotation inventory")
    add(f"taxonomy {summary['taxonomy_version']}")
    add("=" * 108)
    add("")
    add("1. Corpus")
    add(f"   files                   {summary['files']}")
    add(f"   activity records        {summary['records']:,}")
    add(f"   targets                 {summary['targets']}")
    add(f"   records with a comment  {summary['annotated_records']:,}")
    add(f"   distinct non-empty      {summary['distinct_non_empty_comments']:,}")
    add(f"   classified in           {summary['seconds']}s")
    add("")
    add("2. text_value availability (empirical)")
    tv = summary["text_value"]
    add(f"   populated on            {tv['populated']:,} records")
    for value, count in sorted(tv["values"].items(), key=lambda kv: -kv[1]):
        add(f"     {count:6d}  {value!r}")
    add(f"   differs from standard_text_value on {tv['differs_from_standard_text_value']:,}"
        " rows (casing/underscore only)")
    add("")
    add("3. Taxonomy totals")
    rows = [[cls, f"{count:,}"] for cls, count in
            sorted(summary["class_counts"].items(), key=lambda kv: -kv[1])]
    rows += [["(total)", f"{sum(summary['class_counts'].values()):,}"]]
    add(_table(["class", "records"], rows, ["l", "r"]))
    add("")
    add("   rule distribution:  " + "  ".join(
        f"{k}={v:,}" for k, v in sorted(summary["rule_counts"].items())))
    add("   basis distribution: " + "  ".join(
        f"{k}={v:,}" for k, v in sorted(summary["basis_counts"].items())))
    add("   requires_review:    " + "  ".join(
        f"{k}={v:,}" for k, v in sorted(summary["requires_review"].items())))
    add(f"   eligible (generic binary)     "
        f"{summary['eligible_generic_binary'].get(True, 0):,}")
    add(f"   eligible (functional screen)  "
        f"{summary['eligible_functional_screen'].get(True, 0):,}")
    add("")
    add(f"4. Inventory — top {top} annotations by record count")
    header = ["#", "annotation", "class", "count", "rule", "elig", "review"]
    body: list[list[str]] = []
    for i, row in enumerate(summary["inventory"][:top], start=1):
        body.append([
            str(i),
            _clip(row["annotation"], 58),
            row["annotation_class"],
            f"{row['count']:,}",
            row["rule"],
            ("Y" if row["eligible_generic_binary"] else "-")
            + "/"
            + ("Y" if row["eligible_functional_screen"] else "-"),
            "yes" if row["requires_review"] else "-",
        ])
    add(_table(header, body, ["r", "l", "l", "r", "l", "l", "l"]))
    add(f"   ({summary['inventory_rows']} inventory rows in total; "
        "'elig' is generic/functional-screen)")
    add("")
    add("5. U3 — single-concentration phrase")
    u3 = summary["u3"]
    add(f"   comment   {u3['comment']!r}")
    add(f"   records   {u3['records']:,}")
    add(f"   text_value {u3['text_value']}")
    add(f"   assay_type {u3['assay_type']}   assays {len(u3['assays'])}   "
        f"targets {len(u3['targets'])}")
    add(f"   standard_value present on {u3['standard_value_present']}; "
        f"standard_relation present on {u3['standard_relation_present']}")
    add("   rules:  " + "  ".join(f"{k}={v:,}" for k, v in sorted(u3["rules"].items())))
    add(f"   eligible generic binary    {u3['eligible_generic_binary']:,}")
    add(f"   eligible functional screen {u3['eligible_functional_screen']:,}")
    add("   check pass counts (functional scope):")
    for name in CHECK_ORDER:
        add(f"     {name:52s} {u3['check_pass_counts'][name]:,}/{u3['records']:,}")
    add("   exclusion reasons: " + ", ".join(
        f"{k}={v:,}" for k, v in sorted(u3["exclusion_reasons"].items(), key=lambda kv: -kv[1])))
    add("")
    add("6. Inactive claims, and the '=' population")
    ic = summary["inactive_claims"]
    add(f"   inactive-claim records        {ic['records']:,} "
        f"({ic['unique_activity_ids']:,} distinct activity_id)")
    add(f"   by raw standard_relation      {ic['relation_counts']}")
    add(f"   with standard_relation '='    {ic['equal_relation_records']:,}")
    add(f"   classified as                 {ic['equal_relation_classes']}")
    add("")
    bd = summary["built_dataset"]
    add("7. Built dataset join")
    add(f"   rows                          {bd['rows']:,}")
    add(f"   joined on activity_id         {bd['joined_on_source_record_id']:,}")
    add(f"   qualifier '=' with inactive comment  {bd['qualifier_equal_with_inactive_comment']:,}")
    add(f"   of those, by RAW relation     {bd['qualifier_equal_by_raw_relation']}")
    add(f"   relations rewritten by build  {bd['relation_rewritten_by_build']}")
    add("")
    return "\n".join(out)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(ROOT / "data"),
                        help="directory holding cache/ and datasets/ (read-only)")
    parser.add_argument("--json", default=None,
                        help="write the machine-readable inventory here "
                             "(default: data/scratch/annotation_inventory.json)")
    parser.add_argument("--top", type=int, default=15,
                        help="how many inventory rows to print")
    parser.add_argument("--quiet", action="store_true", help="suppress the text report")
    args = parser.parse_args(list(argv) if argv is not None else None)

    data_root = Path(args.data_root)
    summary = audit(data_root, args.top)
    if not args.quiet:
        print(report(summary, args.top))

    target = Path(args.json) if args.json else data_root / "scratch" / "annotation_inventory.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    if not args.quiet:
        print(f"json: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
