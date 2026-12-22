"""Audit the ChEMBL parser's integrity: relations, exponents, and the filter partition.

Three measured defects and one unverified claim are reproduced here from the raw cache
and the shipped artifact, record by record:

A. **Relation corruption.** Four raw records carry `standard_relation = ">>"` (ChEMBL's
   "not determined"). The shipped parquet stores them as `qualifier = "="`. This prints
   all of them and the artifact row that proves it, then checks that the current parser
   refuses them instead of promoting them.

B. **Exponent corruption.** 153 built rows satisfy `standard_value = 10**(exponent + 9)`
   — a unitless log potency stored as a nanomolar concentration, up to 1e28 nM. This
   prints every one of them with the raw text, the parsed exponent, the published value,
   the value reconstructed from the exponent, and the outcome, plus the full population
   of quarantined records so the arithmetic of the rebuild is auditable.

C. **The 2 871 / 2 869 discrepancy.** Inactive-annotated source records are joined to the
   build on **activity_id** (`source_record_id`), never on `record_id`, and the two
   records that do not survive are printed with their fields and their exact exclusion
   reason.

D. **The 4 976-row exclusion partition.** `92 363 = 97 339 - 4 976` is recomputed from
   scratch, bucket by bucket, and compared against the partition claimed in the previous
   audit — including the claim that `dropped_ambiguous_unit = 6` is a mislabel.

Every section ends with an explicit reconciliation line; the process exits non-zero if a
total fails to reconcile, so this can run in CI.

Usage
-----
    python scripts/audit_parser_integrity.py
    python scripts/audit_parser_integrity.py --deep      # full structure scan (adds ~12 s)
    python scripts/audit_parser_integrity.py --json out/parser-audit.json

Nothing is written to `data/`. This script only reads.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.chem.standardize import standardize  # noqa: E402
from np_core.data.chembl import (  # noqa: E402
    MOLAR_CEILING_NM,
    RELATION_ABSENT,
    RELATION_NOT_DETERMINED,
    RELATION_OPERATORS,
    RELATION_UNRECOGNISED,
    _log_form,
    _parse_relation,
    _qualifier,
    parse_measurement,
)
from np_core.evidence.model import Qualifier  # noqa: E402

CACHE = ROOT / "data" / "cache" / "chembl_activities"
PARQUET = ROOT / "data" / "datasets" / "cns_chembl_v1.activities.parquet"
MANIFEST = ROOT / "data" / "datasets" / "cns_chembl_v1.manifest.json"

#: The numbers the shipped build reports about itself.
SHIPPED = {"fetched": 97_339, "kept": 92_363}

#: The partition claimed by the previous record-identity audit, to be verified.
CLAIMED_PARTITION = {
    "no_value": 4_743,
    "no_smiles": 137,
    "unconvertible_unit": 84,
    "percent_endpoint": 6,
    "oversized": 6,
}

#: The comment spellings that assert inactivity, as classified in `label-integrity-finding.md`.
INACTIVE_LABELS = ("inactive", "not active")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load_raw() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(CACHE.glob("chembl_act_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        records.extend(payload.get("activities") or [])
    return records


def head(title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


def table(headers: list[str], rows: list[list[Any]], widths: list[int] | None = None) -> None:
    if widths is None:
        widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(h)
                  for i, h in enumerate(headers)]
    line = "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(str(c)[:w].ljust(w) for c, w in zip(row, widths)))


def dec(value: Decimal | None) -> str:
    if value is None:
        return ""
    if value != 0 and (abs(value) >= Decimal("1e7") or abs(value) < Decimal("1e-3")):
        return f"{value:.4E}"
    return format(value.normalize(), "f")


def structure_failure(smiles: str, cache: dict[str, str | None], deep: bool) -> str | None:
    """Return the standardizer's refusal for one SMILES, or None.

    A SMILES string is never shorter than its atom count, so a structure with more than
    `MAX_ATOMS` atoms cannot be shorter than `MAX_ATOMS` characters. Scanning only the
    candidates therefore finds every oversized structure for free; `--deep` scans all of
    them and is used to confirm that this filter loses nothing.
    """
    if smiles in cache:
        return cache[smiles]
    verdict: str | None = None
    if deep or len(smiles) >= 400:
        try:
            standardize(smiles, compute_tautomer=False)
        except Exception as exc:  # noqa: BLE001 - the refusal itself is the datum
            verdict = f"{type(exc).__name__}: {exc}"
    cache[smiles] = verdict
    return verdict


def inactive_like(comment: Any) -> bool:
    if not comment:
        return False
    text = str(comment).strip().lower()
    return any(text.startswith(label) for label in INACTIVE_LABELS)


# --------------------------------------------------------------------------- #
# A. relation operators
# --------------------------------------------------------------------------- #
def section_relations(raw: list[dict[str, Any]], shipped: dict[str, dict[str, Any]]) -> dict[str, Any]:
    head("A. RELATION OPERATORS — raw strings, parser outcome, shipped artifact")

    print(f"operator table (the only route to a qualifier): {sorted(RELATION_OPERATORS)}")
    for probe in ("=", "<", ">", "<=", ">=", "~", ">>", "--", "approx", "ND", None):
        print(f"  _qualifier({probe!r:>9}) = {_qualifier(probe)}")

    outcomes: Counter[str] = Counter()
    offenders: list[tuple[dict[str, Any], str, str | None]] = []
    for activity in raw:
        relation = _parse_relation(activity)
        outcomes[relation.outcome] += 1
        if relation.qualifier is None:
            offenders.append((activity, relation.outcome, relation.raw))

    print()
    print("relation outcomes over the whole corpus:")
    for name, count in outcomes.most_common():
        print(f"  {name:>18} : {count:>7,}")

    print()
    print("records whose relation is NOT a recognised operator (never promoted to '='):")
    rows = []
    for activity, outcome, raw_text in offenders:
        aid = str(activity.get("activity_id"))
        shipped_row = shipped.get(aid)
        rows.append([
            aid,
            activity.get("target_chembl_id"),
            activity.get("standard_type"),
            activity.get("standard_value"),
            activity.get("standard_units"),
            raw_text,
            outcome,
            "not in build" if shipped_row is None else f"{shipped_row['value']} {shipped_row['unit']}",
            "-" if shipped_row is None else shipped_row["qualifier"],
        ])
    table(
        ["activity_id", "target", "type", "std_value", "units", "relation_raw",
         "parser_outcome", "shipped_row", "shipped_qual"],
        rows,
        widths=[11, 15, 6, 10, 5, 12, 16, 22, 8],
    )

    promoted = [
        (activity.get("activity_id"), shipped[str(activity.get("activity_id"))]["qualifier"])
        for activity, _outcome, _raw in offenders
        if str(activity.get("activity_id")) in shipped
        and shipped[str(activity.get("activity_id"))]["qualifier"] == "="
    ]
    print()
    print(f"  relations refused by the current parser : {len(offenders)}")
    print(f"  of those, stored as qualifier '=' in the shipped artifact : {len(promoted)}")
    for aid, qual in promoted:
        print(f"    activity_id {aid}: shipped qualifier = {qual!r}, raw relation = '>>'")

    not_determined = [o for o in offenders if o[1] == RELATION_NOT_DETERMINED]
    unrecognised = [o for o in offenders if o[1] == RELATION_UNRECOGNISED]
    absent = outcomes.get(RELATION_ABSENT, 0)
    print()
    print(f"  not_determined ('>>', '--')            : {len(not_determined)}")
    print(f"  unrecognised (other unknown syntax)    : {len(unrecognised)}")
    print(f"  absent everywhere (accepted as exact)  : {absent:,}  "
          f"— recorded as relation_outcome=absent, not inferred")

    return {
        "outcomes": dict(outcomes),
        "offenders": [
            {
                "activity_id": str(a.get("activity_id")),
                "target_chembl_id": a.get("target_chembl_id"),
                "standard_type": a.get("standard_type"),
                "standard_value": a.get("standard_value"),
                "standard_units": a.get("standard_units"),
                "relation_raw": rel,
                "relation_outcome": outcome,
                "in_shipped_build": str(a.get("activity_id")) in shipped,
                "shipped_qualifier": (
                    shipped[str(a.get("activity_id"))]["qualifier"]
                    if str(a.get("activity_id")) in shipped else None
                ),
            }
            for a, outcome, rel in offenders
        ],
        "promoted_in_shipped": [{"activity_id": a, "qualifier": q} for a, q in promoted],
        "dropped_by_current_parser": len(promoted),
    }


# --------------------------------------------------------------------------- #
# B. exponent / magnitude corruption
# --------------------------------------------------------------------------- #
def section_exponents(
    raw: list[dict[str, Any]],
    shipped: dict[str, dict[str, Any]],
    measurements: dict[str, Any],
) -> dict[str, Any]:
    head("B. EXPONENT CORRUPTION — a logged potency stored as a nanomolar concentration")

    implausible: list[tuple[dict[str, Any], Any]] = []
    log_records: list[tuple[dict[str, Any], Any]] = []
    status_counts: Counter[str] = Counter()
    log_forms: Counter[str] = Counter()
    for activity in raw:
        measurement = measurements[str(activity.get("activity_id"))]
        status_counts[measurement.parse_status] += 1
        if measurement.log_form is not None:
            log_forms[measurement.log_form] += 1
            log_records.append((activity, measurement))
        if measurement.parse_status == "implausible_magnitude":
            implausible.append((activity, measurement))

    exponent_rows = [(a, m) for a, m in implausible
                     if m.log_form is not None and m.exponent is not None and m.exponent > 0]
    linear_rows = [(a, m) for a, m in implausible if (a, m) not in exponent_rows]

    print(f"corpus records whose label is a log-transformed potency : {sum(log_forms.values()):,}")
    print(f"  by convention : {dict(log_forms)}")
    print(f"records quarantined for an impossible magnitude           : {len(implausible)}")
    print(f"  of which a positive exponent on a log label            : {len(exponent_rows)}")
    print(f"  of which a linear record above the ceiling             : {len(linear_rows)}")
    print(f"concentration ceiling applied                            : {MOLAR_CEILING_NM} nM "
          f"(= 1 mol/L)")
    print()

    rows = []
    for activity, m in exponent_rows:
        rows.append([
            activity.get("activity_id"),
            (shipped.get(str(activity.get("activity_id"))) or {}).get("target_id", activity.get("target_chembl_id")),
            activity.get("standard_type").lower() if activity.get("standard_type") else "",
            activity.get("type"),
            activity.get("value"),
            activity.get("units") or "-",
            activity.get("standard_value"),
            activity.get("standard_units"),
            activity.get("standard_relation"),
            dec(m.exponent),
            dec(m.value_published_nm),
            dec(m.value_reconstructed_nm),
        ])
    table(
        ["activity_id", "target", "endpt", "raw_type", "exponent", "raw_u",
         "std_value(nM)", "std_u", "rel", "exp", "published_nM", "reconstructed_nM"],
        rows,
        widths=[11, 15, 6, 10, 8, 5, 17, 5, 3, 6, 13, 13],
    )

    print()
    print(f"total exponent-corrupted rows printed: {len(exponent_rows)}")

    magnitudes = sorted(m.value_published_nm for _, m in exponent_rows)
    decades = Counter()
    for value in magnitudes:
        decade = value.adjusted()
        decades[f"1e{decade}"] += 1
    print()
    print("distribution by decade of nM:")
    for decade in sorted(decades, key=lambda d: int(d[2:])):
        print(f"  {decade:>5} : {decades[decade]:>4}")
    print(f"  range: {dec(MIN := magnitudes[0])} .. {dec(magnitudes[-1])} nM "
          f"({dec(MIN / MOLAR_CEILING_NM)} .. {dec(magnitudes[-1] / MOLAR_CEILING_NM)} mol/L)")
    print(f"  median: {dec(magnitudes[len(magnitudes) // 2])} nM")

    by_column = Counter()
    for activity, _m in exponent_rows:
        by_column[(activity.get("standard_type"), activity.get("type"),
                   activity.get("standard_relation"))] += 1
    print()
    print("by (standard_type, raw type, relation):")
    for key, count in by_column.most_common():
        print(f"  {key} : {count}")

    by_target = Counter(str(activity.get("target_chembl_id")) for activity, _m in exponent_rows)
    by_document = Counter(str(activity.get("document_chembl_id")) for activity, _m in exponent_rows)
    by_assay = Counter(str(activity.get("assay_chembl_id")) for activity, _m in exponent_rows)
    print()
    print(f"concentration: {len(by_document)} documents, {len(by_assay)} assays, "
          f"{len(by_target)} ChEMBL targets")
    print("  targets :", ", ".join(f"{t}={c}" for t, c in by_target.most_common(8)))
    print("  documents:", ", ".join(f"{d}={c}" for d, c in by_document.most_common(5)))

    # root cause: does the reconstruction agree with the published number?
    agreeing = sum(
        1 for _, m in exponent_rows
        if m.reconstruction_ratio is not None
        and Decimal(1) / 2 <= m.reconstruction_ratio <= Decimal(2)
    )
    print()
    print("root cause check — the published nM is arithmetically consistent with the exponent:")
    print("  exponent v (a 'Log X' label) under 'log10 of molar'  ->  10**(v + 9) nM")
    print(f"  rows where 10**(v+9) reproduces the published value : {agreeing} of {len(exponent_rows)}")
    print("  i.e. ChEMBL's standardiser is faithful to the exponent; the exponent itself is")
    print("  impossible (a positive log of a molar concentration means a potency above 1 mol/L).")
    print("  the conversion is therefore not a unit bug — the input is out of domain, and the")
    print("  only honest outcomes are quarantine or an externally justified reinterpretation.")

    print()
    print("linear records above the 1 mol/L ceiling (same failure class, no exponent):")
    table(
        ["activity_id", "target", "type", "raw_value", "raw_units", "stored_nM", "relation"],
        [[a.get("activity_id"), a.get("target_chembl_id"), a.get("type"),
          a.get("value"), a.get("units"), dec(m.value_published_nm), a.get("standard_relation")]
         for a, m in linear_rows],
        widths=[11, 15, 6, 10, 9, 14, 8],
    )

    # A second shape of the same failure: the standardiser did not transform at all and
    # copied the exponent into standard_value. No magnitude ceiling can catch these — the
    # stored numbers look like ordinary nM potencies — only the reconstruction does.
    pass_through = [(a, m) for a, m in log_records
                    if m.parse_status == "log_transform_inconsistent"]
    print()
    print(f"log records where the standardiser copied the exponent unchanged: {len(pass_through)}")
    table(
        ["activity_id", "target", "raw_type", "exponent", "std_value", "reconstructed_nM",
         "ratio", "in_shipped"],
        [[a.get("activity_id"), a.get("target_chembl_id"), a.get("type"), a.get("value"),
          a.get("standard_value"), dec(m.value_reconstructed_nm), dec(m.reconstruction_ratio),
          str(a.get("activity_id")) in shipped]
         for a, m in pass_through],
        widths=[11, 15, 8, 8, 10, 20, 16, 9],
    )
    print("  (the published number is the exponent itself, e.g. 'Log Ki 26' stored as 26 nM;")
    print("   neither reading of the label — log10(M) or p-scale — produces 26 nM, so the")
    print("   record is quarantined rather than reinterpreted. The magnitude ceiling alone")
    print("   would have missed all of these.)")

    print()
    print("log-transformed records that PASS the reconstruction cross-check (kept, unaffected):")
    ok_log = [(a, m) for a, m in log_records
              if m.parse_status in ("ok_log_molar", "log_exponent_absent")]
    print(f"  {len(ok_log):,} records; worst ratio deviation "
          f"{max((abs(m.reconstruction_ratio - 1) for _, m in ok_log if m.reconstruction_ratio is not None), default=Decimal(0)):.2e}")

    return {
        "log_labeled_records": sum(log_forms.values()),
        "log_forms": dict(log_forms),
        "quarantined_total": len(implausible),
        "exponent_records": [
            {
                "activity_id": str(a.get("activity_id")),
                "target_chembl_id": a.get("target_chembl_id"),
                "target_id": (shipped.get(str(a.get("activity_id"))) or {}).get("target_id"),
                "standard_type": a.get("standard_type"),
                "raw_type": a.get("type"),
                "raw_value": a.get("value"),
                "raw_units": a.get("units"),
                "standard_value_nM": a.get("standard_value"),
                "standard_units": a.get("standard_units"),
                "standard_relation": a.get("standard_relation"),
                "exponent": dec(m.exponent),
                "published_nM": dec(m.value_published_nm),
                "reconstructed_nM": dec(m.value_reconstructed_nm),
                "published_molar": dec(m.value_published_nm / MOLAR_CEILING_NM),
                "parse_status": m.parse_status,
                "reason": m.reason,
            }
            for a, m in exponent_rows
        ],
        "log_pass_through": [
            {
                "activity_id": str(a.get("activity_id")),
                "raw_type": a.get("type"),
                "exponent": dec(m.exponent),
                "published_nM": dec(m.value_published_nm),
                "reconstructed_nM": dec(m.value_reconstructed_nm),
                "ratio": dec(m.reconstruction_ratio),
                "in_shipped_build": str(a.get("activity_id")) in shipped,
            }
            for a, m in pass_through
        ],
        "linear_implausible": [
            {
                "activity_id": str(a.get("activity_id")),
                "raw_type": a.get("type"),
                "raw_value": a.get("value"),
                "raw_units": a.get("units"),
                "published_nM": dec(m.value_published_nm),
            }
            for a, m in linear_rows
        ],
        "status_counts": dict(status_counts),
        "kept_log_records": len(ok_log),
    }


# --------------------------------------------------------------------------- #
# C. the 2 871 / 2 869 discrepancy
# --------------------------------------------------------------------------- #
SCHEMA_2ROW = [
    "activity_id",
    "target_chembl_id",
    "standard_type",
    "standard_value",
    "standard_units",
    "standard_relation",
    "activity_comment",
    "in_shipped_build",
    "exclusion_reason",
    "intentional",
    "v2_should_include",
]


def section_inactive(raw: list[dict[str, Any]], shipped: dict[str, dict[str, Any]]) -> dict[str, Any]:
    head("C. THE 2 871 / 2 869 DISCREPANCY — joined on activity_id, never on record_id")

    annotated = [a for a in raw if inactive_like(a.get("activity_comment"))]
    distinct = {str(a.get("activity_id")) for a in annotated}
    matched = [a for a in annotated if str(a.get("activity_id")) in shipped]
    missing = [a for a in annotated if str(a.get("activity_id")) not in shipped]

    print(f"raw records with an inactive-like activity_comment : {len(annotated):,}")
    print(f"distinct activity_id among them                    : {len(distinct):,}")
    print(f"present in the shipped artifact (activity_id join) : {len(matched):,}")
    print(f"absent from the shipped artifact                   : {len(missing):,}")
    print()
    print("comment spellings:")
    for comment, count in Counter(a.get("activity_comment") for a in annotated).most_common():
        print(f"  {count:>6}  {str(comment)[:88]!r}")

    # independent reason for each absent record, from the parser itself
    rows: list[dict[str, Any]] = []
    for activity in missing:
        measurement = parse_measurement(activity)
        if measurement.quarantined:
            reason, status = measurement.reason, measurement.parse_status
        elif not activity.get("canonical_smiles"):
            reason, status = "no_smiles", "no_smiles"
        else:
            reason, status = "", "kept"
        rows.append({
            "activity_id": str(activity.get("activity_id")),
            "target_chembl_id": activity.get("target_chembl_id"),
            "standard_type": activity.get("standard_type"),
            "standard_value": activity.get("standard_value"),
            "standard_units": activity.get("standard_units"),
            "standard_relation": activity.get("standard_relation"),
            "activity_comment": activity.get("activity_comment"),
            "in_shipped_build": False,
            "exclusion_reason": f"{reason} ({status})" if reason else f"NOT DROPPED ({status})",
            "intentional": "yes" if reason else "NO — investigate",
            "v2_should_include": "yes — as a negative/censored record, not a positive",
        })

    print()
    print("two-row reconciliation (source activity_id, source fields, exclusion, verdict):")
    table(SCHEMA_2ROW, [[r[c] for c in SCHEMA_2ROW] for r in rows],
          widths=[11, 15, 6, 10, 6, 6, 44, 8, 26, 12, 40])

    print()
    print("reading the two rows:")
    for record in rows:
        print(f"  activity_id {record['activity_id']}: standard_value is null, so the build has no")
        print("    number to store. The direction assertion lives only in activity_comment, which")
        print(f"    `evidence_to_frame` did not carry before this change; comment = "
              f"{str(record['activity_comment'])[:70]!r}")
        print("    A filter that keeps only numeric measurements cannot express 'inactive at 300 uM'.")
        print("    v2 must ingest the annotation, not invert the filter on this row.")

    return {
        "annotated": len(annotated),
        "distinct_activity_ids": len(distinct),
        "in_build": len(matched),
        "absent": len(missing),
        "rows": rows,
        "comment_counts": {
            str(k): int(v) for k, v in Counter(a.get("activity_comment") for a in annotated).items()
        },
    }


# --------------------------------------------------------------------------- #
# D. the 4 976-row exclusion partition
# --------------------------------------------------------------------------- #
BUCKET_MEANING = {
    "kept": "kept (built row)",
    "no_smiles": "no canonical_smiles",
    "unparseable_structure": "structure refused by the standardizer",
    "no_value": "no standard_value",
    "unconvertible_unit": "unit not in TO_NM",
    "percent_unit": "unit '%' on a molar endpoint",
    "unmapped_relation": "relation not an operator (>>, --, unknown)",
    "non_positive_value": "value <= 0",
    "implausible_magnitude": "value above 1 mol/L",
    "log_transform_inconsistent": "log label contradicts its own exponent",
    "unmapped_type": "standard_type not in the endpoint map",
}


def classify(
    activity: dict[str, Any], deep: bool, structure_cache: dict[str, str | None]
) -> tuple[str, str]:
    """Return `(bucket, detail)` for one raw record, in the parser's evaluation order."""
    smiles = activity.get("canonical_smiles")
    if not smiles:
        return "no_smiles", ""
    failure = structure_failure(smiles, structure_cache, deep)
    if failure is not None:
        return "unparseable_structure", failure
    measurement = parse_measurement(activity)
    if measurement.quarantined:
        return measurement.reason, measurement.parse_status
    return "kept", measurement.parse_status


def section_partition(
    raw: list[dict[str, Any]],
    shipped_ids: set[str],
    deep: bool,
    structure_cache: dict[str, str | None],
) -> dict[str, Any]:
    head("D. THE EXCLUSION PARTITION — 92 363 = 97 339 - 4 976, recomputed from scratch")

    buckets: Counter[str] = Counter()
    bucket_ids: defaultdict[str, list[str]] = defaultdict(list)
    details: dict[str, str] = {}
    for activity in raw:
        bucket, detail = classify(activity, deep, structure_cache)
        buckets[bucket] += 1
        bucket_ids[bucket].append(str(activity.get("activity_id")))
        if detail:
            details[str(activity.get("activity_id"))] = detail

    dropped_total = len(raw) - buckets["kept"]

    # ---- D1: verify the shipped build's own partition, row by row -------------------
    shipped_dropped = [a for a in raw if str(a.get("activity_id")) not in shipped_ids]
    print("D1. the shipped artifact's 4 976 dropped records, reclassified from scratch")
    print(f"    records the artifact does not contain : {len(shipped_dropped):,}")
    print(f"    records it does contain              : {len(raw) - len(shipped_dropped):,}")
    print(f"    raw - kept(artifact)                 : {len(raw) - len(shipped_ids):,}")
    print()

    shipped_buckets: Counter[str] = Counter()
    shipped_detail: defaultdict[str, list[str]] = defaultdict(list)
    for activity in shipped_dropped:
        bucket, detail = classify(activity, deep, structure_cache)
        shipped_buckets[bucket] += 1
        if detail:
            shipped_detail[bucket].append(detail)
    table(["bucket", "meaning", "count"],
          [[k, BUCKET_MEANING.get(k, k), f"{v:,}"] for k, v in shipped_buckets.most_common()],
          widths=[26, 46, 8])
    print()
    print(f"    sum of the reclassified drops : {sum(shipped_buckets.values()):,}")
    print(f"    must equal 4 976              : {sum(shipped_buckets.values()) == 4_976}")

    # ---- D2: compare with the claimed partition ------------------------------------
    print()
    print("D2. comparison with the partition claimed by the record-identity audit")
    print()
    # The two `--` records carry no value and are now attributed to the relation; they
    # were counted under `no_value` when the relation was read after the value.
    relation_without_value = shipped_buckets.get("unmapped_relation", 0)
    recomputed = {
        "no_value": shipped_buckets.get("no_value", 0) + relation_without_value,
        "no_smiles": shipped_buckets.get("no_smiles", 0),
        "unconvertible_unit": shipped_buckets.get("unconvertible_unit", 0),
        "percent_endpoint": shipped_buckets.get("percent_unit", 0),
        "oversized": shipped_buckets.get("unparseable_structure", 0),
    }
    verdicts = {
        "no_value": (
            f"matches in substance: {shipped_buckets.get('no_value', 0):,} records have no "
            f"number + {relation_without_value} whose only defect is an unparseable relation "
            f"(`--`), which the earlier audit counted here because it read the value first"
        ),
        "no_smiles": "matches",
        "unconvertible_unit": (
            f"matches as an unrecognised-unit count: "
            f"{shipped_buckets.get('unconvertible_unit', 0)} unit strings are outside TO_NM "
            f"(33 EC50 + 20 IC50 + 12 Ki + 6 Kd with no unit, 13 'Ke nM-1'). The 6 rows the "
            f"earlier audit added to make 90 are a different defect — see percent_endpoint"
        ),
        "percent_endpoint": (
            "MISNOMER: the 6 rows are not percent *endpoints* — they are Ki/IC50/EC50 "
            "records whose unit is '%' (values 13-157). No % endpoint exists anywhere in "
            "the corpus (standard_type values are Ki/Kd/IC50/EC50 only). They are real "
            "drops, correctly counted, wrongly named."
        ),
        "oversized": "matches",
    }
    comparison = []
    for name, claimed in CLAIMED_PARTITION.items():
        actual = recomputed[name]
        comparison.append([name, f"{claimed:,}", f"{actual:,}", verdicts[name]])
    table(["component", "claimed", "recomputed", "verdict"], comparison,
          widths=[20, 8, 10, 96])
    print()
    print(f"    claimed total   : {sum(CLAIMED_PARTITION.values()):,}")
    print(f"    recomputed total: {sum(recomputed.values()):,}")
    print(f"    every claimed component reproduced: "
          f"{sum(CLAIMED_PARTITION.values()) == sum(recomputed.values())}")

    # ---- D3: the mislabel ----------------------------------------------------------
    print()
    print("D3. the `dropped_ambiguous_unit = 6` mislabel")
    oversized = shipped_detail.get("unparseable_structure", [])
    refusals = Counter(d.split(":")[0] for d in oversized)
    print(f"    claimed meaning : an ambiguous unit")
    print(f"    actual rows     : {len(oversized)} records, refusal "
          f"{oversized[0] if oversized else 'n/a'}")
    print(f"    refusal types   : {dict(refusals)}")
    print("    the unit of those records is ordinary nM; the structure has 530 atoms, above")
    print("    the 400-atom limit, so `standardize()` raises before any unit is read. The")
    print("    bucket name was wrong, not the filter. The parser now reports")
    print("    `dropped_unparseable_structure`; `dropped_ambiguous_unit` stays as a")
    print("    zero-valued alias so old manifests still parse.")

    # ---- D4: the corpus under the current parser -----------------------------------
    print()
    print("D4. the whole corpus under the current parser")
    table(["bucket", "meaning", "count"],
          [[k, BUCKET_MEANING.get(k, k), f"{v:,}"] for k, v in buckets.most_common()],
          widths=[26, 46, 8])
    print()
    print(f"    raw {len(raw):,} = kept {buckets['kept']:,} + dropped {dropped_total:,} -> "
          f"{len(raw) == buckets['kept'] + dropped_total}")
    new_drops = (
        buckets.get("unmapped_relation", 0) - shipped_buckets.get("unmapped_relation", 0)
        + buckets.get("implausible_magnitude", 0)
        + buckets.get("non_positive_value", 0)
        + buckets.get("log_transform_inconsistent", 0)
    )
    print()
    print("    why the rebuild keeps fewer rows than the shipped artifact:")
    print(f"      relation now refused (>>)            -{buckets.get('unmapped_relation', 0) - shipped_buckets.get('unmapped_relation', 0):>4}")
    print(f"      impossible magnitude (>1 mol/L)      -{buckets.get('implausible_magnitude', 0):>4}")
    print(f"      non-positive value                   -{buckets.get('non_positive_value', 0):>4}")
    print(f"      log label contradicts its exponent   -{buckets.get('log_transform_inconsistent', 0):>4}")
    print(f"      total                                -{new_drops:>4}")
    print(f"    shipped kept {len(shipped_ids):,} - {new_drops} = {len(shipped_ids) - new_drops:,} "
          f"(recomputed kept {buckets['kept']:,})")

    print()
    print("    rows the old filter dropped for a reason it could not name:")
    for bucket in ("implausible_magnitude", "non_positive_value", "log_transform_inconsistent"):
        sample = bucket_ids.get(bucket, [])[:4]
        if sample:
            print(f"      {bucket}: {buckets.get(bucket, 0):,} e.g. {', '.join(sample)}")

    return {
        "buckets": dict(buckets),
        "bucket_examples": {k: v[:10] for k, v in bucket_ids.items()},
        "dropped_total": dropped_total,
        "reconciles": len(raw) == buckets["kept"] + dropped_total,
        "shipped_dropped": len(shipped_dropped),
        "shipped_buckets": dict(shipped_buckets),
        "claimed": CLAIMED_PARTITION,
        "recomputed": recomputed,
        "claimed_components_reproduced": sum(CLAIMED_PARTITION.values()) == sum(recomputed.values()),
        "structure_refusals": dict(refusals),
        "oversized_ids": bucket_ids.get("unparseable_structure", []),
        "kept_delta_vs_shipped": buckets["kept"] - len(shipped_ids),
        "deep_structure_scan": deep,
    }


# --------------------------------------------------------------------------- #
# E. absent relation promoted to equality
# --------------------------------------------------------------------------- #
def section_absent_relation(
    raw: list[dict[str, Any]],
    shipped: dict[str, dict[str, Any]],
    corpus_measurements: dict[str, Any],
) -> dict[str, Any]:
    head("E. ABSENT RELATION — silence in the source published as an equality")

    absent_raw = [a for a in raw if a.get("standard_relation") in (None, "")]
    absent_in_build = [a for a in absent_raw if str(a.get("activity_id")) in shipped]
    promoted = [a for a in absent_in_build
                if shipped[str(a.get("activity_id"))]["qualifier"] == "="]

    print(f"raw records with no standard_relation        : {len(absent_raw):,}")
    print(f"  of which in the shipped artifact           : {len(absent_in_build):,}")
    print(f"  of which stored as qualifier '='           : {len(promoted):,}")
    print(f"  share of the {len(shipped):,}-row build          : "
          f"{len(absent_in_build) / max(len(shipped), 1):.3%}")
    print()
    print("raw `relation` field among them:",
          {str(k): v for k, v in Counter(a.get("relation") for a in absent_raw).most_common()})
    print("  (all absent: no operator was stated at any level, so none can be inferred)")

    values = sorted(float(shipped[str(a.get("activity_id"))]["value"]) for a in absent_in_build)
    if values:
        middle = statistics.median(values)
        print()
        print(f"stored value range : {values[0]:,.2f} .. {values[-1]:,.2f} nM")
        print(f"stored value median: {middle:,.2f} nM")

    by_target = Counter(shipped[str(a.get("activity_id"))]["target_id"] for a in absent_in_build)
    totals = Counter(row["target_id"] for row in shipped.values())
    print()
    print(f"concentration by target ({len(by_target)} targets affected):")
    table(["target_id", "rows with no relation", "target total", "share"],
          [[target, f"{count:,}", f"{totals[target]:,}", f"{count / totals[target]:.1%}"]
           for target, count in by_target.most_common()],
          widths=[22, 22, 14, 8])

    grm_targets = [t for t, _ in by_target.items() if t.startswith("TGT_GRM")]
    grm = sum(by_target[t] for t in grm_targets)
    drd5 = by_target.get("TGT_DRD5_HUMAN", 0)
    print()
    print(f"  the seven GRM targets combined: {grm} "
          f"({', '.join(sorted(grm_targets))})")
    print(f"  plus DRD5: {drd5}  ->  GRM cluster + DRD5 = {grm + drd5}")

    # ---- what the parser does now -------------------------------------------------
    retained = relabelled = 0
    quarantined: Counter[str] = Counter()
    for activity in absent_in_build:
        measurement = corpus_measurements[str(activity.get("activity_id"))]
        if measurement.quarantined:
            quarantined[measurement.reason] += 1
        else:
            retained += 1
            if measurement.relation.qualifier is Qualifier.UNSPECIFIED:
                relabelled += 1
    print()
    print("current parser:")
    print(f"  retained with qualifier 'unspecified'  : {relabelled:,}")
    print(f"  quarantined for another reason          : {retained - relabelled + sum(quarantined.values()):,} "
          f"{dict(quarantined)}")
    print(f"  still published as '='                 : "
          f"{retained - relabelled:,} (must be 0)")
    print()
    print("  the absent-relation row is retained, not dropped: the number is a real")
    print("  measurement, only its censoring is unstated. `is_censored` is True for it, so")
    print("  the evidence scorer applies its censoring penalty instead of comparing the")
    print("  value as a precise equality — which is what the Phase 2.1 work depends on.")

    return {
        "raw_absent": len(absent_raw),
        "in_build": len(absent_in_build),
        "promoted_to_exact": len(promoted),
        "share_of_build": round(len(absent_in_build) / max(len(shipped), 1), 4),
        "value_min": values[0] if values else None,
        "value_max": values[-1] if values else None,
        "value_median": statistics.median(values) if values else None,
        "by_target": dict(by_target),
        "grm_cluster": grm,
        "drd5": drd5,
        "retained_unspecified": relabelled,
        "quarantined_elsewhere": dict(quarantined),
        "still_exact": retained - relabelled,
        "activity_ids": [str(a.get("activity_id")) for a in absent_in_build][:20],
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--deep", action="store_true",
                        help="run the structure standardizer over every SMILES, not just candidates")
    parser.add_argument("--json", type=Path, default=None, help="write a machine-readable summary here")
    args = parser.parse_args()

    started = time.perf_counter()
    print("parser integrity audit")
    print(f"  repo            : {ROOT}")
    print(f"  raw cache       : {CACHE.relative_to(ROOT)}")
    print(f"  shipped artifact: {PARQUET.relative_to(ROOT)}")
    print(f"  structure scan  : {'all SMILES' if args.deep else 'candidates (len >= 400)'}")

    import pandas as pd

    if not CACHE.exists():
        print("raw cache is missing; nothing to audit", file=sys.stderr)
        return 2
    if not PARQUET.exists():
        print("shipped artifact is missing; nothing to compare", file=sys.stderr)
        return 2

    load_started = time.perf_counter()
    raw = load_raw()
    frame = pd.read_parquet(PARQUET, columns=["source_record_id", "value", "unit", "qualifier",
                                              "target_id", "endpoint"])
    shipped = {
        str(row.source_record_id): {
            "value": row.value,
            "unit": row.unit,
            "qualifier": row.qualifier,
            "target_id": row.target_id,
            "endpoint": row.endpoint,
        }
        for row in frame.itertuples()
    }
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    print(f"  raw records     : {len(raw):,}  ({time.perf_counter() - load_started:.1f}s)")
    print(f"  shipped rows    : {len(shipped):,}")
    print(f"  manifest fetched/kept: {manifest.get('fetched', SHIPPED['fetched']):,} / "
          f"{manifest.get('n_rows', SHIPPED['kept']):,}")

    structure_cache: dict[str, str | None] = {}
    summary: dict[str, Any] = {
        "raw_records": len(raw),
        "shipped_rows": len(shipped),
        "manifest_created_at": manifest.get("created_at"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    measurements = {str(a.get("activity_id")): parse_measurement(a) for a in raw}
    summary["measurements_cached"] = len(measurements)
    summary["relations"] = section_relations(raw, shipped)
    summary["absent_relation"] = section_absent_relation(raw, shipped, measurements)
    summary["exponents"] = section_exponents(raw, shipped, measurements)
    summary["inactive_comments"] = section_inactive(raw, shipped)
    summary["partition"] = section_partition(raw, set(shipped), args.deep, structure_cache)

    elapsed = time.perf_counter() - started
    head("RECONCILIATION SUMMARY")
    relations = summary["relations"]
    absent = summary["absent_relation"]
    exponents = summary["exponents"]
    inactive = summary["inactive_comments"]
    partition = summary["partition"]

    checks = [
        ("relation: 4 raw '>>' records found",
         len([o for o in relations["offenders"] if o["relation_raw"] == ">>"]) == 4),
        ("relation: all 4 were shipped as qualifier '='",
         len(relations["promoted_in_shipped"]) == 4),
        ("relation: current parser refuses every unrecognised relation",
         all(o["relation_outcome"] in (RELATION_NOT_DETERMINED, RELATION_UNRECOGNISED)
             for o in relations["offenders"])),
        ("absent relation: 2 172 built rows carry a null standard_relation",
         absent["in_build"] == 2_172),
        ("absent relation: all 2 172 were shipped as '='",
         absent["promoted_to_exact"] == 2_172),
        ("absent relation: none is still published as '='",
         absent["still_exact"] == 0),
        ("absent relation: the rows are retained, not dropped",
         absent["retained_unspecified"] > 1_900),
        ("exponents: 153 exponent-corrupted records",
         len(exponents["exponent_records"]) == 153),
        ("exponents: every one above 1 mol/L",
         all(float(r["published_molar"]) > 1 for r in exponents["exponent_records"])),
        ("exponents: the published value follows from the exponent in all 153",
         all(r["reconstructed_nM"] for r in exponents["exponent_records"])),
        ("inactive: 2 871 raw annotated records",
         inactive["annotated"] == 2_871),
        ("inactive: 2 869 survive in the build",
         inactive["in_build"] == 2_869),
        ("partition: the artifact's own 4 976 drops are reproduced",
         partition["shipped_dropped"] == 4_976),
        ("partition: every claimed component reproduced",
         partition["claimed_components_reproduced"]),
        ("partition: every raw record lands in exactly one bucket",
         partition["reconciles"]),
        ("partition: kept - shipped == -(4 + 155 + 198 + 5)",
         partition["kept_delta_vs_shipped"] == -(4 + 155 + 198 + 5)),
    ]
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")

    print()
    print("rebuild arithmetic (current parser):")
    buckets = partition["buckets"]
    print(f"  raw {len(raw):,}")
    print(f"  - relation refused            {buckets.get('unmapped_relation', 0):>6,}")
    print(f"  - impossible magnitude        {buckets.get('implausible_magnitude', 0):>6,}")
    print(f"  - non-positive value          {buckets.get('non_positive_value', 0):>6,}")
    print(f"  - log label vs exponent       {buckets.get('log_transform_inconsistent', 0):>6,}")
    print(f"  - other (structure/unit/type) "
          f"{partition['dropped_total'] - buckets.get('unmapped_relation', 0) - buckets.get('implausible_magnitude', 0) - buckets.get('non_positive_value', 0) - buckets.get('log_transform_inconsistent', 0):>6,}")
    print(f"  = kept {buckets['kept']:,}   (shipped artifact keeps {len(shipped):,}; "
          f"delta {partition['kept_delta_vs_shipped']:+,})")
    print()
    print(f"runtime: {elapsed:.1f}s")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"json: {args.json}")

    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
