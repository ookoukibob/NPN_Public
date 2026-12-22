"""Atomic evidence and measurement-label materialization from the frozen ChEMBL snapshot.

What this module does
---------------------
Reads the frozen snapshot, assigns every source activity exactly one disposition, and materializes:

  * quantitative observations with a potency transformation where the measurement supports one
  * qualitative source assertions (a categorical outcome with no number)
  * comment annotations (a separate, typed layer)
  * interval evidence for censored measurements
  * atomic measurement labels - one per eligible source measurement, never aggregated
  * a label -> evidence link table
  * the disposition ledger and the accounting that proves it partitions the snapshot

What it deliberately does NOT do
--------------------------------
No cross-experiment aggregation, no medians, no consensus, no binary activity classification, no
model training. A label here is a transformed representation of ONE source measurement.

The single most important invariant is the disposition partition: every one of the 548,827 snapshot
activities appears exactly once. A build that cannot demonstrate that is rejected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import pandas as pd

# ---------------------------------------------------------------------------
# Policy versions. Bumping any of these invalidates previously emitted labels.
# ---------------------------------------------------------------------------

DISPOSITION_POLICY_VERSION = "disp-1.0.0"
LABEL_POLICY_VERSION = "atomic-label-1.0.0"
ANNOTATION_POLICY_VERSION = "annotation-1.0.0"

MOLAR_ENDPOINTS = ("Ki", "Kd", "IC50", "EC50")

Disposition = Literal[
    "quantitative_observation",
    "qualitative_source_assertion",
    "annotation_only",
    "rejected",
    "unresolved",
    # A usable numeric measurement that cannot be attached to a compound identity because the
    # source record carries no canonical SMILES. Distinct from `rejected` (the parser accepted it)
    # and from `quantitative_observation` (no observation row can be built for it).
    "no_compound_identity",
    # A usable numeric measurement WITH a valid, parseable structure that the project's
    # MAX_ATOMS policy refuses. This is a *policy* exclusion, not missing source data, and must not
    # be described as a missing compound identity. 11 records in the current snapshot.
    "structure_outside_size_policy",
]



def _compound_is_standardizable(activity: dict) -> bool:
    """Whether the record's structure survives standardisation.

    Checked here so a disposition states what the pipeline can actually do with a record, rather
    than what its parser accepted. Cached by SMILES because many activities share a compound.
    """
    smi = activity.get("canonical_smiles")
    if not smi:
        return False
    if smi in _STANDARDIZABLE_CACHE:
        return _STANDARDIZABLE_CACHE[smi]
    try:
        from np_core.chem.standardize import standardize

        standardize(smi, compute_tautomer=False)
        _STANDARDIZABLE_CACHE[smi] = True
    except Exception:
        _STANDARDIZABLE_CACHE[smi] = False
    return _STANDARDIZABLE_CACHE[smi]


_STANDARDIZABLE_CACHE: dict[str, bool] = {}



def _standardization_failure_reason(activity: dict) -> str:
    """Why standardisation refused this structure, without over-claiming the cause.

    The previous code caught `Exception` and reported every failure as a size-limit overflow. A
    parse error, a sanitization failure and a policy refusal are different findings and must not be
    narrated identically.
    """
    smi = activity.get("canonical_smiles")
    if not smi:
        return "no canonical_smiles"
    try:
        from rdkit import Chem
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return "smiles_unparseable_by_rdkit"
        atoms = mol.GetNumAtoms()
        from np_core.chem.standardize import MAX_ATOMS

        if atoms > MAX_ATOMS:
            return f"size_policy: {atoms} atoms exceeds MAX_ATOMS={MAX_ATOMS}"
        # Parseable and within the limit, yet standardisation refused it.
        return "standardization_failed"
    except Exception as exc:  # noqa: BLE001
        return f"structure_check_error: {type(exc).__name__}"


#: Comment strings that DECLARE an outcome. Matched against the whole normalised comment so that a
#: comment is classified only if it consists of an outcome statement, not if it merely contains the
#: word. This is the distinction that a previous phase got wrong when a substring scan on prose
#: turned "non-competitive" into an inactivity claim.
_OUTCOME_ASSERTION_RE = None


def comment_asserts_outcome(comment: str) -> bool:
    """Whether a free-text comment states a categorical outcome.

    Returns True only for an explicit outcome statement such as "Active", "inactive",
    "Partial agonist", "No inhibition". A descriptive comment returns False even if it contains one
    of the words inside a longer phrase, because the phrase may be about something else.

    Note carefully: `is_negative_eligible` is NOT consulted here. A comment asserting "Partial
    agonist" declares an outcome and belongs in qualitative evidence, while remaining ineligible as
    a supervised negative label. Those are different questions.
    """
    global _OUTCOME_ASSERTION_RE
    import re

    if _OUTCOME_ASSERTION_RE is None:
        _OUTCOME_ASSERTION_RE = re.compile(
            r"^(?:"
            r"active|inactive|not active"
            r"|agonist|partial agonist|inverse agonist|full agonist"
            r"|antagonist|partial antagonist|inverse antagonist"
            r"|no inhibition|inhibition|weak|no effect|inactive compound"
            r")\s*[.!]?$",
            re.IGNORECASE,
        )
    text = " ".join(str(comment or "").split())
    if not text:
        return False
    return bool(_OUTCOME_ASSERTION_RE.match(text))


def _norm(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_frame_hash(df: pd.DataFrame, sort_keys: list[str] | None = None) -> str:
    """Content hash of a frame: columns sorted, rows sorted by stable keys, CSV rendered.

    Row order must not affect the result, and parquet writer metadata must not either. Sorting by the
    label/evidence identity makes the hash a statement about content.
    """
    d = df.reindex(sorted(df.columns), axis=1)
    if sort_keys:
        keys = [k for k in sort_keys if k in d.columns]
        if keys:
            d = d.sort_values(keys, kind="mergesort")
    d = d.reset_index(drop=True)
    return _sha(d.to_csv(index=False).encode("utf-8"))


# ---------------------------------------------------------------------------
# Reading the frozen snapshot
# ---------------------------------------------------------------------------

def read_snapshot_pages(pages_dir: Path, standard_types: Iterable[str] = MOLAR_ENDPOINTS) -> list[dict]:
    """Every raw activity in the frozen snapshot, in a deterministic order.

    Returns records sorted by `activity_id` so that the same snapshot always yields the same list
    regardless of filesystem order.
    """
    wanted = set(standard_types)
    out: list[dict] = []
    for path in sorted(pages_dir.glob("chembl_act_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for activity in payload.get("activities") or []:
            if str(activity.get("standard_type")) not in wanted:
                continue
            activity["_page_file"] = path.name
            out.append(activity)
    out.sort(key=lambda a: int(a.get("activity_id") or 0))
    return out


# ---------------------------------------------------------------------------
# Disposition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DispositionRow:
    activity_id: str
    disposition: Disposition
    reason: str


def classify_disposition(activity: dict, parse_status: str) -> DispositionRow:
    """Assign exactly one disposition to a source activity.

    Order matters and encodes the scientific judgement:

    1. A parsed numeric measurement with a usable value is a **quantitative observation**, whatever
       its comment says. The annotation is carried separately and does not unmake the measurement.
    2. A record with a source-declared categorical outcome and no number is a **qualitative source
       assertion**. This is the 66,292-record `Not active` population, and it is NOT a negative
       number.
    3. A record with only descriptive text is **annotation_only** - it asserts nothing about outcome.
    4. A record refused by a named parser gate is **rejected**, with that gate as the reason.
    5. Anything else is **unresolved**. It is counted, listed, and never silently absorbed.
    """
    aid = str(activity.get("activity_id"))
    value = activity.get("standard_value")
    text_value = activity.get("standard_text_value")
    comment = _norm(activity.get("activity_comment"))

    has_number = value not in (None, "") and parse_status.startswith("ok")
    has_smiles = activity.get("canonical_smiles") not in (None, "")

    if has_number and not has_smiles:
        # A real measurement with no compound identity. The parser accepted it, but no observation
        # can be built, so calling it a quantitative observation would overstate what exists.
        return DispositionRow(
            aid, "no_compound_identity", "numeric value but no canonical_smiles"
        )

    if has_number:
        # A numeric record whose structure the standardizer refuses cannot become an observation:
        # the builder joins on a standardised compound key, and these atoms exceed MAX_ATOMS. They
        # are policy-rejected, not broken - the source measurement is intact and the molecule is
        # simply outside the supported size envelope.
        if not _compound_is_standardizable(activity):
            # Two genuinely different situations share this path: an empty structure (handled
            # above) and a structure the size policy refuses. They must not share a disposition.
            reason = _standardization_failure_reason(activity)
            disp: Disposition = (
                "structure_outside_size_policy"
                if reason.startswith("size_policy")
                else "no_compound_identity"
            )
            return DispositionRow(aid, disp, reason)
        return DispositionRow(aid, "quantitative_observation", f"parsed:{parse_status}")

    # A source-declared categorical outcome outranks any parser status: the record states an
    # outcome, and that statement is the finding regardless of why no number exists.
    if text_value not in (None, ""):
        return DispositionRow(aid, "qualitative_source_assertion", "standard_text_value present")

    # A free-text annotation outranks `rejected` too.
    #
    # This branch was previously unreachable: the `parse_status != "ok"` test ran first, and a record
    # with no numeric value ALWAYS parses as `no_value`, so every comment-only record was reported as
    # a parser rejection. 12,651 records with a substantive annotation - including "Not Determined",
    # which states an outcome - were therefore counted as rejections.
    if comment:
        # A comment that declares an outcome is a source assertion even when the structured
        # `standard_text_value` is empty. 292 such rows exist; 55 of them carry no numeric value.
        if comment_asserts_outcome(activity.get("activity_comment")):
            return DispositionRow(
                aid,
                "qualitative_source_assertion",
                "activity_comment states an outcome without a numeric value",
            )
        return DispositionRow(aid, "annotation_only", "comment without an outcome or number")

    if parse_status and parse_status != "ok":
        return DispositionRow(aid, "rejected", parse_status)

    return DispositionRow(aid, "unresolved", "no number, no outcome, no comment, no rejection")


# ---------------------------------------------------------------------------
# Quantitative observations and atomic labels
# ---------------------------------------------------------------------------

RELATION_MEANING = {
    "=": ("exact", True),
    "~": ("approximate", False),
    ">": ("lower_bound", False),
    ">=": ("lower_bound_inclusive", False),
    "<": ("upper_bound", False),
    "<=": ("upper_bound_inclusive", False),
    "unspecified": ("unspecified", False),
}


def potency_from_nm(value_nm: float) -> float | None:
    """pX = 9 - log10(nM). Defined only for a finite positive concentration."""
    import math

    if value_nm is None:
        return None
    v = float(value_nm)
    if not math.isfinite(v) or v <= 0:
        return None
    return 9.0 - math.log10(v)


def build_atomic_labels(
    observations: pd.DataFrame, snapshot_id: str, policy_version: str = LABEL_POLICY_VERSION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One label per eligible *exact* measurement. No aggregation of any kind.

    A label id is derived from (snapshot, activity_id, endpoint, policy) - deliberately excluding
    timestamps and row order, so two builds agree and a policy change produces a new id rather than
    mutating an old one.
    """
    labels: list[dict] = []
    links: list[dict] = []

    # Ellipsis: exact point values only.
    eligible = observations[observations["qualifier"].astype(str) == "="]

    for row in eligible.itertuples(index=False):
        p = potency_from_nm(getattr(row, "value"))
        if p is None:
            continue
        endpoint = str(getattr(row, "endpoint"))
        aid = str(getattr(row, "activity_id"))
        label_id = _sha(
            f"{snapshot_id}|{aid}|{endpoint}|{policy_version}".encode("utf-8")
        )[:32]

        labels.append({
            "label_id": label_id,
            "label_type": "quantitative_potency",
            "activity_id": aid,
            "compound_key": getattr(row, "compound_key"),
            "target_id": getattr(row, "target_id"),
            "endpoint": endpoint,
            "potency_log10_nm": p,
            "potency_unit": f"p{endpoint}",
            "source_value_nm": getattr(row, "value"),
            "source_qualifier": getattr(row, "qualifier"),
            "assay_chembl_id": getattr(row, "assay_chembl_id", None),
            "document_chembl_id": getattr(row, "document_chembl_id", None),
            "assay_type": getattr(row, "assay_type", None),
            "label_policy_version": policy_version,
            "snapshot_id": snapshot_id,
        })
        links.append({
            "label_id": label_id,
            "activity_id": aid,
            "relation": "supports",
        })

    return pd.DataFrame(labels), pd.DataFrame(links)


def build_interval_evidence(observations: pd.DataFrame, snapshot_id: str) -> pd.DataFrame:
    """Censored observations as bounds. Never a point value."""
    censored = observations[~observations["qualifier"].astype(str).isin(["=", "~"])]
    rows = []
    for row in censored.itertuples(index=False):
        q = str(getattr(row, "qualifier"))
        v = getattr(row, "value")
        meaning, _ = RELATION_MEANING.get(q, ("unspecified", False))
        # Potency is 9 - log10(v); the direction inverts.
        if q in (">", ">="):
            pot_lo, pot_hi = None, potency_from_nm(v)
        elif q in ("<", "<="):
            pot_lo, pot_hi = potency_from_nm(v), None
        else:
            pot_lo, pot_hi = None, None
        rows.append({
            "activity_id": str(getattr(row, "activity_id")),
            "compound_key": getattr(row, "compound_key"),
            "target_id": getattr(row, "target_id"),
            "endpoint": str(getattr(row, "endpoint")),
            "qualifier": q,
            "relation_meaning": meaning,
            "concentration_nm": v,
            "potency_lower": pot_lo,
            "potency_upper": pot_hi,
            "snapshot_id": snapshot_id,
        })
    return pd.DataFrame(rows)



def build_approximate_evidence(observations: pd.DataFrame, snapshot_id: str) -> pd.DataFrame:
    """Approximate (`~`) measurements, kept as their own disposition.

    A `~` record states a value whose error is unknown. It is:
      * not an exact point - so it must not enter the point-label table
      * not a bound - there is no direction, so it must not enter interval evidence
    Both exclusions are correct, and together they previously left the record in NO output at all.
    It is retained here with its value and a potency marked approximate, so the measurement is
    visible and countable while never being presented as exact.
    """
    import math

    approx = observations[observations["qualifier"].astype(str) == "~"]
    rows = []
    for row in approx.itertuples(index=False):
        v = getattr(row, "value")
        pot = None
        try:
            fv = float(v)
            if math.isfinite(fv) and fv > 0:
                pot = 9.0 - math.log10(fv)
        except (TypeError, ValueError):
            pot = None
        rows.append({
            "activity_id": str(getattr(row, "activity_id")),
            "compound_key": getattr(row, "compound_key"),
            "target_id": getattr(row, "target_id"),
            "endpoint": str(getattr(row, "endpoint")),
            "qualifier": "~",
            "concentration_nm": v,
            "potency_approx": pot,
            "potency_error": "unknown",
            "may_be_used_as_point_label": False,
            "snapshot_id": snapshot_id,
        })
    return pd.DataFrame(rows)

def build_qualitative_assertions(activities: list[dict], snapshot_id: str) -> pd.DataFrame:
    """Source-declared categorical outcomes. Never a fabricated number.

    The 66,292 records carrying `standard_text_value = 'Not active'` belong here. They are preserved
    with their verbatim text, their document and depositor, and an explicit flag recording that they
    are a screen-level outcome and not an independent experimental replicate.
    """
    rows = []
    for activity in activities:
        tv = activity.get("standard_text_value")
        if tv in (None, ""):
            continue
        rows.append({
            "activity_id": str(activity.get("activity_id")),
            "compound_key": activity.get("molecule_chembl_id"),
            "target_id": activity.get("target_chembl_id"),
            "endpoint": activity.get("standard_type"),
            "standard_text_value": tv,
            "text_value": activity.get("text_value"),
            "activity_comment": activity.get("activity_comment"),
            "document_chembl_id": activity.get("document_chembl_id"),
            "assay_chembl_id": activity.get("assay_chembl_id"),
            "src_id": activity.get("src_id"),
            "has_numeric_value": activity.get("standard_value") not in (None, ""),
            "is_screen_level_outcome": True,
            "snapshot_id": snapshot_id,
        })
    return pd.DataFrame(rows)


def build_comment_annotations(activities: list[dict], snapshot_id: str) -> pd.DataFrame:
    """`activity_comment` as its own typed layer, classified but never converted into a measurement."""
    import sys

    rows = []
    for activity in activities:
        c = activity.get("activity_comment")
        if c in (None, ""):
            continue
        rows.append({
            "activity_id": str(activity.get("activity_id")),
            "activity_comment": c,
            "comment_normalised": _norm(c),
            "snapshot_id": snapshot_id,
            "annotation_policy_version": ANNOTATION_POLICY_VERSION,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------

def account_dispositions(
    rows: list[DispositionRow],
    snapshot_total: int,
    source_ids: set[str] | None = None,
) -> dict:
    """Prove the partition: every snapshot activity appears exactly once.

    Returns the counts plus an explicit `partition_holds` flag. A build that fails this must not
    produce labels.
    """
    seen: dict[str, int] = {}
    counts: dict[str, int] = {}
    for r in rows:
        seen[r.activity_id] = seen.get(r.activity_id, 0) + 1
        counts[r.disposition] = counts.get(r.disposition, 0) + 1

    duplicated = [aid for aid, n in seen.items() if n > 1]
    assigned = len(seen)
    total = sum(counts.values())

    # xtra cannot be observed from the ledger alone - it requires the source ID set. The builder
    # supplies it via source_ids; when absent the key is None rather than a silent zero, so a
    # caller cannot mistake "not checked" for "no extras".
    extra = None
    if source_ids is not None:
        extra = len(set(seen) - set(source_ids))

    return {
        "snapshot_total_expected": snapshot_total,
        "extra_in_ledger": extra,
        "activities_assigned": assigned,
        "disposition_rows": total,
        "counts": dict(sorted(counts.items())),
        "duplicated_activity_ids": len(duplicated),
        "duplicated_examples": duplicated[:10],
        "missing_from_ledger": snapshot_total - assigned,
        "partition_holds": (
            assigned == snapshot_total and total == snapshot_total and not duplicated
        ),
    }
