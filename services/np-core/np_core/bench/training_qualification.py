"""Fail-closed qualification for binary-classification training frames.

WHY THIS EXISTS

Phase 3.8.5 measured that `train_boosted` validated nothing: a hand-built four-row frame with a `label`
column reached model fitting, and `build_pairs` returned all six rows of an adversarial fixture as
`label=1` (mutant receptor, ADME assay, censored bound, depositor-asserted inactive, `pKi=0`, and one
legitimate row).

A dataset builder that qualifies its output is necessary and **not sufficient**, because any caller can
construct a DataFrame and hand it to the trainer. The control must sit at the entrypoint.

WHAT THIS MODULE DECIDES, AND WHAT IT DELIBERATELY DOES NOT

It decides whether a frame is **entitled to be trained on**: does it have identifiable provenance, does its
content match that provenance, are the required semantic fields present, and do any rows carry an
unresolved or contradictory annotation.

It does **not** decide what an inactivity annotation means pharmacologically. That is unresolved
(`docs/governance/DATA_SEMANTICS_AND_QUALIFICATION.md` §11). Accordingly this gate does not turn such a row
into a negative label — it marks the label **unresolved** (`pd.NA`), which is neither positive nor negative,
and preserves the source annotation in the frame.

It also does not impose a universal numeric rule. `value > 0` is an arithmetic necessity for a log transform,
not a pharmacological qualification, and is not used here as an eligibility criterion.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Iterable, Mapping

import pandas as pd

__all__ = [
    "TrainingQualificationError",
    "QualificationReport",
    "QUALIFICATION_CONTRACT_VERSION",
    "REQUIRED_SEMANTIC_COLUMNS",
    "qualify_training_frame",
    "ANNOTATION_RESOLVED",
    "ANNOTATION_UNRESOLVED",
]

#: Bumped whenever the required-column set or a rule changes, so a stored report can be interpreted.
QUALIFICATION_CONTRACT_VERSION: Final[str] = "training-qualification-1.0.0"

#: Columns a binary-classification frame must carry for its labels to be explainable.
#:
#: The frame shipped at `data/datasets/cns_chembl_v1.activities.parquet` carries 45 columns and lacks
#: `activity_comment`, `assay_variant_mutation` and `relation_raw`. A frame missing these cannot be
#: qualified, because the gate cannot evaluate the predicate that would exclude a contradicted row.
#: That is the intended failure: the legacy frame is refused until rebuilt, which is correct — a control
#: that only works on frames that already satisfy it is not a control.
REQUIRED_SEMANTIC_COLUMNS: Final[tuple[str, ...]] = (
    "compound_key",
    "target_id",
    "endpoint",
    "value",
    "unit",
    "qualifier",
    "activity_comment",
    # RT-04: these two were optional, so a caller could omit the column and a mutant-receptor or
    # ADME row became a positive label with `rows_excluded == {}`. A predicate that silently
    # disappears when its column is absent is not a predicate.
    "assay_type",
    "assay_variant_mutation",
    "canonical_smiles",
)

#: Annotation values that resolve a row's direction. Anything else is unresolved.
_RESOLVED_ACTIVE: Final[frozenset[str]] = frozenset({"active", "agonist", "potent"})
_RESOLVED_INACTIVE: Final[frozenset[str]] = frozenset({"inactive", "not active"})

#: A row whose annotation resolves to one of these is excluded from binary training entirely: the
#: pharmacological question of whether an inactivity assertion is a usable negative is unresolved, so the
#: row is preserved but not labelled.
ANNOTATION_UNRESOLVED: Final[str] = "unresolved"
ANNOTATION_RESOLVED: Final[str] = "resolved"


class TrainingQualificationError(RuntimeError):
    """Raised when a frame is not entitled to be trained on.

    Carries a structured payload so the caller can log it and CI can assert on the reason, rather than
    matching on a message string.
    """

    def __init__(self, message: str, *, control: str, reason_code: str,
                 detail: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.control = control
        self.reason_code = reason_code
        self.detail = dict(detail or {})

    def as_event(self) -> dict[str, Any]:
        """The structured integrity event this failure produces."""
        return {
            "event": "scientific_integrity_violation",
            "control": self.control,
            "severity": "P0",
            "reason_code": self.reason_code,
            "message": str(self),
            "detail": self.detail,
            "contract_version": QUALIFICATION_CONTRACT_VERSION,
        }


@dataclass
class QualificationReport:
    """What the gate did to a frame. Attached to the run so the decision is auditable."""

    contract_version: str
    provenance: dict[str, Any]
    rows_in: int = 0
    rows_labelled: int = 0
    rows_negative: int = 0
    rows_unresolved: int = 0
    rows_excluded: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "provenance": self.provenance,
            "rows_in": self.rows_in,
            "rows_labelled": self.rows_labelled,
            "rows_negative": self.rows_negative,
            "rows_unresolved": self.rows_unresolved,
            "rows_excluded": dict(self.rows_excluded),
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()



#: Where a dataset manifest lives, relative to the repository root.
_MANIFEST_ROOT: Final[Path] = Path(__file__).resolve().parents[4] / "data" / "datasets"


def _manifest_population(manifest: Mapping[str, Any]) -> int | None:
    """The row count a dataset manifest declares, if it declares one.

    The shipped manifests record it under different keys (`rows`, or a `counts` mapping), so both are
    consulted rather than assuming one. Returning None means the manifest does not state a population,
    which is a gap in the manifest, not a licence to accept any frame.
    """
    for key in ("rows", "n_rows", "row_count"):
        value = manifest.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    counts = manifest.get("counts")
    if isinstance(counts, Mapping):
        for key in ("eligible_rows", "rows", "dataset_rows"):
            value = counts.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def _check_provenance(
    provenance: Mapping[str, Any] | None,
    *,
    frame: pd.DataFrame,
) -> dict[str, Any]:
    """Establish that the frame has identifiable provenance that matches its content.

    A caller cannot assert provenance by passing a dict with a hash in it: the hash is **recomputed** from
    the referenced file and compared. Phase 3.8.5 measured that the previous code copied
    `activity_sha256` from a manifest into results without ever recomputing it.
    """
    if not provenance:
        raise TrainingQualificationError(
            "no provenance was supplied; a frame whose origin cannot be named cannot be trained on",
            control="training_entrypoint",
            reason_code="missing_provenance",
            detail={"rows": int(len(frame))},
        )

    dataset_id = provenance.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise TrainingQualificationError(
            "provenance names no dataset_id",
            control="training_entrypoint",
            reason_code="missing_dataset_id",
            detail={"provenance_keys": sorted(map(str, provenance))},
        )

    recorded = provenance.get("activity_sha256")
    source_path = provenance.get("dataset_path")

    if not isinstance(recorded, str) or not recorded:
        raise TrainingQualificationError(
            f"provenance for {dataset_id!r} records no activity_sha256",
            control="training_entrypoint",
            reason_code="missing_dataset_digest",
            detail={"dataset_id": dataset_id},
        )

    if source_path is None:
        raise TrainingQualificationError(
            f"provenance for {dataset_id!r} names no dataset_path, so its digest cannot be verified",
            control="training_entrypoint",
            reason_code="missing_dataset_path",
            detail={"dataset_id": dataset_id},
        )

    path = Path(str(source_path))
    if not path.exists():
        raise TrainingQualificationError(
            f"the dataset file named by the provenance does not exist: {path}",
            control="training_entrypoint",
            reason_code="dataset_file_absent",
            detail={"dataset_id": dataset_id, "dataset_path": str(path)},
        )

    actual = _sha256_file(path)
    if actual != recorded:
        raise TrainingQualificationError(
            f"the dataset content does not match its recorded digest for {dataset_id!r}: "
            f"recorded {recorded[:16]}…, actual {actual[:16]}…",
            control="training_entrypoint",
            reason_code="dataset_digest_mismatch",
            detail={
                "dataset_id": dataset_id,
                "recorded": recorded,
                "actual": actual,
                "rows_in_frame": int(len(frame)),
            },
        )

    # RT-01 — a digest of a caller-named file proves only that the file the caller pointed at has the
    # digest the caller supplied. It does not prove the frame came from `dataset_id`. The claim must be
    # cross-checked against the manifest that dataset_id owns.
    #
    # A dataset with no manifest is not silently accepted: it is recorded as `unregistered`, which makes
    # the run's provenance explicitly incomplete. This keeps unit fixtures usable without opening a hole,
    # because a caller who wants a *registered* claim must supply a manifest that agrees with the frame.
    manifest_path = _MANIFEST_ROOT / f"{dataset_id}.manifest.json"
    if not manifest_path.exists():
        # The frame must still agree with the population its own provenance declares. An unregistered
        # dataset is not exempt from consistency; it is only exempt from the manifest cross-check.
        declared_rows = provenance.get("rows")
        if isinstance(declared_rows, int) and declared_rows != int(len(frame)):
            raise TrainingQualificationError(
                f"the frame has {len(frame)} rows but its provenance records {declared_rows}",
                control="training_entrypoint",
                reason_code="frame_population_mismatch",
                detail={"dataset_id": dataset_id, "expected": declared_rows,
                        "actual": int(len(frame))},
            )
        return {
            "dataset_id": dataset_id,
            "activity_sha256": recorded,
            "verified_against": str(path),
            "rows": int(len(frame)),
            "registration": "unregistered",
            "note": (
                f"dataset {dataset_id!r} has no manifest at {manifest_path}; the digest was verified "
                f"against the supplied path but the population cannot be cross-checked. This run's "
                f"provenance is incomplete and must not be treated as a registered dataset."
            ),
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingQualificationError(
            f"the manifest for {dataset_id!r} is unreadable: {type(exc).__name__}",
            control="training_entrypoint",
            reason_code="dataset_manifest_unreadable",
            detail={"dataset_id": dataset_id},
        ) from exc

    manifest_digest = manifest.get("activity_sha256")
    if manifest_digest and manifest_digest != recorded:
        raise TrainingQualificationError(
            f"the digest supplied for {dataset_id!r} does not match the digest its manifest records: "
            f"manifest {str(manifest_digest)[:16]}…, supplied {recorded[:16]}…",
            control="training_entrypoint",
            reason_code="manifest_digest_disagreement",
            detail={"dataset_id": dataset_id, "manifest": manifest_digest, "supplied": recorded},
        )

    declared_rows = _manifest_population(manifest)
    if declared_rows is not None and declared_rows != int(len(frame)):
        raise TrainingQualificationError(
            f"the frame has {len(frame)} rows but the manifest for {dataset_id!r} declares a "
            f"population of {declared_rows}",
            control="training_entrypoint",
            reason_code="manifest_population_disagreement",
            detail={"dataset_id": dataset_id, "manifest_rows": declared_rows,
                    "frame_rows": int(len(frame))},
        )

    # The frame itself must correspond to the file it claims to come from.
    expected_rows = provenance.get("rows")
    if isinstance(expected_rows, int) and expected_rows != int(len(frame)):
        raise TrainingQualificationError(
            f"the frame has {len(frame)} rows but its provenance records {expected_rows}",
            control="training_entrypoint",
            reason_code="frame_population_mismatch",
            detail={"dataset_id": dataset_id, "expected": expected_rows,
                    "actual": int(len(frame))},
        )

    return {
        "dataset_id": dataset_id,
        "activity_sha256": recorded,
        "verified_against": str(path),
        "rows": int(len(frame)),
    }


def qualify_training_frame(
    frame: pd.DataFrame,
    *,
    provenance: Mapping[str, Any] | None,
    task: str = "binary_classification",
) -> tuple[pd.DataFrame, QualificationReport]:
    """Return a frame safe to train on, plus the report explaining what was done.

    The returned frame carries a `label` column that is `1` for a row with a resolved positive annotation,
    `pd.NA` for a row whose annotation is unresolved or contradicted, and is absent for rows that cannot
    participate at all.

    Raises `TrainingQualificationError` — never returns a partially-qualified frame silently.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TrainingQualificationError(
            f"expected a DataFrame, got {type(frame).__name__}",
            control="training_entrypoint",
            reason_code="not_a_dataframe",
        )

    report = QualificationReport(
        contract_version=QUALIFICATION_CONTRACT_VERSION,
        provenance=dict(provenance or {}),
        rows_in=int(len(frame)),
    )
    report.provenance = _check_provenance(provenance, frame=frame)

    missing = [c for c in REQUIRED_SEMANTIC_COLUMNS if c not in frame.columns]
    if missing:
        raise TrainingQualificationError(
            "the frame is missing semantic columns required to qualify a label: "
            + ", ".join(missing),
            control="training_entrypoint",
            reason_code="missing_semantic_columns",
            detail={"missing": missing, "present": sorted(map(str, frame.columns))[:50]},
        )

    out = frame.copy()
    excluded: dict[str, int] = {}

    # --- structural exclusions: a row that cannot participate at all ---
    def _exclude(mask: pd.Series, reason: str) -> None:
        nonlocal out
        n = int(mask.sum())
        if n:
            excluded[reason] = excluded.get(reason, 0) + n
            out = out[~mask]

    # A mutant receptor is a different estimand. The column is required (RT-04), so this branch is
    # unconditional: a caller cannot make the exclusion disappear by dropping the column.
    mut = out["assay_variant_mutation"].astype("string").fillna("").str.strip()
    _exclude(mut != "", "mutant_receptor")

    # An ADME / functional assay is not a binding measurement.
    atype = out["assay_type"].astype("string").fillna("").str.strip().str.upper()
    _exclude(atype == "A", "adme_assay")
    _exclude(atype == "F", "functional_assay")

    # A non-molar endpoint cannot become an affinity label.
    endpoint = out["endpoint"].astype("string").fillna("").str.strip().str.lower()
    _exclude(~endpoint.isin(["ki", "kd", "ic50", "ec50"]), "non_molar_endpoint")

    # A unit other than nM would need an explicit conversion this contract does not perform.
    unit = out["unit"].astype("string").fillna("").str.strip()
    _exclude(unit != "nM", "unit_not_supported")

    if out.empty:
        raise TrainingQualificationError(
            "every row was excluded; the resulting population is empty",
            control="training_entrypoint",
            reason_code="empty_after_exclusion",
            detail={"excluded": excluded},
        )

    # --- annotation resolution: the pharmacological question stays open ---
    comment = out["activity_comment"].astype("string").fillna("").str.strip().str.lower()
    resolved_inactive = comment.isin(_RESOLVED_INACTIVE)
    resolved_active = comment.isin(_RESOLVED_ACTIVE)
    unresolved = ~(resolved_inactive | resolved_active)

    # A censored relation is not a point measurement. Preserved, never labelled.
    qualifier = out["qualifier"].astype("string").fillna("").str.strip()
    censored = qualifier != "="

    out["label"] = pd.NA
    out.loc[resolved_active & ~censored, "label"] = 1

    # Rows whose annotation asserts inactivity are kept but NOT given a binary label. Whether such a row
    # is a usable negative is a pharmacological decision this contract does not make.
    out["label_resolution"] = ANNOTATION_UNRESOLVED
    out.loc[resolved_active & ~censored, "label_resolution"] = ANNOTATION_RESOLVED

    # RT-02 — the negative class must be expressible, but only from an explicit source.
    #
    # A constructed negative is a decoy the sampler asserts is not a measurement; that assertion is
    # carried in `is_negative`. A row whose annotation is merely *unresolved* is NOT a negative, because
    # making it one would decide the pharmacological question this contract leaves open.
    if "is_negative" in out.columns:
        asserted = out["is_negative"].fillna(False).astype(bool)
        # A row cannot be both an asserted negative and an annotated positive; that is a contradiction
        # in the caller's own frame, not something to resolve silently.
        conflict = asserted & resolved_active
        if bool(conflict.any()):
            raise TrainingQualificationError(
                f"{int(conflict.sum())} row(s) are marked both `is_negative` and annotated active",
                control="training_entrypoint",
                reason_code="contradictory_negative_assertion",
                detail={"rows": int(conflict.sum())},
            )
        out.loc[asserted & out["label"].isna(), "label"] = 0
        out.loc[asserted & (out["label"] == 0), "label_resolution"] = "asserted_negative"

    report.rows_labelled = int((out["label"] == 1).sum())
    report.rows_negative = int((out["label"] == 0).sum())
    report.rows_unresolved = int(out["label"].isna().sum())
    report.rows_excluded = excluded

    # A frame with no positives cannot produce a classifier. RT-02: the previous version raised here,
    # but the caller ignored the exception path and saved an empty artifact; the raise is kept and the
    # caller is now checked (see `train_boosted`).
    if report.rows_labelled == 0:
        raise TrainingQualificationError(
            "no row carries a resolved positive annotation; a training frame with no positives "
            "cannot produce a classifier",
            control="training_entrypoint",
            reason_code="no_qualified_positives",
            detail={"excluded": excluded, "unresolved": report.rows_unresolved,
                    "negatives": report.rows_negative},
        )

    # RT-03: the index is PRESERVED. Deleting rows and then `reset_index(drop=True)` renumbers the
    # survivors, so a `split.train_idx` computed against the original frame silently points at a
    # different compound — the scaffold-split guarantee is destroyed by the qualification step that
    # was meant to protect it. Keeping the original index means an index always refers to the same row.
    return out, report
