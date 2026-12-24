"""The public release boundary, expressed as a type instead of a list of field names.

Why this module exists
----------------------
Until this module, the boundary was **field-name based with a reporting fallback**:

* `policy.serialize` removed a withheld score from fields whose *names* were on an allow-list
  (`PREDICTION_VALUE_FIELDS`, and anything shaped ``m_<model>_score``), and
* `policy.find_audit_channel_violations` merely *reported* a withheld value found in a field
  nobody had listed.

Both halves are "detect after the fact". Measured on the pre-change code, a diagnostic field
that was not on the list — ``diagnostics={"my_score_v2": 0.4}`` — was published to the client
with the withheld number in it, and the audit helper's report was the only thing that noticed::

    >>> print(serialize(p)["diagnostics"])
    {'my_score_v2': 0.4, 'experimental_ki_nM': 0.4}

That is a blocklist, and a blocklist fails open. The rule this module implements is the
inverse: **a public response is constructed from a declared type**. A field is released only
because a schema below names it and gives it a kind; everything else is *quarantined* —
removed from the response, recorded in the audit sink, and reflected in a stable
non-sensitive status. There is no name pattern, no suffix rule and no value comparison
anywhere on the release path.

The three mechanisms
--------------------
1. **Declared schema** (``PREDICTION_SCHEMA`` and friends). Every public shape is a tuple of
   :class:`Field` objects with an explicit kind. `build_public_prediction` reads only declared
   attributes off the `Prediction`; it never calls `Prediction.to_dict()`, because that method
   is precisely "serialise everything".
2. **Quarantine**. An undeclared field at any depth — root, nested diagnostic object, an
   element of a list of diagnostic objects, or a future extension field — produces a
   :class:`QuarantineRecord`, and the field is absent from the response. The response says
   ``diagnostics_status: "partial"`` so a client can tell "nothing was withheld from the
   optional block" from "part of the optional block was not released".
3. **Two failure modes, never collapsed** (below).

Two failure modes
-----------------
*Case 1 — an optional diagnostic field is unknown.* The field is quarantined, every declared
field is still released, and the response is the normal one with ``diagnostics_status =
"partial"``. One unlisted diagnostic does not invalidate a valid compound answer.

*Case 2 — core semantics are invalid or unverifiable.* A prediction whose target identity,
model provenance, policy provenance or score semantics cannot be verified is **not released as
a valid result at all**. `build_public_prediction` raises :class:`CoreSemanticsError`, and
`policy.serialize` turns that into the existing structured failure record
(``policy.serialize_failure`` → an `abstention` block with ``abstained: true``). No substitute
value is invented and the validation requirement is not weakened.

Typed experimental evidence
---------------------------
A measurement and a prediction are different epistemic objects even at equal numbers, so they
are different *declared kinds*: :data:`MEASUREMENT` versus :data:`PREDICTION_SCORE`. A
:class:`Measurement` is read through `Measurement` and released unconditionally — it is never
withheld for equalling a withheld score, because the release decision is its declared type, not
its value. Prediction slots are withheld by the decision, not by their name looking like a
score.

The audit sink
--------------
Quarantine must not lose evidence. `policy.write_quarantine_record` appends one JSON object per
request to ``data/audit/quarantine-YYYYMMDD.jsonl`` (gitignored), carrying the field path, the
source component, the model id+version, the policy and schema versions, the quarantine reason
and a correlation id. It does **not** carry the raw value: only a digest (``type`` plus, for
strings and containers, ``length``). That restriction is deliberate — the existing sink's
contract is that it holds *withheld numbers* for reviewers, and widening it to arbitrary
adapter payloads would turn it into a second copy of the data the boundary just refused to
publish.

**Access control, stated honestly**: the sink is filesystem-only. No route reads it, no route
parameter names it, the API never discloses its path, and this service has no authentication to
put in front of anything. Reading it is an operator action on the host (or a reviewer with a
copy of the artefact), which is the audience that needs it.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

#: The approved public exception-type allowlist. Imported rather than duplicated so the status
#: projection and the failure records cannot drift apart.
from ..diagnostics import SAFE_PUBLIC_TYPE_NAMES
from ..models.scientific_validity import TARGET_LABEL_CONTAMINATION
from ..models.validity_gate import (
    ScopeVerdict,
    ValidityState,
    verdict_for_family,
    verdict_for_scope,
)

__all__ = [
    "PUBLIC_SCHEMA_VERSION",
    "DIAGNOSTICS_COMPLETE",
    "DIAGNOSTICS_PARTIAL",
    "QUARANTINE_NOT_DECLARED",
    "QUARANTINE_TYPE_MISMATCH",
    "QUARANTINE_AUDIT_ONLY",
    "QUARANTINE_NOT_AN_OBJECT",
    "CORE_SCHEMA_INVALID",
    "CORE_IDENTITY_INVALID",
    "CORE_PROVENANCE_INVALID",
    "CORE_POLICY_INVALID",
    "CORE_SCORE_SEMANTICS_INVALID",
    "SCORE_KINDS",
    "UNCERTAINTY_COMPONENT_NAMES",
    "Measurement",
    "QuarantineRecord",
    "CoreSemanticsError",
    "PublicPrediction",
    "PublicFailureRecord",
    "PublicReportRow",
    "PublicWithheldRow",
    "ReportGroups",
    "QuarantineLedger",
    "Measurement",
    "QuarantineRecord",
    "CoreSemanticsError",
    "correlation_id_for",
    "stacker_feature_names",
    "withheld_feature_names",
    "group_report_rows",
    "build_public_prediction",
    "build_public_failure",
    "build_public_ensemble",
    "build_applicability",
    "build_target_profile",
    "build_profile_body",
    "build_profile_document",
    "build_predict_document",
    "build_mechanism_document",
    "build_error_document",
    "build_model_entry",
    "build_summary_entry",
    "build_provenance_block",
    "quarantine_records",
    "declared_kind",
    "project",
    "project_with_keys",
    "PREDICTION_SCHEMA",
    "DOMAIN_DETAIL_SCHEMA",
    "DIAGNOSTICS_SCHEMA",
    "ABSTENTION_SCHEMA",
]

#: Version of the *public* wire contract. Bumped whenever a declared field changes meaning or a
#: field is added/removed, so an audit record can be read against the schema that produced it.
PUBLIC_SCHEMA_VERSION = "np-public-2026.05"  # 3.6: affinity regression fields declared

DIAGNOSTICS_COMPLETE = "complete"
DIAGNOSTICS_PARTIAL = "partial"

#: Quarantine reasons. Stable strings, so an operator can count them.
QUARANTINE_NOT_DECLARED = "field_not_declared"
QUARANTINE_TYPE_MISMATCH = "declared_kind_mismatch"
QUARANTINE_AUDIT_ONLY = "audit_only_field"
QUARANTINE_NOT_AN_OBJECT = "declared_object_expected"

#: Case-2 failure codes. A caller keying on `failure_kind` alone cannot tell *which* part of the
#: record was unverifiable, so the code travels in the record's `error`.
CORE_SCHEMA_INVALID = "core_schema_invalid"
CORE_IDENTITY_INVALID = "target_identity_invalid"
CORE_PROVENANCE_INVALID = "model_provenance_invalid"
CORE_POLICY_INVALID = "policy_provenance_invalid"
CORE_SCORE_SEMANTICS_INVALID = "score_semantics_invalid"

#: The score kinds `Prediction.score_kind` declares. A score labelled with anything else cannot
#: be interpreted, which is a Case-2 failure rather than a cosmetic problem: `score_kind` is what
#: tells a reader whether 0.9 is a probability or a z-score.
SCORE_KINDS = ("probability", "regression", "rank", "z_score", "p_value", "raw")

#: The uncertainty mechanisms `Prediction.uncertainty_components` may carry. Declared, so a new
#: mechanism name fails closed (quarantined + audited) instead of being released by default.
UNCERTAINTY_COMPONENT_NAMES = frozenset({"isotonic_residual_sd", "label_count_adequacy"})


# ---------------------------------------------------------------------------
# The declared kinds
# ---------------------------------------------------------------------------

STR = "str"
INT = "int"
FLOAT = "float"
BOOL = "bool"
STR_LIST = "str_list"
INT_LIST = "int_list"
FLOAT_LIST = "float_list"
#: Adapter free-form explanation text. Strict strings, and withheld with the record it describes
#: because an explanation can embed a score (`f"z was {score}"`).
DIAGNOSTIC_TEXT = "diagnostic_text"
#: A single free-form adapter explanation. Withheld with the record, because an explanation can
#: embed a score (`f"z was {score}"`).
DIAGNOSTIC_TEXT_SCALAR = "diagnostic_text_scalar"
#: A measured quantity. Released unconditionally: never withheld for equalling a score.
MEASUREMENT = "measurement"

#: Fields whose value is populated by the **serving layer from the evidence store**, not by a
#: model adapter — and which may therefore still be published for a withheld prediction.
#:
#: F1 decision, requirement 3: "provenance must be trusted internal metadata, not an arbitrary
#: field declaration by an adapter or API caller." A `Field(..., MEASUREMENT)` declaration is
#: *not* enough to make a value publishable, because the declaration lives in this module but the
#: **value** comes from the adapter's free-form `diagnostics` / `domain_detail`. Provenance is
#: therefore recorded here, in code the adapter cannot reach, keyed by the final path segment.
#:
#: It is empty today: no prediction-bearing response publishes an evidence-store measurement,
#: because experimental evidence is served from `EvidenceRecord` in `/api/profile` and never
#: travels inside a `Prediction`. The set exists so that when such a field is added, it must be
#: registered deliberately — the default for any unregistered measurement is "adapter-derived,
#: therefore withheld with its record".
EVIDENCE_PROVENANCE_FIELDS: frozenset[str] = frozenset()
#: A model output. Withheld (``None``, slot retained) when the policy abstained on a value.
PREDICTION_SCORE = "prediction_score"
#: A quantity algebraically invertible to the withheld score (`evalue`, `p_value`, …). Not
#: published at all when the policy withheld; a ``*_withheld_by_policy`` flag preserves the fact
#: that the adapter computed one.
DERIVED_FROM_SCORE = "derived_from_score"
#: Recorded for the audit trail and never released, whatever it holds.
AUDIT_ONLY = "audit_only"
NESTED = "nested"
LIST_OF = "list_of"
MAP_SCALAR = "map_scalar"
MAP_NESTED = "map_nested"


@dataclass(frozen=True)
class Field:
    """One declared field of a public shape."""

    name: str
    kind: str
    #: For :data:`NESTED` and :data:`LIST_OF`: the declared shape of the value / of each element.
    nested: "tuple[Field, ...] | None" = None
    #: For :data:`MAP_SCALAR` / :data:`MAP_NESTED`: the declared key vocabulary. A key outside it
    #: is quarantined, so a map is never a hole through the schema.
    keys: "frozenset[str] | None" = None
    #: For :data:`MAP_SCALAR`: the declared kind of each value.
    value_kind: str | None = None
    #: True for the fields whose absence or mis-typing invalidates the whole record (Case 2).
    core: bool = False


Schema = tuple[Field, ...]


def declared_kind(schema: Schema, name: str) -> str | None:
    """The declared kind of `name` in `schema`, or ``None`` when it is not declared."""
    for spec in schema:
        if spec.name == name:
            return spec.kind
    return None


# ---------------------------------------------------------------------------
# Nested declared shapes
# ---------------------------------------------------------------------------

SIGNALS_SCHEMA: Schema = (
    Field("max_similarity", MEASUREMENT),
    Field("mean_similarity_topk", MEASUREMENT),
    Field("n_ligands_compared", INT),
    Field("scaffold_novel", BOOL),
    Field("descriptor_z", FLOAT),
    Field("descriptor_axis", STR),
    Field("n_positives", INT),
    Field("n_negatives", INT),
    Field("missing_signals", STR_LIST),
)

THRESHOLDS_SCHEMA: Schema = (
    Field("max_similarity_low", FLOAT),
    Field("max_similarity_high", FLOAT),
    Field("descriptor_z_high", FLOAT),
    Field("descriptor_z_low", FLOAT),
    Field("min_positives_for_reliable", INT),
    Field("scaffold_novel_is_out", BOOL),
    Field("source", STR),
    Field("validation_status", STR),
    Field("validation_protocol", STR),
    Field("validated_population", STR),
)

#: A withheld-metric marker. The *metric* is not a prediction, so the value is released; the
#: status/reason are what make the marker readable without publishing it as evidence.
METRIC_MARKER_SCHEMA: Schema = (
    Field("value", FLOAT),
    Field("status", STR),
    Field("reason", STR),
)

#: The served validation metrics of a fitted artifact, declared field by field.
#:
#: Keys are explicit rather than a prefix rule: the artifact's `metrics` dict is an extension
#: point, and a metric added there must be added here deliberately. `tests` asserts the declared
#: set covers what the shipped artifact actually serves, so the omission is loud, not silent.
VALIDATION_METRICS_SCHEMA: Schema = (
    Field("ece_raw", MEASUREMENT),
    Field("ece_calibrated", FLOAT),
    Field("roc_auc_raw", MEASUREMENT),
    Field("roc_auc_calibrated", FLOAT),
    Field("brier_calibrated", FLOAT),
    Field("calibration_residual_sd", MEASUREMENT),
    Field("calibration_residual_n", INT),
    Field("calibration_residual_partition", STR),
    Field("n_valid", INT),
    Field("ece_calibrated_withheld", NESTED, nested=METRIC_MARKER_SCHEMA),
    Field("roc_auc_calibrated_withheld", NESTED, nested=METRIC_MARKER_SCHEMA),
    Field("brier_calibrated_withheld", NESTED, nested=METRIC_MARKER_SCHEMA),
)

CALIBRATION_SCHEMA: Schema = (
    Field("calibrator_fitted", BOOL),
    Field("calibration_event", STR),
    Field("calibration_partition", STR),
    Field("calibration_validation_status", STR),
    Field("calibration_dataset_id", STR),
    Field("calibration_method", STR),
)

#: `domain_detail` — the per-prediction provenance block. Declared, so a model that adds a key
#: without adding it here has that key quarantined rather than published.
#: Coverage report for a conformal prediction interval. Declared so an interval cannot reach a
#: client without the measured coverage that justifies it.
INTERVAL_COVERAGE_SCHEMA: Schema = (
    Field("nominal_coverage", MEASUREMENT),
    Field("observed_test_coverage", MEASUREMENT),
    Field("calibration_n", INT),
    Field("units", STR),
    Field("available", BOOL),
    Field("unavailable_reason", DIAGNOSTIC_TEXT_SCALAR),
    # Which split the coverage belongs to, and its denominator. Both are declared so a reader can
    # verify that the interval and the coverage describe the same experiment - the exact ambiguity
    # that let a structure-disjoint interval be published beside a scaffold-disjoint coverage.
    Field("serving_split", STR),
    Field("test_n", INT),
)

DOMAIN_DETAIL_SCHEMA: Schema = (
    # Identity of the domain judgement.
    Field("tier", STR),
    Field("in_domain", BOOL),
    # Free-form explanation: adapter-derived, withheld with the record it describes.
    Field("reasons", DIAGNOSTIC_TEXT),
    Field("triggered_by", DIAGNOSTIC_TEXT),
    Field("validation_status", STR),
    Field("interpretation", DIAGNOSTIC_TEXT_SCALAR),
    Field("signals", NESTED, nested=SIGNALS_SCHEMA),
    Field("thresholds", NESTED, nested=THRESHOLDS_SCHEMA),
    # Training-scope facts.
    Field("n_positives", INT),
    Field("n_negatives", INT),
    Field("calibrated", BOOL),
    Field("validation_metrics", NESTED, nested=VALIDATION_METRICS_SCHEMA),
    Field("calibration", NESTED, nested=CALIBRATION_SCHEMA),
    # Measurements. Released unconditionally; a Tanimoto or a ligand count that happens to equal
    # the withheld score is still a measurement.
    Field("max_similarity", MEASUREMENT),
    Field("mean_similarity", MEASUREMENT),
    Field("n_neighbours_used", INT),
    Field("n_ligands", INT),
    # --- affinity regression (Phase 3.6) ------------------------------------------------
    # An interval is only released when its coverage was MEASURED on a held-out fold, so the two
    # travel together: a width with no coverage figure would read as a guarantee nobody checked.
    Field("endpoint", STR),
    Field("units", STR),
    Field("prediction_interval", FLOAT_LIST),
    Field("feature_set_version", STR),
    Field("coverage", NESTED, nested=INTERVAL_COVERAGE_SCHEMA),
    Field("null_mu", MEASUREMENT),
    Field("null_beta", MEASUREMENT),
    Field("in_domain_threshold", MEASUREMENT),
    Field("in_domain_threshold_source", STR),
    Field("evalue_definition", STR),
    # Invertible to the score (see `policy.DERIVED_SCORE_FIELDS`; the two sets are asserted to
    # agree, so a name added to one without the other fails a test instead of being released).
    Field("evalue", DERIVED_FROM_SCORE),
    Field("score_z", DERIVED_FROM_SCORE),
    Field("raw_score_z", DERIVED_FROM_SCORE),
    Field("p_value", DERIVED_FROM_SCORE),
    # Model output written into a named slot.
    Field("model_score", PREDICTION_SCORE),
    # State channels for Case 2 and for a coverage gap.
    Field("reason", STR),
    Field("scientific_validity_issue", STR),
    Field("execution_error", STR),
    Field("invalid_input", STR),
    Field("model_incompatible", STR),
    # Audit-only: a composite the adapter keeps for inspection. Never released.
    Field("withheld_composite_uncertainty", AUDIT_ONLY),
)

#: One cross-validation fold. Declared as a shape (not a free dict) so its `score` slot is
#: withheld and its `auc` — a measurement — survives, even inside a list.
PER_FOLD_SCHEMA: Schema = (
    Field("fold", STR),
    Field("auc", MEASUREMENT),
    Field("n_test", INT),
    Field("score", PREDICTION_SCORE),
)

NEAREST_SCHEMA: Schema = (
    Field("sim", MEASUREMENT),
    Field("ligand_id", STR),
    Field("activity_nM", MEASUREMENT),
)

#: `diagnostics` — the optional, per-prediction diagnostic block. This is where the leak was
#: found: an undeclared key here used to be published verbatim.
#:
#: The measurement names are declared as :data:`MEASUREMENT`, which is what keeps them distinct
#: from a prediction slot *by type*: an adapter that records an experimental Ki of 0.4 next to a
#: withheld probability of 0.4 has its measurement released and its score withheld, and the
#: decision is made from the declared kind, never from the number.
DIAGNOSTICS_SCHEMA: Schema = (
    Field("top_similarities", FLOAT_LIST),
    Field("nearest", NESTED, nested=NEAREST_SCHEMA),
    Field("per_fold", LIST_OF, nested=PER_FOLD_SCHEMA),
    Field("experimental_ki_nM", MEASUREMENT),
    Field("experimental_ic50_nM", MEASUREMENT),
    Field("experimental_kd_nM", MEASUREMENT),
    Field("measured_value", MEASUREMENT),
    Field("reference_affinity", MEASUREMENT),
)

ABSTENTION_DETAIL_SCHEMA: Schema = (
    Field("error", STR),
    Field("error_type", STR),
    Field("detail", STR),
    Field("n_positives", INT),
    Field("min_positives", INT),
    Field("domain_tier", STR),
    Field("domain_validation_status", STR),
    Field("domain_warning", STR),
    Field("scientific_validity_issue", STR),
    Field("domain_rule_validated", BOOL),
    Field("domain_known", BOOL),
    Field("domain_abstention_withheld", BOOL),
)

ABSTENTION_SCHEMA: Schema = (
    Field("abstained", BOOL, core=True),
    Field("reason", STR),
    Field("message", STR),
    Field("rule", STR),
    Field("detail", NESTED, nested=ABSTENTION_DETAIL_SCHEMA),
    Field("policy_version", STR, core=True),
    Field("redacted_numeric_fields", STR_LIST),
)

#: The prediction as released. Every attribute `build_public_prediction` reads is named here.
PREDICTION_SCHEMA: Schema = (
    Field("model_id", STR, core=True),
    Field("model_version", STR, core=True),
    Field("target_id", STR, core=True),
    Field("score", PREDICTION_SCORE, core=True),
    Field("score_kind", STR, core=True),
    Field("available", BOOL, core=True),
    Field("in_domain", BOOL),
    Field("uncertainty", MEASUREMENT),
    Field("uncertainty_kind", STR),
    Field("uncertainty_components", MAP_SCALAR, keys=UNCERTAINTY_COMPONENT_NAMES,
          value_kind=FLOAT),
    Field("uncertainty_note", STR),
    Field("notes", STR),
    Field("domain_detail", NESTED, nested=DOMAIN_DETAIL_SCHEMA),
    Field("diagnostics", NESTED, nested=DIAGNOSTICS_SCHEMA),
    Field("abstention", NESTED, nested=ABSTENTION_SCHEMA, core=True),
    Field("policy_version", STR, core=True),
    Field("value_withheld", BOOL),
)


# ---------------------------------------------------------------------------
# Quarantine records
# ---------------------------------------------------------------------------


def _safe_get(mapping: Any, key: str, default: Any = None) -> Any:
    """`mapping.get(key, default)` that cannot raise. The public projection's only reader."""
    try:
        return mapping.get(key, default)
    except Exception:
        return default


def _count_nulls(node: Any, depth: int = 0) -> int:
    """How many leaf slots in a projected tree are `None`. Used to notice suppression."""
    if depth > 8:
        return 0
    if node is None:
        return 1
    if isinstance(node, Mapping):
        total = 0
        for value in node.values():
            total += _count_nulls(value, depth + 1)
        return total
    if isinstance(node, (list, tuple)):
        return sum(_count_nulls(v, depth + 1) for v in node)
    return 0


def _safe_has(mapping: Any, key: str) -> bool:
    """Membership test that cannot raise. Some Mappings raise from `__contains__`."""
    try:
        return key in mapping
    except Exception:
        return False


def _safe_len(value: Any) -> int | None:
    """`len(value)`, or None. A hostile `__len__` must not fail a response."""
    try:
        return len(value)
    except Exception:
        return None


def _digest(value: Any) -> dict[str, Any]:
    """A non-reversible description of a quarantined value.

    The sink must let a reviewer *find* the offending field without becoming a second copy of
    the payload the boundary refused to publish, so the record says what kind of thing it was
    and how big, never what it was. A salted hash was considered and rejected as unnecessary:
    for a scalar in a known field, a hash of a float is a dictionary attack with one candidate.
    """
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "bool"}
    if isinstance(value, (int, float)):
        return {"type": "float" if isinstance(value, float) else "int"}
    if isinstance(value, str):
        return {"type": "str", "length": len(value)}
    # **F-11 (Phase 3.3.4.1)** — `len()` can raise: a Mapping or sequence supplied by an adapter
    # may implement `__len__` to throw, and this function runs while *building* a response. A digest
    # is a diagnostic; it must never be the reason a request fails.
    if isinstance(value, Mapping):
        return {"type": "mapping", "length": _safe_len(value)}
    if isinstance(value, (list, tuple, set, frozenset)):
        return {"type": "sequence", "length": _safe_len(value)}
    return {"type": type(value).__name__}


@dataclass(frozen=True)
class QuarantineRecord:
    """One field that the schema did not declare, and so refused to release."""

    field_path: str
    source_component: str
    reason: str
    model_id: str | None
    model_version: str | None
    policy_version: str | None
    schema_version: str
    correlation_id: str
    value_digest: dict[str, Any]
    #: Whether this omission makes the record's ``diagnostics_status`` "partial".
    #:
    #: An :data:`AUDIT_ONLY` field is *declared* and deliberately never released, so its
    #: absence is a complete release, not a partial one. Leaving those records as
    #: status-affecting would have made every real prediction "partial" (the shipped boosted
    #: artifact always writes `withheld_composite_uncertainty`) and the status would have
    #: carried no information at all.
    affects_status: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_path": self.field_path,
            "source_component": self.source_component,
            "reason": self.reason,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "policy_version": self.policy_version,
            "schema_version": self.schema_version,
            "correlation_id": self.correlation_id,
            "value_digest": dict(self.value_digest),
            "affects_diagnostics_status": self.affects_status,
            "raw_value_recorded": False,
        }


def correlation_id_for(model_id: Any, model_version: Any, target_id: Any) -> str:
    """A stable, non-sensitive id joining a released record to its quarantine records.

    Deterministic (a hash of public provenance, not a random value) so that serialising the
    same prediction twice yields the same response — an idempotence property the response tree
    is asserted to have — while still being useless for recovering anything.
    """
    material = "|".join(
        [str(model_id), str(model_version), str(target_id), PUBLIC_SCHEMA_VERSION]
    )
    return "pc-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Measurement:
    """A measured quantity, as a type distinct from a prediction.

    Exists so the release path can say "this is a measurement" and act on the *type* rather than
    on the field's name or its number. A measurement is released even when its value equals a
    withheld score; that is the whole distinction the old allow-list could not express.
    """

    name: str
    value: Any
    unit: str | None = None


class CoreSemanticsError(ValueError):
    """A prediction whose core semantics cannot be verified (Case 2).

    Raised before anything is released. `policy.serialize` converts it into the existing
    structured failure record, so an invalid prediction is *refused*, not published with holes.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


class _Projection:
    """State for one record's projection: the release context and the quarantine ledger."""

    def __init__(
        self,
        *,
        withheld: bool,
        model_id: Any,
        model_version: Any,
        target_id: Any,
        policy_version: Any,
        source_component: str = "np_core.api.schemas.build_public_prediction",
    ) -> None:
        self.withheld = withheld
        self.model_id = model_id
        self.model_version = model_version
        self.target_id = target_id
        self.policy_version = policy_version
        self.source_component = source_component
        self.correlation_id = correlation_id_for(model_id, model_version, target_id)
        self.quarantined: list[QuarantineRecord] = []
        self.measurements: list[str] = []
        #: Paths whose value was not released because the prediction was withheld. Distinct
        #: from `quarantined`: nothing was *undeclared* here — the field is declared, but the
        #: adapter's number is not trusted for a record the policy refused.
        self.withheld_measurement_paths: list[str] = []

    def mark_partial(self, path: str) -> None:
        """Record that a declared measurement was not released. Makes the status `partial`."""
        self.withheld_measurement_paths.append(path)

    def quarantine(self, path: str, reason: str, value: Any, *, affects_status: bool = True) -> None:
        self.quarantined.append(
            QuarantineRecord(
                field_path=path,
                source_component=self.source_component,
                reason=reason,
                model_id=None if self.model_id is None else str(self.model_id),
                model_version=None if self.model_version is None else str(self.model_version),
                policy_version=None if self.policy_version is None else str(self.policy_version),
                schema_version=PUBLIC_SCHEMA_VERSION,
                correlation_id=self.correlation_id,
                value_digest=_digest(value),
                affects_status=affects_status,
            )
        )

    @property
    def status(self) -> str:
        return (
            DIAGNOSTICS_PARTIAL
            if self.withheld_measurement_paths
            or any(record.affects_status for record in self.quarantined)
            else DIAGNOSTICS_COMPLETE
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_evidence_sourced(path: str) -> bool:
    """Whether a response path is registered as evidence-sourced (F1 requirement 3).

    **Exact full-path match, not basename.** The Phase 3.3 form compared the final path segment,
    so registering ``diagnostics.affinity`` would also have authorised
    ``domain_detail.nested.affinity`` — a different field in a different container. Provenance
    must be a property of the exact field, so the key is the normalised full path.

    Paths are compared with list indices removed (``per_fold[0].v`` → ``per_fold.v``) so one
    registration covers every element of a declares collection, while still distinguishing
    containers.
    """
    if not EVIDENCE_PROVENANCE_FIELDS:
        return False
    return normalize_path(path) in EVIDENCE_PROVENANCE_FIELDS


def normalize_path(path: str) -> str:
    """Strip list indices from a projection path: ``a[0].b[2].c`` → ``a.b.c``."""
    out = []
    for segment in path.lstrip("$.").split("."):
        out.append(segment.split("[", 1)[0])
    return ".".join(out)


def _number_or_none(value: Any) -> float | None:
    """A finite float, or ``None`` for an absent value; ``NaN``/``inf`` are refused."""
    if value is None:
        return None
    if not _is_number(value):
        raise TypeError("not a number")
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        raise TypeError("not finite")
    return number


def _project_scalar(kind: str, value: Any, path: str, ctx: _Projection) -> tuple[Any, bool]:
    """Project one declared scalar. Returns ``(released_value, ok)``."""
    try:
        if kind == STR:
            if value is not None and not isinstance(value, str):
                raise TypeError
            return value, True
        if kind == INT:
            if value is not None and not isinstance(value, int):
                raise TypeError
            return value, True
        if kind == BOOL:
            if value is not None and not isinstance(value, bool):
                raise TypeError
            return value, True
        if kind in (FLOAT, MEASUREMENT):
            number = _number_or_none(value)
            if kind == MEASUREMENT and number is not None:
                if ctx.withheld and not is_evidence_sourced(path):
                    # **Provenance, not value and not declaration.** A MEASUREMENT field's value
                    # comes from the adapter's `diagnostics` / `domain_detail`, and the adapter is
                    # the component whose output the policy just refused. Publishing it would
                    # re-publish the withheld number: measured `0.8765…` reappearing at
                    # `diagnostics.experimental_ki_nM`, and `z = (max_sim - mu)/beta` recovering
                    # the withheld z-score with 0.0 error from three "measurements".
                    #
                    # Only a field registered in `EVIDENCE_PROVENANCE_FIELDS` — internal code
                    # metadata an adapter cannot set — survives, and only when it does not derive
                    # from a withheld prediction.
                    ctx.mark_partial(path)
                    return None, True
                ctx.measurements.append(path)
            return number, True
        if kind == PREDICTION_SCORE:
            if ctx.withheld:
                # The slot is kept (a reader must see which model/target the record is about)
                # but the value is gone. This is the decision, not a quarantine.
                return None, True
            return _number_or_none(value), True
        if kind == FLOAT_LIST:
            if value is None:
                return None, True
            if not isinstance(value, (list, tuple)):
                raise TypeError
            out = []
            rejected = 0
            for item in value:
                number = _number_or_none(item)
                if number is None:
                    rejected += 1
                else:
                    out.append(number)
            if rejected:
                # A malformed element must not vanish silently: the collection is partial.
                ctx.quarantine(path, "collection_element_not_numeric", rejected,
                               affects_status=True)
            if ctx.withheld and not is_evidence_sourced(path):
                # **A list is not safe because its elements are numbers.** Phase 3.3.3 review:
                # `FLOAT_LIST` followed its own projection path with no withholding, so a
                # withheld sea_lite prediction still published `diagnostics.top_similarities`
                # containing the withheld z-score — and reported `diagnostics_status:
                # "complete"`. Moving a number into a list is not a redaction.
                #
                # Same provenance rule as the scalar case: the collection is adapter-derived
                # unless its *full path* is registered as evidence-sourced.
                ctx.mark_partial(path)
                return None, True
            ctx.measurements.append(path)
            return out, True
        if kind == STR_LIST:
            if value is None:
                return None, True
            if not isinstance(value, (list, tuple)):
                raise TypeError
            out = []
            rejected = 0
            for item in value:
                if isinstance(item, str):
                    out.append(item)
                else:
                    # Never `str(item)`. Coercing a dict produced
                    # `"{'hidden': 0.765432109876}"` — a withheld score published as text.
                    rejected += 1
            if rejected:
                ctx.quarantine(path, "collection_element_not_a_string", rejected,
                               affects_status=True)
            return out, True
        if kind == DIAGNOSTIC_TEXT_SCALAR:
            if value is None:
                return None, True
            if not isinstance(value, str):
                raise TypeError
            if ctx.withheld and not is_evidence_sourced(path):
                ctx.mark_partial(path)
                return None, True
            return value, True
        if kind == DIAGNOSTIC_TEXT:
            if value is None:
                return None, True
            if not isinstance(value, (list, tuple)):
                raise TypeError
            out = []
            rejected = 0
            for item in value:
                if isinstance(item, str):
                    out.append(item)
                else:
                    rejected += 1
            if rejected:
                ctx.quarantine(path, "collection_element_not_a_string", rejected,
                               affects_status=True)
            if ctx.withheld and not is_evidence_sourced(path):
                # Adapter free-form explanation: it can carry a score
                # (`f"z was {score}"`), so it is withheld with the record it describes.
                # Structural identifier lists (`feature_names`, `failed_checks`,
                # `domain_gate_models`) stay on STR_LIST and are unaffected.
                ctx.mark_partial(path)
                return None, True
            return out, True
        if kind == INT_LIST:
            if value is None:
                return None, True
            if not isinstance(value, (list, tuple)):
                raise TypeError
            return [item for item in value if isinstance(item, int) and not isinstance(item, bool)], True
    except TypeError:
        ctx.quarantine(path, QUARANTINE_TYPE_MISMATCH, value)
        return None, False
    ctx.quarantine(path, f"undeclared_kind:{kind}", value)
    return None, False


def project(schema: Schema, raw: Mapping[str, Any], *, path: str, ctx: _Projection) -> dict[str, Any]:
    """Project `raw` onto `schema`: declared fields are released, everything else quarantined.

    Recursive by construction — nested objects, lists of objects and maps are all declared
    shapes, so "quarantine" applies at every depth rather than only at the top level.
    """
    out: dict[str, Any] = {}
    released_names: set[str] = set()
    for spec in schema:
        released_names.add(spec.name)
        child_path = f"{path}.{spec.name}" if path else spec.name
        if spec.name not in raw:
            continue
        value = raw[spec.name]
        if spec.kind == AUDIT_ONLY:
            ctx.quarantine(child_path, QUARANTINE_AUDIT_ONLY, value, affects_status=False)
            continue
        if spec.kind == DERIVED_FROM_SCORE:
            if ctx.withheld:
                # Not published, but not silently vanished: the slot says a value existed.
                out[f"{spec.name}_withheld_by_policy"] = True
                continue
            number, ok = _project_scalar(FLOAT, value, child_path, ctx)
            if ok:
                out[spec.name] = number
            continue
        if spec.kind == NESTED:
            if not isinstance(value, Mapping):
                ctx.quarantine(child_path, QUARANTINE_NOT_AN_OBJECT, value)
                continue
            out[spec.name] = project(spec.nested or (), value, path=child_path, ctx=ctx)
            continue
        if spec.kind == LIST_OF:
            if value is None:
                continue
            if not isinstance(value, (list, tuple)):
                ctx.quarantine(child_path, QUARANTINE_TYPE_MISMATCH, value)
                continue
            items: list[dict[str, Any]] = []
            for index, element in enumerate(value):
                element_path = f"{child_path}[{index}]"
                if not isinstance(element, Mapping):
                    ctx.quarantine(element_path, QUARANTINE_NOT_AN_OBJECT, element)
                    continue
                items.append(project(spec.nested or (), element, path=element_path, ctx=ctx))
            out[spec.name] = items
            continue
        if spec.kind in (MAP_SCALAR, MAP_NESTED):
            if not isinstance(value, Mapping):
                ctx.quarantine(child_path, QUARANTINE_TYPE_MISMATCH, value)
                continue
            declared_keys = spec.keys or frozenset()
            mapped: dict[str, Any] = {}
            for key, item in value.items():
                key_path = f"{child_path}.{key}"
                if key not in declared_keys:
                    ctx.quarantine(key_path, QUARANTINE_NOT_DECLARED, item)
                    continue
                if spec.kind == MAP_NESTED:
                    if not isinstance(item, Mapping):
                        ctx.quarantine(key_path, QUARANTINE_NOT_AN_OBJECT, item)
                        continue
                    mapped[str(key)] = project(
                        spec.nested or (), item, path=key_path, ctx=ctx
                    )
                else:
                    number, ok = _project_scalar(spec.value_kind or FLOAT, item, key_path, ctx)
                    if ok:
                        mapped[str(key)] = number
            if ctx.withheld and not is_evidence_sourced(child_path):
                # A map is a collection like any other. `_project_scalar(FLOAT, …)` has no
                # withholding branch, so `uncertainty_components` published the withheld
                # z-score while reporting `diagnostics_status: "complete"` — the same defect
                # that was closed for `FLOAT_LIST`, one container over.
                ctx.mark_partial(child_path)
                out[spec.name] = {k: None for k in mapped}
                continue
            out[spec.name] = mapped
            continue
        released, ok = _project_scalar(spec.kind, value, child_path, ctx)
        if ok:
            out[spec.name] = released

    for key, value in raw.items():
        if key in released_names:
            continue
        ctx.quarantine(f"{path}.{key}" if path else str(key), QUARANTINE_NOT_DECLARED, value)
    return out


def project_with_keys(
    entry: Mapping[str, Any],
    spec,
    *,
    keys: Iterable[str],
    path: str,
    ctx: _Projection,
    value_schema: Schema | None = None,
    withhold_keys: Iterable[str] = (),
) -> dict[str, Any]:
    """Project a mapping whose key vocabulary is declared at build time (model ids, feature
    names). Only `keys` survive; any other key is quarantined.

    Used where the key set is provenance rather than a constant — the prediction map keyed by
    model id, the stacker's `feature_values`, the domain gate's `per_model`. The vocabulary is
    supplied by the caller from a declared source (the ensemble's own `contributions`), never
    inferred from the key's spelling.

    `withhold_keys` names the entries whose *value* must not be released: the stacker features
    that were built from a withheld score. Those slots are kept with ``None`` so the response
    still shows which input was withheld.
    """
    allowed = set(keys)
    suppressed = set(withhold_keys)
    out: dict[str, Any] = {}
    if not isinstance(entry, Mapping):
        return out
    for key, value in entry.items():
        key_path = f"{path}.{key}"
        if key not in allowed:
            ctx.quarantine(key_path, QUARANTINE_NOT_DECLARED, value)
            continue
        if key in suppressed:
            out[str(key)] = None
            continue
        if value_schema is not None:
            if not isinstance(value, Mapping):
                ctx.quarantine(key_path, QUARANTINE_NOT_AN_OBJECT, value)
                continue
            out[str(key)] = project(value_schema, value, path=key_path, ctx=ctx)
        else:
            number, ok = _project_scalar(FLOAT, value, key_path, ctx)
            if ok:
                out[str(key)] = number
    return out


# ---------------------------------------------------------------------------
# The released prediction
# ---------------------------------------------------------------------------


def _require_str(value: Any, code: str, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CoreSemanticsError(code, f"{what} is absent, empty or not a string")
    return value


@dataclass
class PublicPrediction:
    """One prediction as released to a client — the only shape a route may return.

    Constructed by `build_public_prediction` from declared fields only. `to_dict()` emits the
    wire form; `quarantine` holds the records of what the schema refused, which travel to the
    audit sink and never to the response.
    """

    model_id: str
    model_version: str
    target_id: str
    score: float | None
    score_kind: str | None
    available: bool
    in_domain: bool | None
    uncertainty: float | None
    uncertainty_kind: str | None
    uncertainty_components: dict[str, float]
    uncertainty_note: str | None
    notes: str | None
    domain_detail: dict[str, Any]
    diagnostics: dict[str, Any]
    abstention: dict[str, Any]
    policy_version: str
    value_withheld: bool
    diagnostics_status: str
    correlation_id: str
    measurement_fields: list[str] = field(default_factory=list)
    quarantined_field_count: int = 0
    #: Audit-only. Never serialised: `to_dict` names its fields explicitly.
    quarantine: tuple[QuarantineRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "target_id": self.target_id,
            "score": self.score,
            "score_kind": self.score_kind,
            "available": self.available,
            "in_domain": self.in_domain,
            "uncertainty": self.uncertainty,
            "uncertainty_kind": self.uncertainty_kind,
            "uncertainty_components": dict(self.uncertainty_components),
            "uncertainty_note": self.uncertainty_note,
            "notes": self.notes,
            "domain_detail": self.domain_detail,
            "diagnostics": self.diagnostics,
            "abstention": self.abstention,
            "policy_version": self.policy_version,
            "value_withheld": self.value_withheld,
            "diagnostics_status": self.diagnostics_status,
            "release_boundary": {
                "schema_version": PUBLIC_SCHEMA_VERSION,
                "diagnostics_status": self.diagnostics_status,
                "correlation_id": self.correlation_id,
                "quarantined_field_count": self.quarantined_field_count,
                # The declared measurement fields carried by this record. Names, never values:
                # this is what makes the measurement/prediction distinction visible on the wire.
                "measurement_fields": list(self.measurement_fields),
            },
        }


def build_public_prediction(
    prediction: Any,
    *,
    decision: Any | None = None,
    source_component: str = "np_core.api.schemas.build_public_prediction",
) -> PublicPrediction:
    """Construct the public record for one prediction from the declared schema.

    Reads **attributes**, never `Prediction.to_dict()`: that method is "serialise everything",
    and reusing it here would put the whole unknown-field surface back on the release path one
    call deeper. (It is also the reason this function must live outside `policy.serialize`: the
    policy-consistency suite patches `to_dict` to fail when a withheld prediction is serialised
    directly, and this function must not be the thing that triggers it.)

    Raises :class:`CoreSemanticsError` when the core semantics cannot be verified — the caller
    turns that into a structured failure record rather than releasing a partial answer.
    """
    from ..models.abstention import POLICY_VERSION  # local import: avoids an import cycle

    model_id = _require_str(getattr(prediction, "model_id", None), CORE_PROVENANCE_INVALID,
                            "model_id")
    model_version = _require_str(getattr(prediction, "model_version", None),
                                 CORE_PROVENANCE_INVALID, "model_version")
    target_id = _require_str(getattr(prediction, "target_id", None), CORE_IDENTITY_INVALID,
                             "target_id")

    if decision is None:
        from ..models.policy import decide  # local import: policy imports this module lazily

        decision = decide(prediction)

    raw_score = getattr(prediction, "score", None)
    try:
        score = _number_or_none(raw_score)
    except TypeError:
        raise CoreSemanticsError(
            CORE_SCORE_SEMANTICS_INVALID, "score is not a finite number"
        ) from None
    score_kind = getattr(prediction, "score_kind", None)
    if score is not None and score_kind not in SCORE_KINDS:
        raise CoreSemanticsError(
            CORE_SCORE_SEMANTICS_INVALID,
            f"score_kind {score_kind!r} is not one of {SCORE_KINDS}, so the number cannot be "
            "interpreted",
        )
    available = getattr(prediction, "available", None)
    if not isinstance(available, bool):
        raise CoreSemanticsError(
            CORE_SCHEMA_INVALID, "`available` is not a boolean, so absence cannot be "
            "distinguished from a measured zero"
        )

    decision_dict = decision.to_dict()
    policy_version = decision_dict.get("policy_version")
    _require_str(policy_version, CORE_POLICY_INVALID, "policy_version")
    if decision_dict.get("abstained") and score is not None and decision_dict.get("reason") is None:
        raise CoreSemanticsError(
            CORE_SCORE_SEMANTICS_INVALID,
            "the policy abstained on a value but recorded no reason, so the withholding is "
            "unverifiable",
        )

    withheld = bool(decision_dict.get("abstained")) and score is not None
    ctx = _Projection(
        withheld=withheld,
        model_id=model_id,
        model_version=model_version,
        target_id=target_id,
        policy_version=policy_version,
        source_component=source_component,
    )

    domain_detail_raw = getattr(prediction, "domain_detail", None) or {}
    if not isinstance(domain_detail_raw, Mapping):
        raise CoreSemanticsError(CORE_SCHEMA_INVALID, "domain_detail is not a mapping")
    diagnostics_raw = getattr(prediction, "diagnostics", None) or {}
    if not isinstance(diagnostics_raw, Mapping):
        raise CoreSemanticsError(CORE_SCHEMA_INVALID, "diagnostics is not a mapping")
    components_raw = getattr(prediction, "uncertainty_components", None) or {}
    if not isinstance(components_raw, Mapping):
        raise CoreSemanticsError(CORE_SCHEMA_INVALID, "uncertainty_components is not a mapping")

    abstention = project(ABSTENTION_SCHEMA, decision_dict, path="abstention", ctx=ctx)
    domain_detail = project(DOMAIN_DETAIL_SCHEMA, domain_detail_raw, path="domain_detail",
                            ctx=ctx)
    diagnostics = project(DIAGNOSTICS_SCHEMA, diagnostics_raw, path="diagnostics", ctx=ctx)
    components = project(
        (Field("uncertainty_components", MAP_SCALAR, keys=UNCERTAINTY_COMPONENT_NAMES,
               value_kind=FLOAT),),
        {"uncertainty_components": components_raw},
        path="",
        ctx=ctx,
    )["uncertainty_components"]

    # Root-level extras. `Prediction` is a mutable dataclass, so an adapter can attach
    # `prediction.my_score_v2 = 0.4`; nothing reads such an attribute, but "nothing reads it
    # today" is exactly the assumption the previous boundary made. Enumerating the object's own
    # attributes lets the schema *record* the attempt instead of silently ignoring it.
    declared_root = {spec.name for spec in PREDICTION_SCHEMA}
    for attribute in sorted(vars(prediction)) if hasattr(prediction, "__dict__") else ():
        if attribute in declared_root or attribute.startswith("__"):
            continue
        ctx.quarantine(f"prediction.{attribute}", QUARANTINE_NOT_DECLARED,
                       vars(prediction)[attribute])

    in_domain = getattr(prediction, "in_domain", None)
    if in_domain is not None and not isinstance(in_domain, bool):
        # A non-boolean domain verdict is a declared-kind mismatch: quarantine the value as it
        # was reported (so the audit digest is about the real value), then release None, which
        # means "not determined" rather than "in domain".
        ctx.quarantine("in_domain", QUARANTINE_TYPE_MISMATCH, in_domain)
        in_domain = None

    released_score = None if withheld else score
    released_available = bool(available) and released_score is not None
    released_kind = score_kind if released_score is not None else None

    return PublicPrediction(
        model_id=model_id,
        model_version=model_version,
        target_id=target_id,
        score=released_score,
        score_kind=released_kind,
        available=released_available,
        in_domain=in_domain,
        uncertainty=_project_float_or_none(getattr(prediction, "uncertainty", None)),
        uncertainty_kind=_project_str_or_none(getattr(prediction, "uncertainty_kind", None)),
        uncertainty_components=components or {},
        uncertainty_note=_project_str_or_none(getattr(prediction, "uncertainty_note", None)),
        notes=_project_str_or_none(getattr(prediction, "notes", None)),
        domain_detail=domain_detail,
        diagnostics=diagnostics,
        abstention=abstention,
        policy_version=policy_version,
        value_withheld=withheld,
        diagnostics_status=ctx.status,
        correlation_id=ctx.correlation_id,
        measurement_fields=sorted(set(ctx.measurements)),
        quarantined_field_count=len(ctx.quarantined),
        quarantine=tuple(ctx.quarantined),
    )


def _project_float_or_none(value: Any) -> float | None:
    try:
        return _number_or_none(value)
    except TypeError:
        return None


def _project_str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def quarantine_records(prediction: Any) -> tuple[QuarantineRecord, ...]:
    """The quarantine records for `prediction`, or ``()`` when it cannot be judged.

    A prediction with invalid core semantics has no quarantine ledger to report — it is
    refused (Case 2), and the refusal is the evidence.
    """
    try:
        return build_public_prediction(prediction).quarantine
    except CoreSemanticsError:
        return ()


# ---------------------------------------------------------------------------
# The failure record (Case 2 and adapter crashes)
# ---------------------------------------------------------------------------


@dataclass
class PublicFailureRecord:
    """A model-level failure, as released. Never carries a score or a diagnostic payload."""

    model_id: str
    model_version: str
    target_id: str
    failure_kind: str
    error: str
    error_type: str | None
    abstention: dict[str, Any]
    policy_version: str
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "target_id": self.target_id,
            "available": False,
            "failure_kind": self.failure_kind,
            "error": self.error,
            "error_type": self.error_type,
            "note": self.note,
            "abstention": self.abstention,
            "policy_version": self.policy_version,
            "release_boundary": {
                "schema_version": PUBLIC_SCHEMA_VERSION,
                "diagnostics_status": DIAGNOSTICS_COMPLETE,
                "note": "a failure record carries no prediction, no diagnostics and no score",
            },
        }


def build_public_failure(
    *,
    model_id: Any,
    model_version: Any,
    target_id: Any,
    failure_kind: str,
    error: str,
    error_type: str | None,
    decision: Any,
    note: str | None = None,
) -> PublicFailureRecord:
    """Build the failure record from a policy decision, projected through the declared schema."""
    decision_dict = decision.to_dict()
    policy_version = decision_dict.get("policy_version") or ""
    ctx = _Projection(
        withheld=False,
        model_id=model_id,
        model_version=model_version,
        target_id=target_id,
        policy_version=policy_version,
        source_component="np_core.api.schemas.build_public_failure",
    )
    abstention = project(ABSTENTION_SCHEMA, decision_dict, path="abstention", ctx=ctx)
    return PublicFailureRecord(
        model_id=str(model_id) if model_id is not None else "unknown",
        model_version=str(model_version) if model_version is not None else "unknown",
        target_id=str(target_id) if target_id is not None else "*",
        failure_kind=failure_kind,
        error=str(error),
        error_type=error_type,
        abstention=abstention,
        policy_version=str(policy_version),
        note=note,
    )


# ---------------------------------------------------------------------------
# Declared shapes for the rest of a profile response
# ---------------------------------------------------------------------------
#
# These blocks carry no prediction — they are measurements, provenance or evidence — but a
# response is only as typed as its least typed part, so each is declared. Their key sets are
# reconciled against the source dataclasses by a drift test: if `ExperimentalEvidence` grows a
# field, the test fails and the field must be either declared or deliberately quarantined.

ASSAY_SCHEMA: Schema = (
    Field("technique", STR),
    Field("technique_basis", STR),
    Field("assay_type_raw", STR),
    Field("assay_description", STR),
    # 	arget_organism is the organism declared for the ChEMBL TARGET. It was previously named
    # species here, and renaming the dataclass field without renaming the schema entry meant the
    # redaction layer silently quarantined it: every evidence response came back with
    # diagnostics_status='partial', which is exactly how a declared field quietly stops being served.
    Field("target_organism", STR),
    Field("target_variant", STR),
    Field("target_variant_accession", STR),
    Field("bao_label", STR),
    Field("radiologand", STR),
    Field("temperature_c", MEASUREMENT),
    Field("ph", MEASUREMENT),
)

ATTRIBUTION_SCHEMA: Schema = (
    Field("source", STR),
    Field("source_name", STR),
    Field("record_id", STR),
    Field("record_url", STR),
    Field("retrieved_at", STR),
    Field("source_version", STR),
    Field("license_notice", STR),
    Field("license_url", STR),
    Field("citation", STR),
)

EXPERIMENTAL_SCHEMA: Schema = (
    Field("evidence_id", STR),
    Field("kind", STR),
    Field("compound_id", STR),
    Field("target_id", STR),
    Field("endpoint", STR),
    # A measurement, released whatever it is numerically equal to.
    Field("value", MEASUREMENT),
    Field("unit", STR),
    Field("qualifier", STR),
    Field("mechanism", STR),
    Field("assay", NESTED, nested=ASSAY_SCHEMA),
    Field("attribution", NESTED, nested=ATTRIBUTION_SCHEMA),
    Field("source_action_type", STR),
    Field("target_family", STR),
    Field("assay_modality", STR),
    Field("functional_effect", STR),
    Field("mechanism_scope", STR),
    Field("target_chembl_id", STR),
    Field("target_identity_status", STR),
    Field("target_identity_rule", STR),
    Field("endpoint_raw", STR),
    Field("type_raw", STR),
    Field("activity_comment_raw", STR),
    Field("data_validity_comment_raw", STR),
    Field("assay_description_raw", STR),
    Field("molecule_chembl_id", STR),
    Field("parent_molecule_chembl_id", STR),
    Field("replication_group", STR),
    Field("publication_doi", STR),
    Field("publication_pmid", STR),
    Field("data_validity_comment", STR),
    Field("activity_comment", STR),
    Field("transform_chain", STR_LIST),
    Field("action_type_raw", STR),
    Field("activity_properties_json", STR),
    Field("bao_format", STR),
    Field("canonical_smiles", STR),
    Field("data_validity_description", STR),
    Field("document_journal", STR),
    Field("document_year", STR),
    Field("ligand_efficiency_json", STR),
    Field("modality_raw", STR),
    Field("molecule_pref_name", STR),
    Field("qudt_units", STR),
    Field("standard_flag", STR),
    Field("standard_upper_value", STR),
    Field("target_pref_name", STR),
    Field("target_tax_id", STR),
    Field("toid", STR),
    Field("source_units_raw", STR),
    Field("uo_units", STR),
    Field("upper_value", STR),
    Field("source_value_raw", STR),
    Field("standard_relation_raw", STR),
    Field("relation_source_raw", STR),
    Field("relation_field", STR),
    Field("pchembl_value_raw", STR),
    Field("raw_activity_json", STR),
    # Phase 3.3.9: source fields the evidence record now retains. Declared here so the redaction
    # layer releases them deliberately rather than quarantining them by default — an undeclared key
    # is treated as unsafe to serve, which would have silently hidden the very provenance this
    # phase exists to preserve.
    Field("standard_text_value", STR),
    Field("text_value", STR),
    Field("standard_text_value_normalized", STR),
    Field("text_value_normalized", STR),
    Field("potential_duplicate", INT),
    Field("assay_chembl_id", STR),
    Field("document_chembl_id", STR),
    Field("source_record_id_secondary", STR),
    Field("bao_endpoint", STR),
    Field("bao_label", STR),
    Field("src_id", STR),
    Field("pchembl_value", MEASUREMENT),
)

#: `inputs` is declared with an *empty* key vocabulary: no scoring dimension populates it today,
#: so any future population is quarantined until it is declared here on purpose.
DIMENSION_SCHEMA: Schema = (
    Field("name", STR),
    Field("score", MEASUREMENT),
    Field("rationale", STR),
    Field("inputs", MAP_SCALAR, keys=frozenset(), value_kind=FLOAT),
)

ASSESSMENT_SCHEMA: Schema = (
    Field("compound_id", STR),
    Field("target_id", STR),
    Field("mechanism", STR),
    Field("n_records", INT),
    Field("n_independent", INT),
    Field("dimensions", LIST_OF, nested=DIMENSION_SCHEMA),
    Field("evidence_strength", MEASUREMENT),
    Field("is_probability", BOOL),
    Field("supports", INT),
    Field("contradicts", INT),
    Field("inconclusive", INT),
    Field("abstain", BOOL),
    Field("abstain_reason", STR),
    Field("weights_version", STR),
    Field("notes", STR_LIST),
)

CONFLICT_SCHEMA: Schema = (
    Field("endpoint", STR),
    Field("n", INT),
    Field("fold_range", MEASUREMENT),
    Field("fold_range_is_lower_bound", BOOL),
    Field("note", STR),
    Field("records", LIST_OF, nested=EXPERIMENTAL_SCHEMA),
)

DOMAIN_CHECK_SCHEMA: Schema = (
    Field("name", STR),
    Field("value", MEASUREMENT),
    Field("threshold", MEASUREMENT),
    Field("verdict", STR),
    Field("rationale", STR),
)

#: One model's domain-gate record. Keys are the `_per_model_record` fields of
#: `np_core.models.domain_gate`.
MODEL_GATE_SCHEMA: Schema = (
    Field("tier", STR),
    Field("validation_status", STR),
    Field("eligible", BOOL),
    Field("reported_tier", STR),
    Field("reported_validation_status", STR),
    Field("reported", BOOL),
    Field("thresholds_source", STR),
    Field("duplicate_reports", INT),
)

APPLICABILITY_SCHEMA: Schema = (
    Field("checks", LIST_OF, nested=DOMAIN_CHECK_SCHEMA),
    Field("in_domain", BOOL),
    Field("failed_checks", STR_LIST),
    Field("summary", STR),
    Field("worst_tier", STR),
    Field("validation_status", STR),
    Field("gate_eligible", BOOL),
    Field("assessment_status", STR),
    Field("assessment_status_reason", STR),
)

TRANSFORM_DETAIL_SCHEMA: Schema = (
    Field("removed_fragments", STR_LIST),
    Field("n_fragments", INT),
    Field("fragments", STR_LIST),
    Field("formal_charge", INT),
    Field("undefined_centres", INT),
    Field("atom_indices", INT_LIST),
    Field("differs", BOOL),
)

TRANSFORM_SCHEMA: Schema = (
    Field("step", STR),
    Field("rule", STR),
    Field("fired", BOOL),
    Field("before_smiles", STR),
    Field("after_smiles", STR),
    Field("rationale", STR),
    Field("severity", STR),
    Field("detail", NESTED, nested=TRANSFORM_DETAIL_SCHEMA),
)

COMPOUND_SCHEMA: Schema = (
    Field("compound_id", STR),
    Field("canonical_smiles", STR),
    Field("inchikey", STR),
    Field("molecular_formula", STR),
    Field("molecular_weight", MEASUREMENT),
    Field("formal_charge", INT),
    Field("undefined_stereo_centres", INT),
    Field("input_format", STR),
    Field("standardization_transforms", LIST_OF, nested=TRANSFORM_SCHEMA),
    Field("standardization_warnings", STR_LIST),
)

#: A physicochemical descriptor panel. `score` here is a **bounded descriptor index**, declared
#: as a measurement, not as a prediction: it is never withheld for equalling a model score.
CNS_COMPONENT_SCHEMA: Schema = (
    Field("value", MEASUREMENT),
    Field("score", MEASUREMENT),
    Field("surrogate_for", STR),
    Field("note", STR),
)

CNS_DESCRIPTORS_SCHEMA: Schema = (
    Field("score", MEASUREMENT),
    Field("interpretation", STR),
    Field(
        "components",
        MAP_NESTED,
        keys=frozenset({"clogp", "mw", "tpsa", "hbd", "basic_centre"}),
        nested=CNS_COMPONENT_SCHEMA,
    ),
)

MECHANISM_EVIDENCE_SCHEMA: Schema = (
    Field("source", STR),
    Field("note", STR),
    Field("model_id", STR),
    Field("model_version", STR),
    Field("score", PREDICTION_SCORE),
    Field("score_kind", STR),
    Field("in_domain", BOOL),
    Field("evidence_id", STR),
    Field("endpoint", STR),
    Field("value", MEASUREMENT),
    Field("unit", STR),
    Field("qualifier", STR),
    Field("mechanism", STR),
    Field("source_action_type", STR),
    Field("target_family", STR),
    Field("assay_modality", STR),
    Field("functional_effect", STR),
    Field("mechanism_scope", STR),
    Field("source_record_id", STR),
)

MECHANISM_EDGE_SCHEMA: Schema = (
    Field("edge_id", STR),
    Field("source_node", STR),
    Field("source_kind", STR),
    Field("relation", STR),
    Field("target_node", STR),
    Field("target_kind", STR),
    Field("epistemic_status", STR),
    Field("evidence", NESTED, nested=MECHANISM_EVIDENCE_SCHEMA),
    Field("confidence_statement", STR),
)

MECHANISM_PATH_SCHEMA: Schema = (
    Field("nodes", STR_LIST),
    Field("edges", LIST_OF, nested=MECHANISM_EDGE_SCHEMA),
    Field("weakest_status", STR),
    Field("supports_conclusion", BOOL),
    Field("caveat", STR),
)

#: One adapter-reported identity mismatch. The *values* are adapter-supplied and are published
#: deliberately, so a client can see which model a rejected record claimed to be.
IDENTITY_VIOLATION_SCHEMA: Schema = (
    Field("field", STR),
    Field("reason", STR),
    Field("reported", STR),
    Field("authoritative", STR),
)

#: Every public error code the service may emit. A status entry carrying anything else is
#: dropped rather than published, so an adapter or a future component cannot mint a code.
CODE_VOCABULARY: frozenset[str] = frozenset(
    {
        "adapter_execution_failed",
        "artifact_missing",
        "artifact_load_failed",
        "artifact_incompatible",
        "model_unavailable",
        "serialization_failed",
        "core_semantics_invalid",
        "internal_error",
    }
)

#: Public fields an identity-violation record may carry. `reported` and `authoritative` are
#: adapter-supplied strings and are **not** republished: an adapter can put an absolute path or a
#: 10 MB blob in `reported`, and "it was in model_status" is not a trust signal.
IDENTITY_VIOLATION_PUBLIC_FIELDS = ("field", "reason")

#: The violation reasons the validator can emit. Anything else is an unknown status value.
IDENTITY_VIOLATION_REASONS: frozenset[str] = frozenset(
    {
        "identity_model_id_mismatch",
        "identity_model_version_mismatch",
        "identity_version_unverifiable",
        "identity_target_not_requested",
        "duplicate_model_target_prediction",
        "registration_id_disagrees_with_card",
    }
)

#: Status keys that may appear in a public model-status document. Everything else is dropped —
#: including any key a future internal component adds without declaring it here.
MODEL_STATUS_PUBLIC_KEYS = (
    "loaded",
    "reason",
    "transient",
    "error_code",
    "error_type",
    "artifact",
    "identity_violation_count",
    "identity_violations",
)

#: Longest public status string. A path is not the only risk: an adapter can return a megabyte.
MAX_STATUS_TEXT = 200

#: Bounds for the generic tree projection. Extracted so they are one place, not literals scattered
#: through a recursive function.
MAX_PUBLIC_TREE_DEPTH = 8
MAX_PUBLIC_TREE_ITEMS = 200
#: Integers beyond this are not a count of anything; they are a payload.
MAX_PUBLIC_INT = 10**15
#: Floats beyond this are not a measurement this service produces.
MAX_PUBLIC_FLOAT = 1e15

_GENERIC_REASON = "model unavailable; see operator logs"


def _is_printable(text: str) -> bool:
    """Reject characters that alter how neighbouring text is rendered or read.

    The first version rejected only `ord < 32` and `0x7F`, so a bidi override (U+202E) could
    reverse the display of a public reason, and U+2028 / U+0085 / U+200B published as line breaks
    and zero-width characters. "Printable" has to mean what it says.
    """
    for ch in text:
        code = ord(ch)
        if code < 32 or 0x7F <= code <= 0x9F:
            return False
        # **S2** — a lone surrogate is a valid Python `str` but not encodable as UTF-8, so it
        # passed this check and then raised `UnicodeEncodeError` inside `json.dumps`, turning
        # /api/reliability and /api/datasets into 500s from a well-formed JSON file.
        if 0xD800 <= code <= 0xDFFF:
            return False
        if code in (0x200B, 0x200E, 0x200F, 0x2028, 0x2029, 0x202A, 0x202B, 0x202C, 0x202D,
                    0x202E, 0x2066, 0x2067, 0x2068, 0x2069, 0xFEFF):
            return False
    return True


def _safe_status_text(value: Any, *, code: str | None = None) -> str | None:
    """Shape-validate a public status string. Returns ``None`` when it must not be published.

    The check is on *shape*, not on content patterns: printable, bounded, and free of the two
    characters a filesystem path needs. A value that fails is **omitted** — its text is never
    copied into a public quarantine record, because that would republish exactly what failed.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > MAX_STATUS_TEXT:
        return None
    if "/" in text or "\\" in text:
        return None
    if not _is_printable(text):
        return None
    return text


# ---------------------------------------------------------------------------
# The generic tree projection — second line of defence, never the only one
# ---------------------------------------------------------------------------
#
# Field schemas below decide *what* may be published. This function bounds *shape* for the
# adapter-provided blocks whose exact field set is not fixed (a model card from an artifact, a
# nested calibration report). It is deliberately total: it runs while building a response, so it
# must never raise, never loop forever, and never let an unvalidated key or a non-finite number
# through.

_FELL_BACK = object()


def sanitize_public_text_tree(node: Any, *, depth: int = 0, _seen: set[int] | None = None) -> Any:
    """Recursively bound and path-check every string **and key** in a public structure.

    Rewritten in Phase 3.3.3. The previous version had four defects, each verified by review:

    * keys went through `str(k)` with no validation, so a path could be published *as a key*;
    * `list(node.items())` materialised the whole Mapping before truncating, so the cap did not
      bound memory;
    * `int`/`float` passed through, so `NaN` and `±Infinity` reached the JSON encoder;
    * a Mapping whose `items()` raised escaped as a 500.

    Now: keys must be validated strings, iteration is incremental and capped, numbers must be
    finite and bounded, cycles are detected, and every failure path returns a safe value.
    """
    if depth > MAX_PUBLIC_TREE_DEPTH:
        return None
    if _seen is None:
        _seen = set()

    if isinstance(node, str):
        # Prose gets the prose rule: bounded by the longer scientific bound, printable, free of an
        # *absolute* path. The short status rule applies to status fields, which call it directly.
        return _safe_long_text(node)
    # `bool` before `int`: `isinstance(True, int)` is True.
    if isinstance(node, bool) or node is None:
        return node
    if isinstance(node, int):
        return node if -MAX_PUBLIC_INT <= node <= MAX_PUBLIC_INT else None
    if isinstance(node, float):
        return node if math.isfinite(node) and abs(node) <= MAX_PUBLIC_FLOAT else None

    marker = id(node)
    if marker in _seen:
        return None  # cycle
    if isinstance(node, Mapping) or isinstance(node, (list, tuple)):
        _seen.add(marker)
    try:
        if isinstance(node, Mapping):
            out: dict[str, Any] = {}
            try:
                iterator = iter(node.items())
            except Exception:
                return {}
            for _ in range(MAX_PUBLIC_TREE_ITEMS):
                try:
                    key, value = next(iterator)
                except StopIteration:
                    break
                except Exception:
                    # A Mapping that raises mid-iteration: keep nothing further from it.
                    return out
                safe_key = _safe_status_text(key) if isinstance(key, str) else None
                if safe_key is None:
                    continue
                if safe_key in out:
                    # Two raw keys projected to the same safe key: fail closed rather than
                    # silently dropping one of them.
                    return {}
                projected = sanitize_public_text_tree(value, depth=depth + 1, _seen=_seen)
                out[safe_key] = projected
            return out
        if isinstance(node, (list, tuple)):
            out_list: list[Any] = []
            try:
                iterator = iter(node)
            except Exception:
                return []
            for _ in range(MAX_PUBLIC_TREE_ITEMS):
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                except Exception:
                    return out_list
                out_list.append(sanitize_public_text_tree(item, depth=depth + 1, _seen=_seen))
            return out_list
    finally:
        _seen.discard(marker)

    # Anything else — a custom object, a numpy scalar, a callable — is not publishable. It is
    # never `str()`-ed into looking like text.
    return None


#: The fields `ModelCard.to_dict()` produces, in card order. Declared, so a future field is not
#: published merely because the dataclass grew one.
MODEL_CARD_PUBLIC_FIELDS = (
    "model_id",
    "version",
    "task",
    "display_name",
    "family",
    "computes",
    "does_not_compute",
    "feature_set_version",
    "training_dataset_id",
    "training_n_rows",
    "training_n_targets",
    "calibration_method",
    "uncertainty_method",
    "applicability_method",
    "hardware",
    "dependencies",
    "license",
    "citation",
    "known_limitations",
)

#: Card fields that are prose, not identifiers: they may be longer, but they still may not carry a
#: path or a control character.
MODEL_CARD_PROSE_FIELDS = frozenset(
    {"display_name", "computes", "does_not_compute", "calibration_method", "uncertainty_method",
     "applicability_method", "hardware", "license", "citation", "known_limitations"}
)

#: Longest public prose field on a card.
MAX_CARD_TEXT = 600

#: Most entries published from a per-target count map. The training manifest has 137; the cap
#: exists to bound a hostile file, not to clip a real corpus.
MAX_TARGET_MAP_ITEMS = 1000

#: Most entries published from a card list field. A dependency list longer than this is not a
#: dependency list, and the caller records the truncation in 	runcated_fields.
MAX_CARD_LIST_ITEMS = 50

#: The extra blocks `BoostedTargetClassifier.describe()` adds. Declared, so a future field is not
#: published merely because the adapter started returning one.
BOOSTED_CARD_PUBLIC_FIELDS = (
    "served",
    "card_vs_artifact",
    "stale_claims",
    "stale_claims_in_stored_card",
    "calibration",
    "calibration_report",
)

#: Declared field sets for the boosted blocks. The real `describe()` emits `served`; the others
#: are declared because adapters may add them, and a key that is not listed here is not published.
BOOSTED_BLOCK_FIELDS: dict[str, tuple[str, ...]] = {
    "served": (
        "status", "artifact", "n_train", "n_target_models", "status_counts", "calibration",
        "uncertainty", "card_vs_artifact", "stale_claims_in_stored_card",
    ),
    "card_vs_artifact": ("field", "card_says", "artifact_shows"),
    "stale_claims": ("field", "card_says", "artifact_shows"),
    "stale_claims_in_stored_card": ("field", "stored_in_artifact", "current_class_card", "note"),
    "calibration": (
        "calibration_event", "per_target", "calibration_partition",
        "calibration_validation_status", "calibration_dataset_id", "calibration_method",
        "status_counts", "aggregate_status", "note",
    ),
    "calibration_report": (
        "calibration_event", "per_target", "calibration_partition",
        "calibration_validation_status", "calibration_dataset_id", "calibration_method",
        "status_counts", "aggregate_status", "note",
    ),
}

#: Declared field sets inside `served`. Without these the allowlist stopped one level deep, so
#: `served.calibration.INJECTED` was published while `served.INJECTED` was not.
SERVED_NESTED_FIELDS: dict[str, tuple[str, ...]] = {
    "calibration": BOOSTED_BLOCK_FIELDS["calibration"],
    "uncertainty": (
        "uncertainty", "uncertainty_kind", "served_components", "note", "reason_not_served",
    ),
    "status_counts": (),
}

#: The fixed field set of the boosted `served` block.
SERVED_PUBLIC_FIELDS = (
    "status",
    "artifact",
    "n_train",
    "n_target_models",
    "status_counts",
    "calibration",
    "uncertainty",
    "card_vs_artifact",
    "stale_claims_in_stored_card",
)


def _safe_card_field(name: str, value: Any) -> Any:
    """Validate one card field by its own semantics, not by a generic rule.

    Phase 3.3.3 review fixes:

    * **F1** — `dependencies` and `known_limitations` are lists and were silently unpublishable,
      because this function only knew about `str` and `int`. A declared public field that can never
      be published is worse than an undeclared one: the contract says it is there.
    * **F2** — prose went through `_safe_status_text`, which bans every `/`. That dropped
      `does_not_compute` ("agonism/antagonism"), `uncertainty_method` ("1/sqrt(n_positives)") and
      `applicability_method` (a docs path) — the card's own honest limitations. Prose gets the
      prose rule: bounded, printable, and free of an **absolute** path.
    """
    if name in ("training_n_rows", "training_n_targets"):
        return _bounded_count(value)
    if name in ("dependencies", "known_limitations"):
        if not isinstance(value, (list, tuple)):
            return None
        # An empty list is a legitimate "none declared" and is published as `[]`. Returning `None`
        # here made `[]` indistinguishable from a missing field, and made a clean card look partial.
        # MAX_CARD_LIST_ITEMS is the declared bound; the truncation is recorded by the caller.
        return [
            x for x in (sanitize_public_text_tree(i) for i in list(value)[:MAX_CARD_LIST_ITEMS])
            if isinstance(x, str)
        ]
    if name in MODEL_CARD_PROSE_FIELDS:
        return _safe_long_text(value, limit=MAX_CARD_TEXT)
    return _safe_status_text(value)


#: Fields `ModelCard` declares without a default and without `Optional`. `to_dict()` emits all 19
#: fields, so a missing one means the artifact predates the schema or was altered.
#:
#: **D2 (Phase 3.3.4.1)** — this was `("model_id", "version", "task")`. Deleting `does_not_compute`,
#: `computes`, `license`, `display_name`, `feature_set_version` or `hardware` therefore still
#: reported `complete`, and `does_not_compute` is the field that states what the model refuses to
#: claim. Those six are now required. The eight genuinely nullable fields — `family`,
#: `training_dataset_id`, `training_n_rows`, `training_n_targets`, `calibration_method`,
#: `uncertainty_method`, `applicability_method`, `citation` — may be `None`.
MODEL_CARD_REQUIRED_FIELDS = (
    "model_id",
    "version",
    "task",
    "display_name",
    "computes",
    "does_not_compute",
    "feature_set_version",
    "hardware",
    "license",
)

#: Fields declared non-Optional that nevertheless have a default. They may be absent from an older
#: artifact, but if present they may not be null, and a published list must not silently shorten.
MODEL_CARD_NON_NULLABLE_WITH_DEFAULT = ("dependencies", "known_limitations")

#: Fields that may legitimately be `None`: a capability the model does not have.
MODEL_CARD_NULLABLE_FIELDS = (
    "family",
    "training_dataset_id",
    "training_n_rows",
    "training_n_targets",
    "calibration_method",
    "uncertainty_method",
    "applicability_method",
    "citation",
)


def sanitize_model_card(
    card: Mapping[str, Any] | None,
    *,
    target_ids: Iterable[str] = (),
) -> dict[str, Any] | None:
    """Project one `/api/models` entry through an explicit field schema.

    **§5.1 Phase 3.3.4.** Dropping a field is not the same as the field being absent, and the
    projection now says which happened:

    * `projection_status: "unavailable"` — no usable card at all;
    * `"partial"` — some declared field was rejected, a list element failed, a list was truncated,
      a required field was missing, or target identity could not be verified;
    * `"complete"` — every declared field passed and every present value was publishable.

    `omitted_fields` names what was rejected, so a reader can tell a field the artifact never had
    from one the projection refused. A nullable field present as `None` is **not** an omission.
    """
    if not isinstance(card, Mapping):
        return None

    public: dict[str, Any] = {}
    omitted: list[str] = []
    truncated: list[str] = []
    invalid_items = 0

    available = card.get("available")
    if isinstance(available, bool):
        public["available"] = available
    else:
        omitted.append("available")

    reason = _safe_status_text(card.get("unavailable_reason"))
    if reason is not None:
        public["unavailable_reason"] = reason
    elif card.get("unavailable_reason") is not None:
        omitted.append("unavailable_reason")
    requirement = _safe_status_text(card.get("unavailable_requirement"))
    if requirement is not None:
        public["unavailable_requirement"] = requirement
    elif card.get("unavailable_requirement") is not None:
        # **D4c** — symmetric with `unavailable_reason`: a value that exists but cannot be
        # published is an omission, not silence.
        omitted.append("unavailable_requirement")

    # --- supported_targets, checked against the trusted registry -----------------
    targets = card.get("supported_targets")
    verified_targets = {t for t in target_ids if isinstance(t, str)}
    if isinstance(targets, (list, tuple)):
        materialised = list(targets)
        if len(materialised) > MAX_PUBLIC_TREE_ITEMS:
            truncated.append("supported_targets")
        kept: list[str] = []
        for item in materialised[:MAX_PUBLIC_TREE_ITEMS]:
            clean = sanitize_target_id(item)
            if clean is None:
                invalid_items += 1
                continue
            if verified_targets and clean not in verified_targets:
                # **§6.1** — a well-formed id is not a real one.
                invalid_items += 1
                continue
            kept.append(clean)
        public["supported_targets"] = kept
        # An empty list is a legitimate any-target adapter; an unverifiable one is not "complete".
        identity_checked = bool(verified_targets) or not materialised
        public["supported_targets_identity_verified"] = identity_checked
        if invalid_items or not identity_checked:
            # **§6.1** — without a trusted registry the ids are shapes, not identities, so the
            # card cannot claim completeness.
            omitted.append("supported_targets")
    elif targets is not None:
        omitted.append("supported_targets")

    # --- the card block --------------------------------------------------------
    card_block = card.get("card")
    if isinstance(card_block, Mapping):
        projected: dict[str, Any] = {}
        for name in MODEL_CARD_PUBLIC_FIELDS:
            if name not in card_block:
                if name in MODEL_CARD_REQUIRED_FIELDS:
                    omitted.append(f"card.{name}")
                continue
            raw = card_block[name]
            if raw is None:
                if name in MODEL_CARD_NULLABLE_FIELDS:
                    # A declared capability the model does not have. Legitimate, not an omission.
                    projected[name] = None
                else:
                    # **D2** — a field the dataclass declares non-Optional cannot be null. This
                    # covers both the required set and fields like `dependencies`, whose default
                    # is `()` rather than `None`.
                    omitted.append(f"card.{name}")
                continue
            value = _safe_card_field(name, raw)
            if value is None:
                omitted.append(f"card.{name}")
                continue
            if name in ("dependencies", "known_limitations") and isinstance(raw, (list, tuple)):
                materialised = list(raw)
                if len(materialised) > MAX_CARD_LIST_ITEMS:
                    truncated.append(f"card.{name}")
                if len(value) < len(materialised):
                    # Some elements were not publishable. That is information loss and must be
                    # visible, not a quietly shorter list.
                    omitted.append(f"card.{name}")
            projected[name] = value
        # **D1** — a field the dataclass gains later is neither published nor reported by the
        # loop above, so a card could lose information while still saying `complete`.
        unknown_card = sorted(
            str(k) for k in card_block
            if isinstance(k, str) and k not in MODEL_CARD_PUBLIC_FIELDS
        )
        if unknown_card:
            public["card_undeclared_fields"] = [
                name for name in (sanitize_public_text_tree(n) for n in unknown_card[:50])
                if isinstance(name, str)
            ]
            omitted.append("card.*")
        public["card"] = projected
    else:
        public["card"] = {}
        omitted.append("card")

    # --- boosted blocks ---------------------------------------------------------
    for key in BOOSTED_CARD_PUBLIC_FIELDS:
        if key not in card:
            continue
        block = card[key]
        if not isinstance(block, Mapping):
            omitted.append(key)
            continue
        # **D5b–D5d** — this used `tuple(block.keys())` for every block except `served`, which is
        # not an allowlist: an adapter-supplied key became its own permission. Each block now has a
        # declared field set; an unknown key is dropped and the block is reported as partial.
        allowed = BOOSTED_BLOCK_FIELDS[key] if key in BOOSTED_BLOCK_FIELDS else ()
        filtered = {name: block[name] for name in allowed if name in block}
        if set(block) - set(filtered):
            omitted.append(f"{key}.*")
        if key == "served":
            # **D5d** — the allowlist used to stop one level deep, so `served.INJECTED` was dropped
            # while `served.calibration.INJECTED` was published. Each declared sub-block is filtered
            # by its own field set before the generic shape check runs.
            for sub_name, sub_fields in SERVED_NESTED_FIELDS.items():
                sub_block = filtered.get(sub_name)
                if not isinstance(sub_block, Mapping):
                    continue
                if sub_fields:
                    inner = {n: sub_block[n] for n in sub_fields if n in sub_block}
                    if set(sub_block) - set(inner):
                        omitted.append(f"served.{sub_name}.*")
                    filtered[sub_name] = inner
        projected = sanitize_public_text_tree(filtered)
        if projected is None:
            omitted.append(key)
            continue
        # **F-03** — the generic tree replaces a value it cannot publish with `None`. Until now
        # that was silent: the block looked present, the string was gone, and the card still said
        # `complete`. A dropped value is information loss and has to be visible.
        if _count_nulls(filtered) < _count_nulls(projected):
            omitted.append(f"{key}.*")
        public[key] = projected

    if omitted:
        public["projection_status"] = "partial"
        public["omitted_fields"] = sorted(set(omitted))
    else:
        public["projection_status"] = "complete"
    if truncated:
        public["truncated_fields"] = sorted(set(truncated))
    return public


def sanitize_identity_violations(value: Any) -> list[dict[str, Any]]:
    """Project the adapter-supplied violation list onto fields that are safe to publish."""
    if not isinstance(value, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for item in value[:50]:
        if not isinstance(item, Mapping):
            continue
        reason = item.get("reason") if isinstance(item.get("reason"), str) else None
        if reason not in IDENTITY_VIOLATION_REASONS:
            continue
        field = _safe_status_text(item.get("field"))
        if field is None:
            continue
        out.append({"field": field, "reason": reason})
    return out


def sanitize_model_status(status: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The **one** public projection of runtime model status.

    Every route that publishes status goes through this. The internal dict carries whatever the
    loaders and adapters put there; this function is the boundary between that and a client.

    Fails closed per field, never per entry: a malformed `reason` is dropped while `loaded` and
    `error_code` survive, so one bad value cannot make a model's availability disappear.
    """
    if not isinstance(status, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    try:
        entries = list(status.items())
    except Exception:
        # A hostile Mapping can raise from `items()`. This function is called while building a
        # response, so it is **total**: an unreadable status is published as empty, never as a 500.
        return {}
    for model_id, entry in entries:
        key = _safe_status_text(model_id)
        if key is None or not isinstance(entry, Mapping):
            continue
        public: dict[str, Any] = {}

        # **F-01** — `entry` came out of `status.items()`, but its `get`/`__getitem__` can still
        # raise. This function is documented as total and is called while building a response, so
        # every access goes through a guarded reader.
        if isinstance(_safe_get(entry, "loaded"), bool):
            public["loaded"] = _safe_get(entry, "loaded")
        if isinstance(_safe_get(entry, "transient"), bool):
            public["transient"] = _safe_get(entry, "transient")

        error_code = _safe_get(entry, "error_code")
        if isinstance(error_code, str) and error_code in CODE_VOCABULARY:
            public["error_code"] = error_code

        error_type = _safe_get(entry, "error_type")
        if isinstance(error_type, str) and error_type in SAFE_PUBLIC_TYPE_NAMES:
            public["error_type"] = error_type

        reason = _safe_status_text(_safe_get(entry, "reason"))
        if reason is not None:
            public["reason"] = reason
        elif public.get("loaded") is False:
            # A failed model must still say *something*; the generic sentence carries no
            # untrusted text and is stable across deployments.
            public["reason"] = _GENERIC_REASON

        artifact = _safe_status_text(_safe_get(entry, "artifact"))
        if artifact is not None:
            # `_safe_status_text` already rejects both separators, so nothing reaching here can
            # contain a path. `..` and a Windows drive-relative `C:name.pkl` are the remaining
            # shapes that are not a genuine basename.
            if artifact in (".", "..") or ":" in artifact:
                artifact = None
        if artifact is not None:
            public["artifact"] = artifact

        count = _safe_get(entry, "identity_violation_count")
        if isinstance(count, int) and not isinstance(count, bool) and 0 <= count <= 10_000:
            public["identity_violation_count"] = count

        if _safe_has(entry, "identity_violations"):
            violations = sanitize_identity_violations(entry["identity_violations"])
            if violations:
                public["identity_violations"] = violations

        out[key] = public
    return out


MODEL_STATUS_SCHEMA: Schema = (
    Field("loaded", BOOL),
    Field("reason", STR),
    Field("transient", BOOL),
    # Phase 3.3.1 closure: the stable public failure code and the exception class. Undeclared,
    # they were dropped on the typed routes *and* produced two false quarantine records per
    # crash — the stable code was unavailable exactly where the boundary is enforced.
    Field("error_code", STR),
    Field("error_type", STR),
    # The artifact's basename, never its path.
    Field("artifact", STR),
    Field("identity_violation_count", INT),
    Field("identity_violations", LIST_OF, nested=IDENTITY_VIOLATION_SCHEMA),
)

DATASET_PROVENANCE_SCHEMA: Schema = (
    Field("dataset_id", STR),
    Field("created_at", STR),
    Field("activity_sha256", STR),
    Field("n_rows", INT),
    Field("source", STR),
    Field("source_license", STR),
)

ERROR_DETAIL_SCHEMA: Schema = (
    Field("allowed", STR_LIST),
    Field("unresolved", STR_LIST),
    # **§8.3 Phase 3.3.4** — the count is the honest way to say "these did not resolve" when the
    # identifiers themselves must not be echoed back.
    Field("unresolved_count", INT),
    Field("attempted_formats", STR_LIST),
    Field("input_length", INT),
    Field("inchikey", STR),
    Field("atoms", INT),
    Field("limit", INT),
)

ABSTENTION_ENTRY_SCHEMA: Schema = (
    Field("target_id", STR),
    Field("gene_symbol", STR),
    Field("reason", STR),
    Field("kind", STR),
    Field("model_id", STR),
)

SUMMARY_ENTRY_SCHEMA: Schema = (
    Field("target_id", STR),
    Field("gene_symbol", STR),
    Field("protein_name", STR),
    Field("family", STR),
    Field("has_experimental_evidence", BOOL),
    Field("experimental_record_count", INT),
    Field("ensemble_score", PREDICTION_SCORE),
    Field("ensemble_abstained", BOOL),
    Field("ensemble_withheld_by_policy", BOOL),
    Field("abstain_reason", STR),
    Field("evidence_strength", MEASUREMENT),
    Field("in_domain", BOOL),
)

#: The stacker's feature vocabulary, as declared provenance. The per-model part is built from
#: the declared `contributions[].model_id` list — never by matching a `m_*_score` pattern.
STACKER_FEATURE_LITERALS = frozenset(
    {
        "model_spread",
        "n_models_present",
        "n_training_ligands",
        "n_training_ligands_missing",
        "max_similarity_to_ligands",
        "max_similarity_to_ligands_missing",
        "log1p_n_ligands",
        "family_gpcr",
        "family_transporter",
        "family_ion_channel",
        "family_enzyme",
        "target_in_training",
    }
)


def stacker_feature_names(model_ids: Iterable[str]) -> frozenset[str]:
    """The declared stacker feature vocabulary for a set of base model ids.

    Built by *constructing* the expected names from the declared model ids, so no suffix or
    prefix rule decides what a feature is. `m_<model>_score` is the score slot of that model and
    is computed by :func:`withheld_feature_names`; `m_<model>_present` and
    `m_<model>_in_domain` are coverage flags.
    """
    names: set[str] = set(STACKER_FEATURE_LITERALS)
    for model_id in model_ids:
        names.add(f"m_{model_id}_score")
        names.add(f"m_{model_id}_present")
        names.add(f"m_{model_id}_in_domain")
    return frozenset(names)


def withheld_feature_names(model_ids: Iterable[str]) -> frozenset[str]:
    """The stacker features that are functions of a withheld score, for these model ids."""
    return frozenset({f"m_{model_id}_score" for model_id in model_ids})


ENSEMBLE_CONTRIBUTION_SCHEMA: Schema = (
    Field("model_id", STR),
    Field("model_version", STR),
    Field("raw_score", PREDICTION_SCORE),
    Field("raw_kind", STR),
    Field("calibrated_score", PREDICTION_SCORE),
    Field("calibrated", BOOL),
    Field("in_domain", BOOL),
    Field("weight", FLOAT),
    Field("note", STR),
    Field("score_withheld_by_policy", BOOL),
)

ENSEMBLE_CONTEXT_SCHEMA: Schema = (
    Field("target_family", STR),
    Field("n_training_ligands", INT),
    Field("target_in_training", BOOL),
    Field("max_similarity_to_ligands", MEASUREMENT),
    Field("applicability_in_domain", BOOL),
    Field("domain_gate_eligible", BOOL),
    Field("domain_tier", STR),
    Field("domain_validation_status", STR),
    Field("domain_gate_models", STR_LIST),
    Field("scientific_validity_issue", STR),
)

ENSEMBLE_SCHEMA: Schema = (
    Field("target_id", STR),
    Field("ensemble_score", PREDICTION_SCORE),
    Field("score_kind", STR),
    Field("uncertainty", MEASUREMENT),
    Field("uncertainty_kind", STR),
    Field("contributions", LIST_OF, nested=ENSEMBLE_CONTRIBUTION_SCHEMA),
    Field("context", NESTED, nested=ENSEMBLE_CONTEXT_SCHEMA),
    Field("abstain", BOOL),
    Field("abstain_reason", STR),
    Field("meta_model_id", STR),
    Field("meta_model_version", STR),
    Field("feature_names", STR_LIST),
    Field("ensemble_abstained_by_policy", BOOL),
    Field("ensemble_withheld_models", STR_LIST),
    Field("ensemble_withheld_because", STR),
)

ENSEMBLE_WITHHELD_BECAUSE = (
    "a contributing base score was withheld by the abstention policy; the ensemble output, its "
    "spread and its uncertainty are deterministic functions of it and would expose it. The "
    "withheld values are recorded in the audit sink, not in this response"
)


def build_public_ensemble(result: Any, *, withheld_models: Iterable[str]) -> dict[str, Any] | None:
    """Construct the ensemble block from the declared schema, per contribution.

    `withheld_models` is the declared withholding outcome of the individual predictions
    (`TargetProfile.withheld_model_ids`), so the ensemble block cannot disagree with the
    per-prediction entries about which models were withheld. Features are withheld by *exact
    constructed name* from those model ids — the old `m_*_score` suffix test is gone.
    """
    if result is None:
        return None
    withheld = {str(mid) for mid in withheld_models}
    raw = result.to_dict()
    declared_ids = [str(c.get("model_id")) for c in raw.get("contributions") or []
                    if c.get("model_id")]
    ctx = _Projection(
        withheld=bool(withheld),
        model_id=raw.get("meta_model_id"),
        model_version=raw.get("meta_model_version"),
        target_id=raw.get("target_id"),
        policy_version=PUBLIC_SCHEMA_VERSION,
        source_component="np_core.api.schemas.build_public_ensemble",
    )

    payload = project(ENSEMBLE_SCHEMA, {k: v for k, v in raw.items() if k != "feature_values"},
                      path="ensemble", ctx=ctx)
    contributions = []
    for index, contribution in enumerate(raw.get("contributions") or []):
        entry = project(
            ENSEMBLE_CONTRIBUTION_SCHEMA,
            contribution,
            path=f"ensemble.contributions[{index}]",
            ctx=ctx,
        )
        if str(contribution.get("model_id")) in withheld:
            # Structural, not numeric: the contribution says *that* its score was withheld, so a
            # reader can tell "not applicable" from "withheld by policy".
            entry["score_withheld_by_policy"] = True
        contributions.append(entry)
    payload["contributions"] = contributions
    payload["feature_values"] = project_with_keys(
        raw.get("feature_values") or {},
        None,
        keys=stacker_feature_names(declared_ids),
        path="ensemble.feature_values",
        ctx=ctx,
        withhold_keys=withheld_feature_names(withheld),
    )

    if withheld:
        # `uncertainty` is `min(0.5, spread / 2)` and `model_spread` is the sample SD across the
        # base scores: with two contributors `|published - withheld| = spread * sqrt(2)`
        # recovers the withheld value exactly. Neither may be published while an input to it is
        # withheld — the argument that forbids publishing `ensemble_score` forbids everything
        # computable from the withheld feature.
        payload["uncertainty"] = None
        payload["uncertainty_kind"] = None
        payload["feature_values"]["model_spread"] = None
        payload["ensemble_abstained_by_policy"] = True
        payload["ensemble_withheld_models"] = sorted(withheld)
        payload["ensemble_withheld_because"] = ENSEMBLE_WITHHELD_BECAUSE
    return payload


# ---------------------------------------------------------------------------
# Response documents
# ---------------------------------------------------------------------------


@dataclass
class QuarantineLedger:
    """Collects quarantine records raised outside a single prediction (profile blocks)."""

    records: list[QuarantineRecord] = field(default_factory=list)

    def ctx(self, *, component: str, target_id: Any = None) -> _Projection:
        return _Projection(
            withheld=False,
            model_id=None,
            model_version=None,
            target_id=target_id,
            policy_version=PUBLIC_SCHEMA_VERSION,
            source_component=component,
        )

    def absorb(self, projection: _Projection) -> None:
        known = {id(record) for record in self.records}
        self.records.extend(r for r in projection.quarantined if id(r) not in known)


def build_applicability(raw: Mapping[str, Any], *, ledger: QuarantineLedger | None = None,
                        target_id: Any = None) -> dict[str, Any] | None:
    """Project an applicability assessment: declared fields plus a declared `per_model` map."""
    if raw is None:
        return None
    projection_ctx = (ledger.ctx(component="api.schemas.build_applicability", target_id=target_id)
                      if ledger is not None else _Projection(
                          withheld=False, model_id=None, model_version=None,
                          target_id=target_id, policy_version=PUBLIC_SCHEMA_VERSION,
                          source_component="api.schemas.build_applicability"))
    payload = project(APPLICABILITY_SCHEMA, {k: v for k, v in raw.items() if k != "per_model"},
                      path="applicability", ctx=projection_ctx)
    per_model = raw.get("per_model") or {}
    payload["per_model"] = project_with_keys(
        per_model,
        None,
        keys=list(per_model),
        path="applicability.per_model",
        ctx=projection_ctx,
        value_schema=MODEL_GATE_SCHEMA,
    )
    if ledger is not None:
        ledger.absorb(projection_ctx)
    return payload


def build_target_profile(target: Any, *, ledger: QuarantineLedger | None = None) -> dict[str, Any]:
    """One target entry of a profile, constructed from declared fields."""
    ctx = (ledger.ctx(component="api.schemas.build_target_profile",
                      target_id=getattr(target, "target_id", None))
           if ledger is not None else _Projection(
               withheld=False, model_id=None, model_version=None,
               target_id=getattr(target, "target_id", None),
               policy_version=PUBLIC_SCHEMA_VERSION,
               source_component="api.schemas.build_target_profile"))
    payload = {
        "target_id": str(target.target_id),
        "gene_symbol": str(target.gene_symbol),
        "protein_name": str(target.protein_name),
        "family": str(target.family),
        "subfamily": str(target.subfamily),
        "systems": [str(system) for system in (target.systems or [])],
        # Already boundary-processed: `serialized_predictions` goes through the policy layer.
        "predictions": target.serialized_predictions(),
        "ensemble": target.serialized_ensemble(),
        "experimental": [
            project(EXPERIMENTAL_SCHEMA, record.to_dict(),
                    path=f"experimental[{index}]", ctx=ctx)
            for index, record in enumerate(target.experimental or [])
        ],
        "assessment": (
            project(ASSESSMENT_SCHEMA, target.assessment.to_dict(), path="assessment", ctx=ctx)
            if target.assessment is not None
            else None
        ),
        "conflicts": [
            project(CONFLICT_SCHEMA, conflict, path=f"conflicts[{index}]", ctx=ctx)
            for index, conflict in enumerate(target.conflicts or [])
        ],
        "applicability": build_applicability(
            target.applicability.to_dict() if target.applicability is not None else None,
            ledger=ledger,
            target_id=getattr(target, "target_id", None),
        ),
        "claim": str(target.claim or ""),
    }
    if ledger is not None:
        ledger.absorb(ctx)
    return payload


def build_provenance_block(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The platform provenance block, with per-model status declared field by field.

    `model_status` carries a `path` in the runtime's own record; it is **not** declared here,
    so the server's filesystem layout is quarantined rather than published. (The pre-existing
    behaviour published it on every route; this is the one place the typed boundary changes a
    non-prediction field, and it changes it to disclose less.)
    """
    ctx = _Projection(
        withheld=False, model_id=None, model_version=None, target_id=None,
        policy_version=PUBLIC_SCHEMA_VERSION,
        source_component="api.schemas.build_provenance_block",
    )
    models = raw.get("models") or {}
    dataset = raw.get("dataset")
    payload = {
        "np_core_version": _project_str_or_none(raw.get("np_core_version")),
        "descriptor_set_version": _project_str_or_none(raw.get("descriptor_set_version")),
        "target_registry_version": _project_str_or_none(raw.get("target_registry_version")),
        "dataset": (
            project(DATASET_PROVENANCE_SCHEMA, dataset, path="provenance.dataset", ctx=ctx)
            if isinstance(dataset, Mapping)
            else None
        ),
        "models": project_with_keys(
            models,
            None,
            keys=list(models),
            path="provenance.models",
            ctx=ctx,
            value_schema=MODEL_STATUS_SCHEMA,
        ),
        "release_boundary": {
            "schema_version": PUBLIC_SCHEMA_VERSION,
            "quarantined_field_count": len(ctx.quarantined),
        },
        "quarantined": [record.to_dict() for record in ctx.quarantined],
    }
    return payload


def build_model_entry(
    *,
    model_id: str,
    version: str | None = None,
    task: str | None = None,
    display_name: str | None = None,
    computes: str | None = None,
    does_not_compute: str | None = None,
    n_predictions: int | None = None,
) -> dict[str, Any]:
    """One `models_used` entry. Constructed from declared names, so no adapter field can ride
    along into the response through this channel."""
    return {
        "model_id": model_id,
        "version": version,
        "task": task,
        "display_name": display_name,
        "computes": computes,
        "does_not_compute": does_not_compute,
        "n_predictions": n_predictions,
        "available": True,
    }


def build_predict_document(
    *,
    compound: Mapping[str, Any],
    predictions: Mapping[str, Sequence[dict[str, Any]]],
    models_used: Sequence[Mapping[str, Any]],
    abstention_policy: Mapping[str, Any],
    note: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """`POST /api/predict` — the narrowest prediction-bearing document.

    `predictions` holds records already built by `policy.serialize` (hence by
    `build_public_prediction`); the map is keyed by model id, which is declared provenance.
    """
    return {
        "compound": {
            "canonical_smiles": _project_str_or_none(compound.get("canonical_smiles")),
            "inchikey": _project_str_or_none(compound.get("inchikey")),
        },
        "predictions": {
            str(model_id): [dict(record) for record in records]
            for model_id, records in predictions.items()
        },
        "models_used": [dict(entry) for entry in models_used],
        "abstention_policy": {
            "version": _project_str_or_none(abstention_policy.get("version")),
            "note": _project_str_or_none(abstention_policy.get("note")),
        },
        "note": note,
        "provenance": build_provenance_block(provenance),
        "release_boundary": {"schema_version": PUBLIC_SCHEMA_VERSION},
    }


def build_profile_document(
    *,
    summary: Mapping[str, Any],
    profile: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """`POST /api/profile`: summary, full profile and provenance, each in its declared shape."""
    summary_ctx = _Projection(
        withheld=False, model_id=None, model_version=None, target_id=None,
        policy_version=PUBLIC_SCHEMA_VERSION,
        source_component="api.schemas.build_profile_document",
    )
    return {
        "summary": {
            "compound": project(COMPOUND_SCHEMA, summary.get("compound") or {},
                                path="summary.compound", ctx=summary_ctx),
            "cns_descriptors": project(
                CNS_DESCRIPTORS_SCHEMA,
                summary.get("cns_descriptors") or {},
                path="summary.cns_descriptors",
                ctx=summary_ctx,
            ),
            "top_targets": [dict(entry) for entry in summary.get("top_targets") or []],
            "abstention_count": int(summary.get("abstention_count") or 0),
            "limitations": [str(item) for item in summary.get("limitations") or []],
        },
        "profile": profile,
        "provenance": build_provenance_block(provenance),
        "release_boundary": {"schema_version": PUBLIC_SCHEMA_VERSION},
    }


def build_profile_body(profile: Any, *, ledger: QuarantineLedger | None = None) -> dict[str, Any]:
    """The `profile` block: compound, descriptors, per-target entries, mechanism paths."""
    ctx = (ledger.ctx(component="api.schemas.build_profile_body")
           if ledger is not None else _Projection(
               withheld=False, model_id=None, model_version=None, target_id=None,
               policy_version=PUBLIC_SCHEMA_VERSION,
               source_component="api.schemas.build_profile_body"))
    body = {
        "compound": project(COMPOUND_SCHEMA, profile.compound, path="profile.compound", ctx=ctx),
        "cns_descriptors": project(CNS_DESCRIPTORS_SCHEMA, profile.cns_descriptors,
                                   path="profile.cns_descriptors", ctx=ctx),
        "targets": [build_target_profile(target, ledger=ledger) for target in profile.targets],
        "mechanisms": [
            project(MECHANISM_PATH_SCHEMA, path, path=f"profile.mechanisms[{index}]", ctx=ctx)
            for index, path in enumerate(profile.mechanisms or [])
        ],
        "abstentions": [
            project(ABSTENTION_ENTRY_SCHEMA, entry, path=f"profile.abstentions[{index}]",
                    ctx=ctx)
            for index, entry in enumerate(profile.abstentions or [])
        ],
        "provenance": {
            "models": [dict(entry) for entry in (profile.provenance or {}).get("models") or []],
            "dataset": (profile.provenance or {}).get("dataset"),
            "registry_targets_considered": int(
                (profile.provenance or {}).get("registry_targets_considered") or 0
            ),
            "notes": [str(note) for note in (profile.provenance or {}).get("notes") or []],
        },
        "limitations": [str(item) for item in profile.limitations or []],
    }
    if ledger is not None:
        ledger.absorb(ctx)
    return body


def build_summary_entry(target: Any, published_ensemble: Mapping[str, Any] | None) -> dict[str, Any]:
    """One entry of the compact ranked summary.

    `ensemble_score` is read from the **already boundary-processed** ensemble block, never from
    ``target.ensemble.ensemble_score``: the raw read was a second publishing channel for exactly
    the number the ensemble block refused to publish.
    """
    entry = {
        "target_id": str(target.target_id),
        "gene_symbol": str(target.gene_symbol),
        "protein_name": str(target.protein_name),
        "family": str(target.family),
        "has_experimental_evidence": bool(target.experimental),
        "experimental_record_count": len(target.experimental or []),
        "ensemble_score": (published_ensemble or {}).get("ensemble_score"),
        "ensemble_abstained": bool(target.ensemble.abstain) if target.ensemble else None,
        "ensemble_withheld_by_policy": bool(
            (published_ensemble or {}).get("ensemble_abstained_by_policy")
        ),
        "abstain_reason": target.ensemble.abstain_reason if target.ensemble else None,
        "evidence_strength": (
            target.assessment.evidence_strength if target.assessment is not None else None
        ),
        "in_domain": target.applicability.in_domain if target.applicability else None,
    }
    return entry


def build_mechanism_document(
    *,
    compound_id: str,
    graph_size: int,
    status_counts: Mapping[str, Any],
    paths: Sequence[Mapping[str, Any]],
    note: str,
    ledger: QuarantineLedger | None = None,
) -> dict[str, Any]:
    """`POST /api/mechanism`.

    Inspected before this schema was written: the handler builds the curated backbone and links
    **experimental** records only, so it carries no prediction today. It is still routed through
    the same projection — `edges[].evidence.score` is a declared prediction slot — so a change
    that starts linking predictions cannot bypass the boundary.
    """
    ctx = (ledger.ctx(component="api.schemas.build_mechanism_document", target_id=compound_id)
           if ledger is not None else _Projection(
               withheld=False, model_id=None, model_version=None, target_id=compound_id,
               policy_version=PUBLIC_SCHEMA_VERSION,
               source_component="api.schemas.build_mechanism_document"))
    declared_statuses = frozenset({"curated", "hypothesis", "experimental", "computational"})
    document = {
        "compound_id": str(compound_id),
        "graph_size": int(graph_size),
        "status_counts": {
            str(key): int(value)
            for key, value in (status_counts or {}).items()
            if key in declared_statuses
        },
        "n_paths": len(paths),
        "paths": [
            project(MECHANISM_PATH_SCHEMA, path, path=f"paths[{index}]", ctx=ctx)
            for index, path in enumerate(paths)
        ],
        "note": note,
        "release_boundary": {
            "schema_version": PUBLIC_SCHEMA_VERSION,
            "quarantined_field_count": len(ctx.quarantined),
        },
    }
    if ledger is not None:
        ledger.absorb(ctx)
    return document


def build_error_document(
    code: str, message: str, detail: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The structured error envelope. `detail` is declared: an adapter's exception payload is
    not a place to publish a number the response boundary withheld."""
    ctx = _Projection(
        withheld=False, model_id=None, model_version=None, target_id=None,
        policy_version=PUBLIC_SCHEMA_VERSION,
        source_component="api.schemas.build_error_document",
    )
    return {
        "error": {
            "code": str(code),
            "message": str(message),
            "detail": project(ERROR_DETAIL_SCHEMA, detail or {}, path="error.detail", ctx=ctx),
            "release_boundary": {
                "schema_version": PUBLIC_SCHEMA_VERSION,
                "quarantined_field_count": len(ctx.quarantined),
            },
        }
    }


# ---------------------------------------------------------------------------
# The report (text, but built from released predictions)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PublicReportRow:
    """One row of a report's prediction table. Every value comes from a released record."""

    target_id: str
    score: float | None
    score_text: str
    score_kind: str
    in_domain: str
    uncertainty_text: str


@dataclass(frozen=True)
class PublicWithheldRow:
    """One row of the report's withheld table: the decision, never the number."""

    target_id: str
    reason: str
    message: str


@dataclass(frozen=True)
class ReportGroups:
    by_kind: dict[str, list[PublicReportRow]]
    withheld: list[PublicWithheldRow]
    uncovered: int


def group_report_rows(released: Sequence[Mapping[str, Any]]) -> ReportGroups:
    """Classify released prediction records into reported / withheld / uncovered rows.

    Reads only declared keys of `PublicPrediction.to_dict()`. The report is a *kept artefact*,
    so it is a publishing channel: a row is built from the released record, never from the
    `Prediction` object.
    """
    by_kind: dict[str, list[PublicReportRow]] = {}
    withheld: list[PublicWithheldRow] = []
    uncovered = 0
    for record in released:
        decision = record.get("abstention") or {}
        target_id = str(record.get("target_id"))
        if decision.get("abstained"):
            if record.get("value_withheld"):
                withheld.append(
                    PublicWithheldRow(
                        target_id=target_id,
                        reason=str(decision.get("reason")),
                        message=str(decision.get("message")),
                    )
                )
            else:
                # Abstained with no number to hide: a coverage gap or a failure.
                uncovered += 1
            continue
        if not record.get("available"):
            uncovered += 1
            continue
        kind = str(record.get("score_kind"))
        score = record.get("score")
        by_kind.setdefault(kind, []).append(
            PublicReportRow(
                target_id=target_id,
                score=score,
                score_text=f"{score:.3f}",
                score_kind=kind,
                in_domain=str(record.get("in_domain")),
                uncertainty_text=(
                    str(record.get("uncertainty"))
                    if record.get("uncertainty") is not None
                    else "—"
                ),
            )
        )
    for rows in by_kind.values():
        rows.sort(key=lambda row: -(row.score if row.score is not None else 0.0))
    return ReportGroups(by_kind=by_kind, withheld=withheld, uncovered=uncovered)


# ---------------------------------------------------------------------------
# Phase 3.3.3 — artifact-derived blocks with their own field schemas
# ---------------------------------------------------------------------------
#
# Everything below is read from a file this service did not write during this request: an
# ensemble artifact, a domain threshold object, a calibration JSON, a dataset manifest, a SQLite
# row. The generic tree projection above bounds shape; these decide *what* may be published.

#: The models this service ships. **§6.2** — this is the trusted catalog, and it is a static
#: declaration, not something read from an artifact.
#:
#: The earlier ensemble projection built its feature vocabulary from `cns_ensemble.json`'s own
#: `model_ids`, so an artifact that declared `"phantom"` made `m_phantom_score` a legal feature
#: name — the artifact defined the rule it was being checked against. Trusted ids come from here.
TRUSTED_MODEL_IDS: frozenset[str] = frozenset(
    {"sea_lite", "boosted_target_clf", "cns_ensemble"}
)

#: A model id as this service registers it. Deliberately strict: lowercase, digits, underscore.
_MODEL_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
#: A target id as the registry issues it.
_TARGET_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
#: `EnsembleMetaModel.matrix_hash()` is a SHA-256 hex digest truncated to 16 characters.
_OOF_HASH_PATTERN = re.compile(r"^[0-9a-f]{16}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
#: An ISO-8601 UTC timestamp, as the manifests write them.
_TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")

#: The target families the stacker knows.
FAMILY_VOCABULARY = frozenset(
    {"gpcr", "transporter", "ion_channel", "enzyme", "kinase", "nuclear_receptor", "other"}
)

#: Longest public dataset text field.
MAX_DATASET_TEXT = 300

#: The endpoints the corpus actually uses, lowercase as the manifest writes them. Read from the
#: real manifests (`ki`, `ic50`, `ec50`, `kd`), not invented.
# Endpoints the API will report distributions for. A value absent here is silently dropped from
# every published count, so introducing an endpoint without extending this set makes it vanish from
# the output even though the labels exist - which is what happened when pa2, kd_apparent and
# ki_apparent were introduced.
#
# The apparent forms are separate entries on purpose: an apparent constant is conditional on the
# assay system and is not interchangeable with its thermodynamic counterpart.
ENDPOINT_VOCABULARY = frozenset({
    "ki", "kd", "ic50", "ec50",
    "kd_apparent", "ki_apparent", "pa2",
    "other",
})

#: Evidential scope values (Phase 3.9.1.1). `unclassified` covers legacy rows.
MECHANISM_SCOPE_VOCABULARY: frozenset[str] = frozenset({
    "functional_effect_supported",
    "functional_effect_unknown",
    "binding_observation",
    "source_action_annotation_only",
    "unclassified",
})

#: Mechanism counts, keyed by `np_core.evidence.model.Mechanism`'s own values.
MECHANISM_VOCABULARY: frozenset[str] = frozenset(
    {
        "binding_only",
        "agonist",
        "partial_agonist",
        "antagonist",
        "inverse_agonist",
        "positive_allosteric_modulator",
        "negative_allosteric_modulator",
        "allosteric_modulator_unspecified",
        "transporter_substrate",
        "transporter_inhibitor",
        "transporter_releaser",
        "channel_blocker",
        "channel_opener",
        "enzyme_inhibitor",
        "enzyme_substrate",
        "unknown",
    }
)


def _count_map(
    raw: Any, vocabulary: frozenset[str], *, limit: int = 64, allow_any_key: bool = False
):
    """Project a `{vocabulary_key: count}` map. Returns ``(projected, rejected, truncated)``.

    **§7.** These are legitimate scientific distributions — rows per endpoint, per family, per
    mechanism. They were dropped entirely because no schema admitted them. Every key is checked
    against the project's own vocabulary and every value against a bounded non-negative integer;
    a rejected entry is counted, never replaced by zero.
    """
    projected: dict[str, int] = {}
    rejected = 0
    truncated = False
    if not isinstance(raw, Mapping):
        return projected, 1, False
    for index, (key, value) in enumerate(_safe_items(raw, limit + 1)):
        if index >= limit:
            truncated = True
            break
        if not isinstance(key, str):
            rejected += 1
            continue
        if allow_any_key:
            # Keys must still be real target ids, not arbitrary text — a path is not a target.
            if sanitize_target_id(key) is None:
                rejected += 1
                continue
        elif key not in vocabulary:
            rejected += 1
            continue
        count = _bounded_count(value)
        if count is None:
            rejected += 1
            continue
        projected[key] = count
    return projected, rejected, truncated


#: Longest calibration prose field. The real `partition` string is a 240-character scientific
#: caveat — "these are rows the model was fitted on, so the numbers describe fit quality, not
#: generalisation" — and dropping it would hide the one sentence that stops a reader treating
#: resubstitution numbers as generalisation. The bound is generous; the path and character rules
#: still apply.
MAX_CALIBRATION_TEXT = 1200


#: A POSIX absolute path in prose: a slash at the start, or after whitespace / a bracket / a
#: quote, followed by path segments.
#:
#: A relative reference such as ``scripts/train_models.py`` is **not** matched, and deliberately
#: so: the calibration `partition` sentence cites exactly that to say where the numbers come from,
#: and the leak this rule exists for is the operator's filesystem, not a repository-relative path.
#: Filesystem roots that may not appear in public prose. A finite list, because `see/home/a` and
#: `scripts/train.py` are the same shape once the visible delimiter is stripped — a regex cannot
#: tell a repository path from a home directory, and the calibration `partition` sentence
#: legitimately cites `scripts/train_models.py`. **SC-5/SC-6** closed this by naming the roots
#: rather than by guessing at structure.
_FS_ROOTS = (
    "/home/", "/Users/", "/root/", "/tmp/", "/var/", "/etc/", "/opt/", "/srv/",
    "/mnt/", "/media/", "/private/", "/usr/", "/proc/", "/sys/", "/dev/",
)

#: A delimiter before a path. Deliberately broad: any non-alphanumeric character can precede a
#: path, and an ASCII-only set let a curly-quoted path through (**SC-6**).
_DELIM = r"(?:^|[^A-Za-z0-9_.~%-])"

_POSIX_ABSOLUTE = re.compile(_DELIM + r"/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+")
#: A Windows drive path. The lookbehind keeps a URL scheme (`https://`) from matching `s:/`
#: (**SC-9**) while still catching `C:\x`. A scheme is `letters+` followed by `:` and `//`.
_WINDOWS_ABSOLUTE = re.compile(r"(?<![A-Za-z0-9+.-])[A-Za-z]:[\\/](?!/)")
#: A UNC path. **SC-4** — the previous pattern required three literal backslashes because of an
#: escaping mistake, so the ordinary two-backslash form was published.
_UNC_ABSOLUTE = re.compile(r"\\\\[^\s\\]+")
_PARENT_TRAVERSAL = re.compile(_DELIM + r"\.\./")
#: A schemed URL. Not a path, and not this function's decision.
_URL_SCHEME = re.compile(r"\b[A-Za-z][A-Za-z0-9+.-]*://[^\s]+")
#: `~` home-relative and `%VAR%` environment paths (**SC-4**).
_HOME_ABSOLUTE = re.compile(r"(?:^|[\s\[({'\"=,;])~[/\\]|%[A-Za-z_][A-Za-z0-9_]*%")


def looks_like_an_absolute_path(text: str) -> bool:
    """True when the text names a location on a filesystem rather than a relative reference."""
    if not isinstance(text, str):
        return True
    # **SC-5** — `see\u200c/home/a/b.joblib` defeated the path rule with a zero-width non-joiner.
    # The licence normaliser already strips these; the prose rule now does too.
    text = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cf", "Cc", "Mn"))
    # A URL contains `//`, which the POSIX pattern would read as a path. Remove schemed URLs
    # first: they are legitimate provenance, and `_safe_url` already decides whether one may be
    # published (**SC-9**).
    text = _URL_SCHEME.sub(" ", text)
    lowered = text.casefold()
    if any(root in lowered for root in _FS_ROOTS):
        return True
    return bool(
        _POSIX_ABSOLUTE.search(text)
        or _WINDOWS_ABSOLUTE.search(text)
        or _UNC_ABSOLUTE.search(text)
        or _PARENT_TRAVERSAL.search(text)
        or _HOME_ABSOLUTE.search(text)
    )


def _safe_long_text(value: Any, *, limit: int = MAX_CALIBRATION_TEXT) -> str | None:
    """A prose field that may exceed the status bound but not the path or character rules."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or len(stripped) > limit:
        return None
    if looks_like_an_absolute_path(stripped):
        return None
    if not _is_printable(stripped):
        return None
    return stripped


def _bounded_count(value: Any, *, limit: int = MAX_PUBLIC_INT) -> int | None:
    """A count, or None. `bool` is excluded first because it is a subclass of `int`."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= limit else None


def _bounded_fraction(value: Any) -> float | None:
    """A rate in [0, 1], or None. NaN and infinity never pass."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        return None
    return number


def _finite_float(value: Any, *, limit: float = MAX_PUBLIC_FLOAT) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or abs(number) > limit:
        return None
    return number


def sanitize_model_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value if _MODEL_ID_PATTERN.match(value) else None


def sanitize_target_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value if _TARGET_ID_PATTERN.match(value) else None


#: How a `_safe_items` walk ended.
WALK_COMPLETE = "complete"
WALK_TRUNCATED = "truncated"
WALK_FAILED = "failed"


class ItemWalk:
    """The result of walking a Mapping's items: the pairs **and** how the walk ended.

    **§4.2 Phase 3.3.4.1.** The previous helper was a bare generator that swallowed an exception
    from `items()` and simply stopped. The caller could not tell a mapping with one entry from a
    mapping with a thousand whose iterator died after the first, so `sanitize_calibration` reported
    `complete` for a partially-read document — the exact lie this phase exists to prevent. The walk
    now carries its own ending, so callers can say `partial` instead of guessing.

    Iteration is still incremental: nothing is materialised beyond the cap.
    """

    __slots__ = ("items", "ending")

    def __init__(self) -> None:
        self.items: list[tuple[Any, Any]] = []
        self.ending: str = WALK_COMPLETE

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    @property
    def complete(self) -> bool:
        return self.ending == WALK_COMPLETE


def _walk_items(node: Any, limit: int = MAX_PUBLIC_TREE_ITEMS) -> ItemWalk:
    """Read at most `limit` items and report whether that was all of them.

    Three endings, and they are not interchangeable:

    * `complete` — the iterator raised `StopIteration` before the cap, so every item was read;
    * `truncated` — the cap was hit with items still pending;
    * `failed` — `items()`, the iterator, or a `next()` raised. Whatever was read is kept, but the
      document is not complete.
    """
    walk = ItemWalk()
    try:
        iterator = iter(node.items())
    except Exception:
        walk.ending = WALK_FAILED
        return walk
    for _ in range(limit):
        try:
            pair = next(iterator)
        except StopIteration:
            return walk
        except Exception:
            walk.ending = WALK_FAILED
            return walk
        try:
            key, value = pair
        except Exception:
            # A malformed pair is a defect in the mapping, not a truncated read.
            walk.ending = WALK_FAILED
            return walk
        walk.items.append((key, value))
    # The cap was reached. Is there anything left?
    try:
        next(iterator)
    except StopIteration:
        return walk
    except Exception:
        walk.ending = WALK_FAILED
        return walk
    walk.ending = WALK_TRUNCATED
    return walk


def _safe_items(node: Any, limit: int = MAX_PUBLIC_TREE_ITEMS):
    """Backwards-compatible generator over `_walk_items`, for callers that only need the pairs.

    Callers that must report completeness use `_walk_items` directly.
    """
    yield from _walk_items(node, limit)


#: Type guard used wherever a value is tested with `in <frozenset>`. An unhashable value — a list
#: or a dict straight out of JSON — raises `TypeError` from the membership test itself, which turned
#: a malformed metric into a 500 on `/api/reliability`.
def _ci_pair(value: Any) -> dict[str, Any] | None:
    """A bootstrap interval, or None.

    **SC-2 (Phase 3.3.4.1)** — the calibration file stores a four-key object
    (`low` / `high` / `mean` / `n_valid_resamples`), not a two-element list. The first
    version of this helper accepted only a 2-list, so `ece_ci95` was `null` for all 40
    targets while the document still reported `complete`.
    """
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            return None
        bounds = [_finite_float(v) for v in value]
        if any(b is None for b in bounds):
            return None
        return {"low": bounds[0], "high": bounds[1]}
    if not isinstance(value, Mapping):
        return None
    projected = {
        "low": _finite_float(_safe_get(value, "low")),
        "high": _finite_float(_safe_get(value, "high")),
        "mean": _finite_float(_safe_get(value, "mean")),
        "n_valid_resamples": _bounded_count(_safe_get(value, "n_valid_resamples")),
    }
    if projected["low"] is None and projected["high"] is None:
        return None
    return {k: v for k, v in projected.items() if v is not None}


def _in_vocabulary(value: Any, vocabulary: frozenset[str]) -> bool:
    return isinstance(value, str) and value in vocabulary


def sanitize_feature_importance(
    raw: Any, *, model_ids: Iterable[str] = ()
) -> tuple[dict[str, float], str]:
    """Project the stacker's feature importance against the *declared* feature vocabulary.

    Returns ``(published, status)``. `status` is ``"complete"`` only when every coefficient
    published; ``"partial"`` when some were dropped; ``"unavailable"`` when none could be.

    A `m_*` name is not a feature because it looks like one. The vocabulary is *constructed* from
    the declared base model ids and the literals, so an artifact that injects a feature name gets
    that name dropped rather than published next to legitimate coefficients.
    """
    if not isinstance(raw, Mapping):
        return {}, "unavailable"
    vocabulary = stacker_feature_names(model_ids)
    published: dict[str, float] = {}
    rejected = 0
    for name, coefficient in _safe_items(raw):
        if not isinstance(name, str) or name not in vocabulary:
            rejected += 1
            continue
        value = _finite_float(coefficient)
        if value is None:
            rejected += 1
            continue
        published[name] = value
    if not published:
        return {}, "unavailable"
    return published, ("complete" if rejected == 0 else "partial")


def sanitize_ensemble_metadata(
    *,
    version: Any,
    n_train: Any,
    model_ids: Any,
    feature_importance: Any,
    oof_hash: Any,
    trusted_model_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """Project the ensemble block on `/api/models`.

    **§6.2/§6.3.** The artifact's `model_ids` are a *claim*. They are checked against the trusted
    catalog, and only trusted ids are used to construct the feature vocabulary — otherwise an
    artifact could add a base model and thereby legalise the feature names that depend on it.
    """
    public: dict[str, Any] = {"model_id": "cns_ensemble"}

    trusted = {m for m in trusted_model_ids if isinstance(m, str)} or TRUSTED_MODEL_IDS

    declared_ids: list[str] = []
    rejected_ids = 0
    truncated = False
    if isinstance(model_ids, (list, tuple)):
        for index, item in enumerate(list(model_ids)):
            if index >= 32:
                truncated = True
                break
            clean = sanitize_model_id(item)
            if clean is None or clean not in trusted or clean in declared_ids:
                rejected_ids += 1
                continue
            declared_ids.append(clean)
    elif model_ids is not None:
        rejected_ids += 1

    public["base_models"] = declared_ids
    if not declared_ids:
        public["base_models_status"] = "unavailable"
    elif rejected_ids or truncated:
        public["base_models_status"] = "partial"
    else:
        public["base_models_status"] = "complete"

    public["version"] = _safe_status_text(version)
    public["n_train"] = _bounded_count(n_train)
    public["oof_hash"] = oof_hash if isinstance(oof_hash, str) and _OOF_HASH_PATTERN.match(
        oof_hash
    ) else None

    # The vocabulary is built from the **trusted** catalog, not from the artifact's own list.
    importance, status = sanitize_feature_importance(feature_importance, model_ids=trusted)
    public["feature_importance"] = importance
    public["feature_importance_status"] = status
    return public


#: Domain-threshold fields the service publishes, with their kind.
DOMAIN_THRESHOLD_FIELDS = (
    ("max_similarity_low", "fraction"),
    ("max_similarity_high", "fraction"),
    ("descriptor_z_high", "float"),
    ("descriptor_z_low", "float"),
    ("min_positives_for_reliable", "count"),
    ("scaffold_novel_is_out", "bool"),
    ("source", "text"),
    ("validation_status", "text"),
    ("validation_protocol", "text"),
    ("validated_population", "text"),
)

#: The only validation states that may be published.
#:
#: **F5.** This set previously carried a fictional `partial` and omitted the real `provisional`,
#: so a domain that honestly reported `provisional` published `validation_status: null` while
#: still publishing its protocol and population — the state was erased and the evidence for it
#: retained. The set is now the domain's own vocabulary; a test asserts the two stay equal.
VALIDATION_STATUS_VOCABULARY = frozenset({"validated", "provisional", "unvalidated"})


def sanitize_domain_thresholds(thresholds: Any) -> dict[str, Any]:
    """Project `DomainThresholds.to_dict()` by field.

    `validation_status`, `validation_protocol` and `validated_population` come from the artifact.
    They are published **only** from this projection, so a route cannot re-read the raw attribute
    and publish a second, unvalidated copy.
    """
    if not isinstance(thresholds, Mapping):
        return {"attached": False, "status": "unavailable"}
    public: dict[str, Any] = {}
    for name, kind in DOMAIN_THRESHOLD_FIELDS:
        if name not in thresholds:
            continue
        raw = thresholds[name]
        if kind == "fraction":
            value = _bounded_fraction(raw)
        elif kind == "float":
            value = _finite_float(raw)
        elif kind == "count":
            value = _bounded_count(raw)
        elif kind == "bool":
            value = raw if isinstance(raw, bool) else None
        else:
            value = _safe_status_text(raw)
        if value is not None:
            public[name] = value
    status = public.get("validation_status")
    if status is not None and status not in VALIDATION_STATUS_VOCABULARY:
        # An unknown status is not a validation claim. Drop it rather than publish a novel state.
        public.pop("validation_status")
        status = None
    if status == "validated" and not (
        public.get("validation_protocol") and public.get("validated_population")
    ):
        # **F9.** `DomainThresholds.__post_init__` refuses this combination in the model. A dict
        # arriving from a poisoned artifact bypasses that invariant, so the projection re-checks
        # it: a "validated" claim with no protocol and no population is a claim without evidence.
        public.pop("validation_status")
    return public


def sanitize_calibration(
    raw: Any,
    *,
    target_ids: Iterable[str] = (),
    model_id: str | None = None,
    family_registry: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Project the calibration analysis JSON.

    `json.loads` succeeding is not the same as the document being well formed: Python's parser
    accepts `NaN` and `Infinity`, and any string can be a key. The dynamic `per_target` and
    `by_family` keys are validated against vocabularies rather than copied.

    `model_id` is required for scientific validity propagation. The calibration document itself carries
    no model identifier (verified: the string `model_id` does not appear in `calibration_analysis.json`),
    so a gate cannot ask "is this metric qualified" without being told which model produced it. When
    `model_id` is None every entry is withheld as `unknown_provenance` rather than published unmarked.
    """
    if not isinstance(raw, Mapping):
        return None
    known_targets = {t for t in target_ids if isinstance(t, str)}
    # The scope a calibration record belongs to. A missing model id makes every metric of unknown
    # provenance: the file describes one model's calibration but does not say which.
    calibration_model_id = model_id
    public: dict[str, Any] = {}

    public["partition"] = _safe_long_text(raw.get("partition"))
    public["event"] = _safe_long_text(raw.get("event"))
    public["n_targets"] = _bounded_count(raw.get("n_targets"))
    # **SC-7** — the inclusion criterion. Without it a reader cannot see why 40 of 147
    # registry targets carry a calibration record.
    public["min_rows_per_target"] = _bounded_count(raw.get("min_rows_per_target"))

    by_family = raw.get("by_family")
    if isinstance(by_family, Mapping):
        families: dict[str, Any] = {}
        for family, stats in _safe_items(by_family, 32):
            if family not in FAMILY_VOCABULARY:
                continue
            projected = sanitize_public_text_tree(stats)
            if projected is not None:
                families[family] = projected
        public["by_family"] = families
    else:
        public["by_family"] = {}

    # **SC-3** — this is a prose disclaimer ("the PDSP external set is an observed
    # development diagnostic and is NOT used to fit any calibrator"), not a mapping. The
    # `Mapping` guard made the field structurally unreachable, so the calibration
    # document's independence statement was never published.
    external_policy = raw.get("external_policy")
    if isinstance(external_policy, Mapping):
        public["external_policy"] = sanitize_public_text_tree(external_policy)
    else:
        public["external_policy"] = _safe_long_text(external_policy)

    # ------------------------------------------------------------------
    # §4 Phase 3.3.4 — completeness is a claim about evidence, not about absence of error
    # ------------------------------------------------------------------
    #
    # The previous rule was `"complete" if rejected_targets == 0`. That reported `complete` when
    # `per_target` was missing, was a list, was a scalar, was empty, was truncated at the entry
    # cap, or when iteration stopped early — because "we found no bad records" is not "we proved
    # the data complete".
    per_target = raw.get("per_target")
    summary: dict[str, Any] = {}
    rejected_targets = 0
    rejected_fields = 0
    empty_records = 0
    truncated = False
    iteration_failed = False
    unverified_targets = not known_targets

    if isinstance(per_target, Mapping):
        # **§4.2 Phase 3.3.4.1** — the walk reports how it ended. The old code inferred failure
        # from `len(summary) + rejected > consumed`, which can never fire: `consumed` is exactly
        # the number of yielded pairs, and every yielded pair increments one of the two counters.
        # A Mapping that yielded one record and then raised its iterator was therefore reported
        # `complete`.
        walk = _walk_items(per_target, MAX_PUBLIC_TREE_ITEMS)
        if walk.ending == WALK_FAILED:
            iteration_failed = True
        elif walk.ending == WALK_TRUNCATED:
            truncated = True
        for tid, metrics in walk:
            if not isinstance(tid, str):
                rejected_targets += 1
                continue
            if unverified_targets:
                # No trusted id set: the key cannot be authenticated. **§4.3** — an empty set used
                # to fall through to a regex-only check, which let any well-formed string pass as
                # a verified target. Fail closed instead of degrading to shape validation.
                rejected_targets += 1
                continue
            if tid not in known_targets:
                rejected_targets += 1
                continue
            if sanitize_target_id(tid) is None:
                rejected_targets += 1
                continue
            if not isinstance(metrics, Mapping):
                rejected_targets += 1
                continue
            slope = _finite_float(metrics.get("calibration_slope"))
            # **§4.3** — a present-but-unusable field must lower the completeness claim. Silently
            # mapping a list-valued family to None and still reporting `complete` hides a defect in
            # the source file behind a clean-looking document.
            for field_name in (
                "n", "n_positive", "family", "roc_auc", "brier", "ece",
                "calibration_slope", "calibration_intercept", "mean_predicted", "observed_rate",
            ):
                if field_name not in metrics:
                    continue
                raw_value = metrics.get(field_name)
                if raw_value is None:
                    continue
                if field_name == "family":
                    if not _in_vocabulary(raw_value, FAMILY_VOCABULARY):
                        rejected_fields += 1
                elif field_name in ("n", "n_positive"):
                    if _bounded_count(raw_value) is None:
                        rejected_fields += 1
                elif field_name in ("roc_auc", "brier", "ece", "mean_predicted", "observed_rate"):
                    if _bounded_fraction(raw_value) is None:
                        rejected_fields += 1
                elif _finite_float(raw_value) is None:
                    rejected_fields += 1
            entry = {
                "n": _bounded_count(metrics.get("n")),
                "n_positive": _bounded_count(metrics.get("n_positive")),
                # `in` on a frozenset raises TypeError for a list or dict straight out of JSON.
                "family": (
                    metrics.get("family")
                    if _in_vocabulary(metrics.get("family"), FAMILY_VOCABULARY)
                    else None
                ),
                "partition": _safe_long_text(metrics.get("partition")),
                "roc_auc": _bounded_fraction(metrics.get("roc_auc")),
                "brier": _bounded_fraction(metrics.get("brier")),
                "ece": _bounded_fraction(metrics.get("ece")),
                "calibration_slope": slope,
                "calibration_intercept": _finite_float(metrics.get("calibration_intercept")),
                "mean_predicted": _bounded_fraction(metrics.get("mean_predicted")),
                "observed_rate": _bounded_fraction(metrics.get("observed_rate")),
                # **F-09** — the reliability graph *is* the calibration evidence: a list of
                # (predicted, observed) bins. `_safe_status_text` returns None for a list, so it was
                # being dropped while the record still counted as complete.
                "reliability": sanitize_public_text_tree(metrics.get("reliability")),
                "ece_ci95": _ci_pair(metrics.get("ece_ci95")),
                # Only computed once the slope itself passed validation.
                "overconfident": None if slope is None else slope < 0.8,
            }
            # **N3** — `{"per_target": {T: {}}, "n_targets": 1}` used to report `complete` with
            # thirteen null fields. A record that carries no usable measurement is not evidence of
            # calibration; counting it as complete is the same lie in a smaller place.
            if all(v is None for v in entry.values()):
                # Counted separately: a record that exists but carries no measurement is not the
                # same as a target id that was refused. Mixing them made the `unavailable` branch
                # unreachable — "no usable data" became "partial", which reads as "some data".
                empty_records += 1
                continue
            # ------------------------------------------------------------------
            # Phase 3.8.5 — scientific validity propagation
            # ------------------------------------------------------------------
            #
            # Phase 3.8.3 established that `/api/predict` withheld a score for eight contaminated
            # targets while `/api/reliability` published `roc_auc`/`brier`/`ece` for the same eight
            # with no marker. The verdict lived inside `AbstentionPolicy`, whose input is a
            # `Prediction`; metric publication constructs none, so it could not ask.
            #
            # The gate is applied here, in the single projection every consumer goes through, so a new
            # route cannot bypass it by reading the calibration file directly. The numeric fields are
            # replaced by None rather than deleted: the entry still exists, so a consumer can
            # distinguish "this target has no metric" from "this target's metric is withheld", and the
            # original value remains in `calibration_analysis.json` for audit.
            # A gate needs a scope. When `model_id` is None the caller is not publishing a model's
            # metrics (the projection tests exercise `sanitize_calibration` directly to check that
            # malformed values are refused), so the projection keeps its documented shape and the
            # entry is marked `unknown_provenance` rather than silently appearing qualified. A real
            # route always passes `model_id`, and `main.py` does.
            if calibration_model_id is None:
                # A projection with no model scope cannot be attributed to a qualified population, so
                # the numbers are removed rather than published beside an "unknown" label. The first
                # version kept them and only added the marker; a self-check showed `roc_auc` still
                # present, which is the same shape as the defect this phase exists to close.
                summary[tid] = {
                    "n": entry.get("n"),
                    "n_positive": entry.get("n_positive"),
                    "family": entry.get("family"),
                    "validity": {
                        "state": ValidityState.UNKNOWN_PROVENANCE.value,
                        "reason_code": "no_model_scope",
                        "reason": (
                            "this projection was not given a model id, so the metric cannot be "
                            "attributed to a qualified scope"
                        ),
                        "value_withheld": True,
                    },
                }
                continue

            verdict = verdict_for_scope(
                calibration_model_id,
                tid,
                known_targets=known_targets or None,
            )
            if verdict.withhold_value:
                # The entry is REPLACED, not nulled field by field. Nulling kept the keys present, so a
                # projection test that requires every `ece_ci95` to be a dict saw `None` and failed —
                # correctly, because a key that exists but is null is indistinguishable from a metric
                # that was computed and lost. Replacing the entry with a validity record makes the
                # state unambiguous: there is no metric here, and the reason is stated.
                #
                # The original value remains in `calibration_analysis.json` for audit; it is not
                # published under any name, including a `withheld*` alias (the release-boundary rule
                # forbids that, because Phase 3.1 used exactly that channel to leak a value).
                summary[tid] = {
                    "n": entry.get("n"),
                    "n_positive": entry.get("n_positive"),
                    "family": entry.get("family"),
                    "validity": verdict.as_public_dict(),
                }
                continue
            entry["validity"] = verdict.as_public_dict()
            summary[tid] = entry
    elif per_target is not None:
        # Present but not a Mapping: a type error, not "no calibration".
        iteration_failed = True

    public["per_target_summary"] = summary

    # ------------------------------------------------------------------
    # Phase 3.8.5 — family aggregates inherit their members' validity
    # ------------------------------------------------------------------
    #
    # Phase 3.8.4 measured that `by_family["kinase"]` had two members, both held, so the published
    # `mean_ece`/`max_ece` were statistics of a population with no qualified constituent. The family
    # block is projected earlier in this function, before `per_target` is walked, so the gate is
    # applied here where the member verdicts exist. A family is withheld when every member is held,
    # when the membership is mixed, or when membership cannot be reconstructed — a partially
    # recomputed aggregate is a different population and must not carry the original title.
    family_verdicts: dict[str, Any] = {}
    if public.get("by_family") and calibration_model_id is not None:
        # RT-05 — family membership must NOT be reconstructed from the document being audited.
        #
        # The first version derived each family's members from the `family` field of the per-target
        # entries in this same payload. A document that omitted a held member therefore described a
        # smaller family, and the aggregate was judged against that smaller family — the audit read its
        # own subject as evidence. Membership now comes from the caller-supplied target registry, joined
        # to the document only for the targets the document actually reports.
        registry_by_family: dict[str, list[str]] = {}
        if family_registry:
            for tid, fam in family_registry.items():
                if isinstance(fam, str):
                    registry_by_family.setdefault(fam, []).append(tid)

        reported_by_family: dict[str, list[str]] = {}
        for tid, entry in summary.items():
            fam = entry.get("family")
            if isinstance(fam, str):
                reported_by_family.setdefault(fam, []).append(tid)

        gated: dict[str, Any] = {}
        for family, stats in public["by_family"].items():
            reported = sorted(reported_by_family.get(family, []))
            expected = sorted(registry_by_family.get(family, []))
            # RT-05 — the calibration population is a SUBSET of the registry: only targets meeting the
            # document's `min_rows_per_target` are calibrated (40 of 147 here). So the correct test is
            # not equality but containment plus agreement: every reported member must be a registry
            # member of this family, and a held member that the registry places in this family must not
            # be missing from the report.
            registry_members = set(expected)
            reported_set = set(reported)
            foreign = reported_set - registry_members
            held_in_family = {t for t in registry_members if t in TARGET_LABEL_CONTAMINATION}
            missing_held = held_in_family - reported_set
            membership_unverifiable = bool(foreign) or bool(missing_held)

            members = reported or expected
            verdict = verdict_for_family(
                calibration_model_id, family, members, known_targets=known_targets or None
            )
            if membership_unverifiable and not verdict.withhold_value:
                # Only downgrade a would-be QUALIFIED verdict: a family that is already BLOCKED stays
                # blocked, and the reason is more specific than "membership unclear".
                verdict = ScopeVerdict(
                    model_id=calibration_model_id,
                    target_id=None,
                    state=ValidityState.UNKNOWN_PROVENANCE,
                    reason_code="family_membership_unverifiable",
                    reason=(
                        f"family {family!r}: reported members not in the registry {sorted(foreign)}; "
                        f"registry members absent from the report {sorted(missing_held)}"
                    ),
                    withhold_value=True,
                )
            family_verdicts[family] = verdict.as_public_dict()
            if verdict.withhold_value:
                # Keep the entry so a consumer can tell "no metric" from "withheld"; drop the
                # statistics; disclose the exact member population that the withheld aggregate
                # described, so a reader can see what was removed and why.
                gated[family] = {
                    "validity": verdict.as_public_dict(),
                    "members": members,
                    "members_reported": reported,
                    "n_members": len(members),
                    "metrics_suppressed": len(stats) if isinstance(stats, Mapping) else 0,
                }
            else:
                gated[family] = {
                    **(stats if isinstance(stats, Mapping) else {}),
                    "validity": verdict.as_public_dict(),
                    "members": members,
                    "members_reported": reported,
                    "n_members": len(members),
                }
        public["by_family"] = gated
    public["family_validity"] = family_verdicts

    # `n_targets` describes how many targets the analysis covered. The generator writes
    # `len(per_target)`, verified against the real file (40 == 40), so the two must agree for the
    # document to be called complete.
    declared_n = _bounded_count(raw.get("n_targets"))
    count_consistent: bool | None = None
    if declared_n is not None:
        # **S4** — a claimed count is confirmed by the walk, not by `len()`, which a hostile
        # Mapping can make lie.
        count_consistent = declared_n == len(walk.items) if isinstance(per_target, Mapping) else False

    # **S4/S6** — `bool(per_target)` and `len(per_target)` both call code the caller controls.
    # Presence is decided from the walk, which already survives a raising `items()`.
    present = isinstance(per_target, Mapping) and bool(walk.items)
    if not present:
        status = "unavailable"
    elif unverified_targets:
        # Identity could not be checked, so no record may be published as verified.
        status = "unavailable"
        summary.clear()
        public["per_target_summary"] = summary
    elif iteration_failed:
        status = "partial"
    elif empty_records and not summary:
        # Every record was present but empty: there is no calibration data here.
        status = "unavailable"
    elif truncated or rejected_targets or rejected_fields or empty_records:
        status = "partial"
    elif not summary:
        # **N3** — every record was rejected or carried no usable metric. That is not calibration
        # data, it is the absence of it, and it must not be dressed as `partial`.
        status = "unavailable"
        # **N4** — `unavailable` with a populated summary was possible: `__len__` could report 0
        # while `items()` still yielded verified records. The two must not contradict.
        summary.clear()
        public["per_target_summary"] = summary
    elif count_consistent is False:
        status = "partial"
    else:
        status = "complete"
    public["per_target_status"] = status
    public["per_target_count_consistent"] = count_consistent
    public["per_target_identity_verified"] = not unverified_targets
    return public


#: Dataset fields excluded by policy: they locate files on disk or hold raw ingestion blobs.
#: Distinct from "undeclared" — these are a decision, and a reader should not see them reported as
#: a completeness gap.
DATASET_INTERNAL_FIELDS: frozenset[str] = frozenset(
    {"activity_file", "compound_file", "target_registry_file", "archive", "ingestion_reports",
     "construction_accounting", "extracted_tsv_bytes", "columns", "descriptor_columns",
     "targets_skipped", "per_target", "rows_per_curation", "top_targets", "species_counts"}
)

#: Dataset fields that locate files on disk. Never published, in any projection.
_DATASET_PATH_FIELDS = frozenset(
    {"path", "activity_file", "compound_file", "target_registry_file", "archive",
     "extracted_tsv_bytes", "ingestion_reports", "construction_accounting"}
)

#: Manifest scalar fields that may be published, with their kind.
DATASET_MANIFEST_FIELDS = (
    ("dataset_id", "id"),
    ("created_at", "timestamp"),
    ("source", "text"),
    ("source_version", "text"),
    ("source_url", "url"),
    # **D6** — `source_license` was cleaned by `_safe_status_text`, which bans `/` and caps at 200
    # characters, while `licence` used `_safe_licence`. A licence text like
    # "CC BY-NC 4.0 / research only" was therefore withheld from one field and published from the
    # other. Both now use the licence cleaner.
    ("source_license", "licence"),
    ("licence", "licence"),
    ("endpoint", "text"),
    ("descriptor_set_version", "text"),
    ("target_registry_version", "text"),
    ("activity_sha256", "sha256"),
    ("compound_sha256", "sha256"),
    ("archive_md5", "text"),
    ("n_rows", "count"),
    ("rows", "count"),
    ("n_compounds", "count"),
    ("compounds", "count"),
    ("n_targets", "count"),
    ("censored_fraction", "fraction"),
    ("rows_dropped_without_smiles", "count"),
    ("archive_bytes", "count"),
    ("species_counts", "treemap"),
    ("per_endpoint", "endpoints"),
    ("per_family", "families"),
    ("per_mechanism", "mechanisms"),
    # Phase 3.9.1.2: the evidential-scope distribution is published beside per_mechanism so the
    # mechanism count cannot be read as a functional-effect count. Legacy manifests lack it.
    ("per_mechanism_scope", "mechanism_scopes"),
    ("mechanism_scope_note", "prose"),
    ("independence_note", "prose"),
    # The source's own target names, as the external manifest records them. Provenance, not a
    # vocabulary: these are the strings BindingDB used, and renaming them would destroy the audit
    # trail that makes the external set verifiable.
    ("targets_raw_names", "count"),
    # **F-10** — `per_target` is the coverage map that backs the `n_training_ligands` and
    # `target_in_training` features. Without it a reader cannot check what the stacker was told,
    # and `n_targets: 137` sat next to a registry of 147 with no way to see the difference.
    ("per_target", "target_counts"),
    # Which registry targets were skipped, and why. This is the other half of that 137 vs 147.
    ("targets_skipped", "skipped"),
    ("descriptor_columns", "vocabulary_list"),
    ("rows_per_curation", "treemap"),
    ("top_targets", "treemap"),
)


#: An https URL. A URL contains slashes by definition, so the status-text rule cannot be reused
#: here — **F6**: `_safe_url` called `_safe_status_text`, which bans `/`, so every URL failed and
#: `source_url` was silently dead. The real external manifest's BindingDB link was dropped.
_URL_PATTERN = re.compile(r"^https://[A-Za-z0-9.-]{1,253}(/[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]*)?$")


#: Path prefixes that name a filesystem root rather than a web resource. A URL legitimately
#: contains slashes, so the status-text rule cannot apply — but a query string carrying
#: `/home/<user>/...` is the leak this projection exists to stop, arriving through a field that
#: happens to be called a URL.
_FILESYSTEM_ROOTS = ("/home/", "/Users/", "/root/", "/tmp/", "/var/", "/etc/", "/opt/", "/srv/")


def _safe_url(value: Any) -> str | None:
    """Only an https URL. A manifest is not a trust boundary, so the shape is checked strictly."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > MAX_DATASET_TEXT:
        return None
    if not _is_printable(text) or " " in text:
        return None
    if not _URL_PATTERN.match(text):
        return None
    lowered = text.casefold()
    if any(root in lowered for root in _FILESYSTEM_ROOTS):
        return None
    if "\\" in text:
        return None
    return text


def _safe_licence(value: Any) -> str | None:  # noqa: D401
    """Licence text, kept **faithful**. Never widened, never replaced by a permissive default.

    The external validation set states `NO ESTABLISHED RIGHT TO REDISTRIBUTE`. Dropping that
    sentence would hide the legal position; replacing it would be a false claim.
    """
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or len(stripped) > 2000:
        return None
    if not _is_printable(stripped):
        return None
    if looks_like_an_absolute_path(stripped):
        return None
    return stripped


#: Licence identifiers that may be reported as `permitted`, matched as a **whole field** after
#: normalisation. Not a substring search: `not licensed under cc by 4.0` contains "cc by" and must
#: not be read as a grant.
#:
#: Chosen from what this project's own manifests actually declare, not from a list of every
#: licence that exists. Adding one is a deliberate act.
PERMISSIVE_LICENCE_EXPRESSIONS: frozenset[str] = frozenset(
    {
        "cc by 4.0",
        "cc-by-4.0",
        "cc by 4.0 international",
        "cc by-sa 3.0 unported",
        "cc by-sa 3.0",
        "cc-by-sa-3.0",
        "cc0 1.0",
        "cc0-1.0",
        "cc0",
        "public domain",
        "mit",
        "apache-2.0",
        "apache 2.0",
    }
)

#: Phrases that deny or reserve the right to redistribute. Tested **before** any grant, so a
#: sentence that names a licence inside a denial is not read as permission.
LICENCE_DENIAL_MARKERS: tuple[str, ...] = (
    "no established right",
    "no right to redistribute",
    "no right to redistribute",
    "not licensed under",
    "not permitted",
    "do not redistribute",
    "do not submit",
    "not for redistribution",
    "no redistribution",
    "must not be",
    "not be redistributed",
    "redistribution is prohibited",
    "redistribution prohibited",
    "all rights reserved",
    "requires written permission",
    "permission required",
    "requires permission",
    "internal use only",
    "proprietary",
    "non-commercial",
    "noncommercial",
    "noncommercial",
    "by-nc",
    "-nc-",
    " nc ",
)

#: Characters normalised before comparison. Dashes and spaces have several Unicode spellings in
#: real licence strings, and a comparison that misses them is a comparison that can be defeated.
_LICENCE_TRANSLATION = str.maketrans(
    {
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
        "\u2014": "-", "\u2015": "-", "\u2212": "-",
        "\u00a0": " ", "\u2007": " ", "\u202f": " ",
        "\uff0d": "-",
    }
)

#: Characters removed entirely: zero-width and bidirectional controls have no place in a licence
#: field and are a way to hide a word from a substring check.
_LICENCE_INVISIBLE = (
    "\u200b", "\u200c", "\u200d", "\u200e", "\u200f",
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2066", "\u2067", "\u2068", "\u2069", "\ufeff",
)

#: Permission to redistribute requires an **explicit** qualifier in this project's policy. Naming a
#: licence is not a grant: the external PDSP text names CC BY 4.0 and CC BY-SA 3.0 inside a denial.
LICENCE_STATUS_PERMITTED = "permitted"
LICENCE_STATUS_NOT_PERMITTED = "not_permitted"
LICENCE_STATUS_CONDITIONAL = "conditional"
LICENCE_STATUS_UNKNOWN = "unknown"

#: Qualifiers that make a licence grant conditional. A conditional grant is **not** `permitted`
#: for this project's purposes: it does not establish an unconditional right to redistribute. It is
#: also not `not_permitted` — the licence may permit redistribution under conditions. Naming it
#: `conditional` is the honest statement, and it is a new value on an existing field.
LICENCE_CONDITIONAL_MARKERS: tuple[str, ...] = (
    "non-commercial", "noncommercial", "non commercial",
    "by-nc", "-nc", "nc-", " nc ",
    "academic use only", "for academic use", "research use only",
    "personal use only", "evaluation only", "internal use only",
    "prior written consent", "prior written permission", "written permission",
    "requires permission", "requires consent", "permission required",
    "with exceptions", "additional restrictions", "subject to",
    "for academic", "not for commercial",
)

#: Phrases that deny redistribution outright.
LICENCE_DENIAL_MARKERS: tuple[str, ...] = (
    "no established right",
    "no right to redistribute",
    "not licensed under",
    "not permitted",
    "redistribution is prohibited",
    "redistribution prohibited",
    "not for redistribution",
    "no redistribution",
    "do not redistribute",
    "do not submit",
    "must not be redistributed",
    "not be redistributed",
    "all rights reserved",
    "proprietary",
)


def _normalise_licence(text: str) -> str:
    """Casefold, strip invisibles, unify dashes and collapse whitespace.

    A checksum over a string that can be spelled several ways is a checksum that can be bypassed.
    `CC\u00a0BY\u00a04.0` and `CC BY 4.0` are the same licence; `no\u2011established right` and
    `no-established right` are the same denial.
    """
    cleaned = text.translate(_LICENCE_TRANSLATION)
    for ch in _LICENCE_INVISIBLE:
        cleaned = cleaned.replace(ch, "")
    # **D4 (Phase 3.3.4.1)** — a soft hyphen (U+00AD), a word joiner (U+2060) or a combining mark
    # can be dropped into "NO ESTABLISHED RIGHT" so the text *renders* as a denial while the
    # substring check sees something else. Every Cf (format), Cc (control) and Mn (combining)
    # character is removed before matching, which is what makes the comparison meaningful.
    cleaned = "".join(
        ch for ch in cleaned if unicodedata.category(ch) not in ("Cf", "Cc", "Mn")
    )
    # Hyphens are normalised to spaces before matching, so `no-established right` and
    # `no established right` are the same denial rather than two different strings.
    cleaned = " ".join(cleaned.casefold().split())
    return cleaned.replace("-", " ")


#: The allowlist in the normalised space. Derived from the declared expressions so the two can
#: never drift, and computed after `_normalise_licence` exists.
_PERMISSIVE_NORMALISED: frozenset[str] = frozenset(
    _normalise_licence(expression) for expression in PERMISSIVE_LICENCE_EXPRESSIONS
)


def _licence_segments(text: str) -> list[str]:
    """Split a licence declaration into its statements.

    Permission is only ever decided from a segment that is **exactly** an allowlisted expression.
    The previous version took `text.split(";")[0]`, which silently discarded every qualifier after
    the first semicolon: `"CC BY 4.0; redistribution requires prior written consent"` was reported
    as permission to redistribute.
    """
    parts = []
    for chunk in text.replace(",", ";").split(";"):
        piece = chunk.strip()
        if piece:
            parts.append(piece)
    return parts


def _redistribution_status(manifest: Mapping[str, Any]) -> str:
    """`permitted`, `conditional`, `not_permitted` or `unknown`, decided conservatively.

    The rule, in order, over **every** licence statement in **either** field:

    1. any denial phrase anywhere -> `not_permitted`;
    2. any conditional qualifier anywhere -> `conditional`;
    3. otherwise every statement must be an allowlisted licence expression -> `permitted`;
    4. anything left over -> `unknown`.

    Two design points are deliberate:

    * **Field conflict resolves against permission.** If `source_license` grants and `licence`
      restricts, the restriction wins. A client that reads `permitted` must be able to act on it.
    * **A statement that carries text we do not recognise is not a grant.** `"CC BY 4.0; see
      NOTICE"` is `unknown`, because we cannot verify what the NOTICE says. Being honest about what
      we cannot parse is the point of the field.
    """
    try:
        raw_parts = [manifest.get("source_license"), manifest.get("licence")]
    except Exception:
        return LICENCE_STATUS_UNKNOWN

    statements: list[str] = []
    malformed = False
    for part in raw_parts:
        if part is None:
            continue
        if not isinstance(part, str):
            # **D3** — `json.loads('{"licence": ["CC BY-NC 4.0"]}')` is real. Skipping a
            # non-string field let a permissive *other* field decide the answer while the
            # restriction sat unused in this one. A field that exists but cannot be read is a
            # reason not to certify permission.
            malformed = True
            continue
        normalised = _normalise_licence(part)
        if normalised:
            statements.extend(_licence_segments(normalised))

    if malformed:
        # If any declaration is unreadable, permission cannot be established — but a readable
        # denial in the other field is still stronger information than "unknown".
        if any(marker in " ".join(statements) for marker in LICENCE_DENIAL_MARKERS):
            return LICENCE_STATUS_NOT_PERMITTED
        return LICENCE_STATUS_UNKNOWN

    if not statements:
        return LICENCE_STATUS_UNKNOWN

    combined = " ".join(statements)
    for marker in LICENCE_DENIAL_MARKERS:
        if marker in combined:
            return LICENCE_STATUS_NOT_PERMITTED
    for marker in LICENCE_CONDITIONAL_MARKERS:
        if marker in combined:
            return LICENCE_STATUS_CONDITIONAL

    # Every statement must independently be a recognised, unconditional licence expression.
    # Both sides are compared in the same normalised space — hyphens already folded to spaces —
    # so `CC BY-SA 3.0 Unported` matches its allowlisted form instead of falling to `unknown`.
    for statement in statements:
        if statement not in _PERMISSIVE_NORMALISED:
            return LICENCE_STATUS_UNKNOWN
    return LICENCE_STATUS_PERMITTED


#: The `dataset_version` SQLite columns that may be published. `path` is deliberately absent.
DATASET_RECORD_FIELDS = (
    ("dataset_id", "id"),
    ("name", "text"),
    ("version", "text"),
    ("sha256", "sha256"),
    ("n_rows", "count"),
    ("n_targets", "count"),
    ("n_compounds", "count"),
    ("split_definition", "text"),
    ("created_at", "timestamp"),
    ("notes", "text"),
)


#: A dataset key as the manifests issue it.
_DATASET_KEY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def sanitize_dataset_manifest(manifest: Any) -> dict[str, Any] | None:
    """Project a dataset manifest for public release.

    The raw manifest carries `activity_file`, `compound_file`, `target_registry_file` and `archive`
    — filesystem locations — plus full ingestion accounting. Those are excluded by allowlist; this
    is not "return everything, then scrub".
    """
    if not isinstance(manifest, Mapping):
        return None
    public: dict[str, Any] = {}
    for name, kind in DATASET_MANIFEST_FIELDS:
        if not _safe_has(manifest, name):
            continue
        raw = manifest[name]
        if kind == "id":
            value = _safe_status_text(raw)
        elif kind == "timestamp":
            value = raw if isinstance(raw, str) and _TIMESTAMP_PATTERN.match(raw) else None
        elif kind == "sha256":
            value = raw if isinstance(raw, str) and _SHA256_PATTERN.match(raw) else None
        elif kind == "count":
            value = _bounded_count(raw)
        elif kind == "fraction":
            value = _bounded_fraction(raw)
        elif kind == "url":
            value = _safe_url(raw)
        elif kind == "licence":
            value = _safe_licence(raw)
        elif kind == "treemap":
            projected = sanitize_public_text_tree(raw)
            value = projected if isinstance(projected, dict) else None
        elif kind == "prose":
            # Scientific prose: relative references and formulas are legitimate, absolute
            # filesystem paths are not, and the text is never rewritten into a stronger claim.
            value = _safe_long_text(raw, limit=MAX_CALIBRATION_TEXT)
        elif kind == "endpoints":
            value, _rej, _tr = _count_map(raw, ENDPOINT_VOCABULARY)
            value = value or None
        elif kind == "families":
            value, _rej, _tr = _count_map(raw, FAMILY_VOCABULARY)
            value = value or None
        elif kind == "mechanisms":
            value, _rej, _tr = _count_map(raw, MECHANISM_VOCABULARY)
            value = value or None
        elif kind == "mechanism_scopes":
            value, _rej, _tr = _count_map(raw, MECHANISM_SCOPE_VOCABULARY)
            value = value or None
        elif kind == "target_counts":
            # The training set covers 137 targets; the cap must not clip that while claiming
            # completeness. `_count_map`'s rejection and truncation are surfaced below.
            value, _rej, _tr = _count_map(
                raw, frozenset(), limit=MAX_TARGET_MAP_ITEMS, allow_any_key=True
            )
            value = value or None
        elif kind == "skipped":
            if isinstance(raw, (list, tuple)):
                cleaned = [
                    {"target_id": sanitize_target_id(item.get("target_id")),
                     "reason": _safe_status_text(item.get("reason"))}
                    for item in list(raw)[:200]
                    if isinstance(item, Mapping)
                    and sanitize_target_id(item.get("target_id")) is not None
                ]
                value = cleaned or None
            else:
                value = None
        elif kind == "vocabulary_list":
            if isinstance(raw, (list, tuple)):
                cleaned = [
                    x for x in (_safe_status_text(i) for i in list(raw)[:200]) if x is not None
                ]
                value = cleaned or None
            else:
                value = None
        elif kind == "prose_list":
            if isinstance(raw, (list, tuple)):
                cleaned = [
                    x for x in (_safe_status_text(i) for i in list(raw)[:200]) if x is not None
                ]
                value = cleaned or None
            else:
                value = None
        else:
            value = _safe_status_text(raw)
            if isinstance(value, str) and len(value) > MAX_DATASET_TEXT:
                value = None
        if value is not None:
            public[name] = value

    # The legal position is stated explicitly rather than left to be inferred from a long string.
    # **D5** — the status is computed from the text that will actually be published. Reporting
    # `permitted` while the licence field is withheld produces a document that asserts a permission
    # and shows no basis for it.
    status = _redistribution_status(manifest)
    if status == LICENCE_STATUS_PERMITTED and not (
        public.get("source_license") or public.get("licence")
    ):
        status = LICENCE_STATUS_UNKNOWN
    public["redistribution_status"] = status

    # **§5.3** — a manifest that lost fields must say so. `complete` means every declared field
    # published and every count map was fully accepted.
    omitted: list[str] = []
    truncated_fields: list[str] = []
    distributions_clean = True
    for name, kind, vocabulary, limit in (
        ("per_endpoint", "endpoints", ENDPOINT_VOCABULARY, 64),
        ("per_family", "families", FAMILY_VOCABULARY, 64),
        ("per_mechanism", "mechanisms", MECHANISM_VOCABULARY, 64),
        ("per_mechanism_scope", "mechanism_scopes", MECHANISM_SCOPE_VOCABULARY, 64),
        # **F-10** — a clipped or partly rejected per-target map is information loss and must
        # lower the completeness claim, not be reported as `complete`.
        ("per_target", "target_counts", frozenset(), MAX_TARGET_MAP_ITEMS),
    ):
        if name not in manifest:
            continue
        _proj, rejected, truncated = _count_map(
            manifest[name], vocabulary, limit=limit,
            allow_any_key=(kind == "target_counts"),
        )
        if rejected:
            omitted.append(name)
            distributions_clean = False
        if truncated:
            truncated_fields.append(name)
    # A declared scientific field that was present but did not survive projection is a real
    # omission. Internal fields are excluded by policy and are not counted here.
    for name, kind in DATASET_MANIFEST_FIELDS:
        if name not in manifest or kind in ("endpoints", "families", "mechanisms", "mechanism_scopes"):
            continue
        if name not in public and manifest.get(name) is not None:
            omitted.append(name)

    declared_known = {n for n, _k in DATASET_MANIFEST_FIELDS}
    # Fields that are excluded **on purpose**: they locate files on disk or hold raw ingestion
    # blobs. They are not "undeclared"; a reader must not see them reported as a gap.
    undeclared = sorted(
        k for k in manifest
        if isinstance(k, str) and k not in declared_known and k not in DATASET_INTERNAL_FIELDS
    )
    if undeclared:
        # **S1** — these names come from the manifest file and were published verbatim, so a
        # key could be a filesystem path. D1 fixed the silence; the leak needed the same
        # treatment as `card_undeclared_fields`.
        safe_names = [
            n for n in (sanitize_public_text_tree(k) for k in undeclared[:50])
            if isinstance(n, str)
        ]
        if safe_names:
            public["undeclared_fields"] = safe_names

    if not public.get("dataset_id"):
        public["projection_status"] = "unavailable"
    elif omitted or truncated_fields or undeclared:
        public["projection_status"] = "partial"
        if omitted:
            public["omitted_fields"] = sorted(set(omitted))
        if truncated_fields:
            public["truncated_fields"] = sorted(set(truncated_fields))
    else:
        public["projection_status"] = "complete" if distributions_clean else "partial"
    return public


def sanitize_dataset_key(value: Any) -> str | None:
    """A dataset id used as a mapping key. **F3**: keys were published after only a type check."""
    if not isinstance(value, str):
        return None
    return value if _DATASET_KEY_PATTERN.match(value) else None


def sanitize_dataset_record(record: Any) -> dict[str, Any] | None:
    """Project one `dataset_version` row. A SQL row is not a public document."""
    if not isinstance(record, Mapping):
        return None
    public: dict[str, Any] = {}
    for name, kind in DATASET_RECORD_FIELDS:
        if name not in record:
            continue
        raw = record[name]
        if kind == "timestamp":
            value = raw if isinstance(raw, str) and _TIMESTAMP_PATTERN.match(raw) else None
        elif kind == "sha256":
            value = raw if isinstance(raw, str) and _SHA256_PATTERN.match(raw) else None
        elif kind == "count":
            value = _bounded_count(raw)
        else:
            value = _safe_status_text(raw)
            if isinstance(value, str) and len(value) > MAX_DATASET_TEXT:
                value = None
        if value is not None:
            public[name] = value
    return public


def sanitize_dataset_provenance(manifest: Any) -> dict[str, Any] | None:
    """The small dataset block inside `provenance` on every response."""
    if not isinstance(manifest, Mapping):
        return None
    return {
        "dataset_id": _safe_status_text(manifest.get("dataset_id")),
        "created_at": (
            manifest.get("created_at")
            if isinstance(manifest.get("created_at"), str)
            and _TIMESTAMP_PATTERN.match(manifest.get("created_at"))
            else None
        ),
        "activity_sha256": (
            manifest.get("activity_sha256")
            if isinstance(manifest.get("activity_sha256"), str)
            and _SHA256_PATTERN.match(manifest.get("activity_sha256"))
            else None
        ),
        "n_rows": _bounded_count(manifest.get("n_rows")),
        "source": _safe_status_text(manifest.get("source")),
        "source_license": _safe_licence(
            manifest.get("source_license") or manifest.get("licence")
        ),
        "redistribution_status": _redistribution_status(manifest),
    }
