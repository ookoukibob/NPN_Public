"""The one place a `Prediction` becomes a response payload.

Why this module exists
----------------------
The abstention policy was enforced in exactly one route — `/api/predict` — through a private
helper in `api/main.py`. Every other route that touched a prediction bypassed it: `/api/profile`
passed raw `Prediction` objects into `build_profile`, which serialised them with
`Prediction.to_dict()`, so a score the policy had withheld was returned in full through the
profile workflow, which is the *primary* user-facing path. `/api/report` re-derived its own
table from `p.score`. `/api/profile`'s mechanism edges embedded `pred.score` as edge evidence.

That is not a missing call site, it is a structural defect: "apply the policy" was an optional
step that every new route had to remember. This module makes it unavoidable by being the only
sanctioned serialiser. A route that wants a prediction dict calls `serialize`; a route that
does not is now the anomaly, and `tests/test_policy_consistency.py` fails if any route in the
app emits a prediction dict without an `"abstention"` key.

Two serialisations, one decision (Phase 3.2 §4)
----------------------------------------------
    serialize(p)        -> the normal response. No withheld number anywhere in the tree.
    serialize_audit(p)  -> the offline audit record. Everything, including the number.

The boundary is a declared type, not a list of field names
----------------------------------------------------------
Phases 3.1 and 3.2.1/3.2.2 moved the withheld value around and then replaced "delete by value"
with "delete by field name from an allow-list" (`PREDICTION_VALUE_FIELDS`, and any name shaped
``m_<model>_score``). That is a blocklist, and a blocklist fails open: measured on the
pre-change code, an unlisted diagnostic field carried the withheld number to the client::

    >>> serialize(p)["diagnostics"]
    {'my_score_v2': 0.4, 'experimental_ki_nM': 0.4}

`find_audit_channel_violations` *reported* the offending field; nothing prevented the release.
The release decision now lives in `np_core.api.schemas`: a public record is **constructed from
a declared schema** (`build_public_prediction`), every undeclared field at any depth is
quarantined, and the response says ``diagnostics_status: "partial"`` when part of the optional
block was not released. No name pattern, suffix rule or value comparison decides public release
any more — `_carries_prediction`, `PREDICTION_VALUE_FIELDS` and `_strip_withheld` are gone.

The rules that survive are *declarations about a declared field*, not discovery mechanisms:

* ``withheld*`` keys are audit-only and never appear in a response. The schema declares them, so
  the rule is a declaration rather than a prefix test; `find_audit_channel_violations` remains as
  an independent *detector* over a response tree, and removes nothing.
* `abstention.detail` keeps its declared keys; an undeclared one is quarantined.
* Fields algebraically invertible to the score (:data:`DERIVED_SCORE_FIELDS`) are declared with
  the ``derived_from_score`` kind and are not published for a withheld prediction, with a
  ``*_withheld_by_policy`` flag recording that the adapter computed one.

Three states, never collapsed
-----------------------------
    withheld   -> score is None; the number exists only in the audit record
    unsupported-> the model has no coverage; there was never a number
    failed     -> the computation raised; the absence is a defect, not a limitation

The withheld number is *kept* rather than destroyed: a reviewer needs it to see what the model
would have said. It is kept in `serialize_audit`'s record (and optionally appended to a local
JSONL file), which is never reachable from a route.

Domain abstention is conditional on validation
----------------------------------------------
A domain threshold set that was never validated against held-out data has no measured error
rate to point at. Withholding a score on the strength of such a rule substitutes an unexamined
convention for a stated limitation, so the score is presented and `domain_warning` says why the
domain verdict should not be trusted. Only `validation_status == "validated"` licenses
withholding. A missing status means *unknown*, which is never validated.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .abstention import (
    DEFAULT_POLICY,
    Abstention,
    AbstentionPolicy,
    AbstentionReason,
    POLICY_VERSION,
)
from .base import Prediction
from .domain_tiers import TIER_OUT

__all__ = [
    "decide",
    "serialize",
    "serialize_all",
    "serialize_failure",
    "serialize_audit",
    "serialize_all_audit",
    "audit_record_path",
    "write_audit_record",
    "quarantine_record_path",
    "write_quarantine_record",
    "quarantine_records",
    "find_audit_channel_violations",
    "domain_validation_status_for",
    "VALIDATION_VALIDATED",
    "VALIDATION_PROVISIONAL",
    "VALIDATION_UNVALIDATED",
    "DOMAIN_WARNING_UNVALIDATED",
    "WITHHELD_KEY_PREFIX",
    "AUDIT_DIR",
    "DERIVED_SCORE_FIELDS",
]

VALIDATION_VALIDATED = "validated"
VALIDATION_PROVISIONAL = "provisional"
VALIDATION_UNVALIDATED = "unvalidated"

_KNOWN_STATUSES = (VALIDATION_VALIDATED, VALIDATION_PROVISIONAL, VALIDATION_UNVALIDATED)

DOMAIN_WARNING_UNVALIDATED = (
    "the applicability-domain thresholds used here were never validated against held-out "
    "data, so the out-of-domain verdict is a warning rather than grounds to withhold the "
    "score; see docs/validation/model-reliability-and-applicability.md"
)
DOMAIN_WARNING_PROVISIONAL = (
    "the applicability-domain thresholds used here are provisional: they were selected on a "
    "set confounded by the negative-construction scheme, so the out-of-domain verdict is a "
    "warning rather than grounds to withhold the score"
)

#: Whether the loaded `AbstentionPolicy.evaluate` accepts `domain_validation_status`.
#:
#: The parameter is part of the Phase 3.1 contract (§2) and is owned by another agent, so it
#: may not be present in every checkout this module is imported from. The capability is probed
#: once instead of being assumed, because guessing wrong raises `TypeError` inside a request.
#: The behaviour of §2 does not depend on the probe: `decide` translates the domain tier
#: itself (see `_effective_domain_tier`), which yields the same decision under either
#: signature, and fills the detail fields when the policy did not.
_POLICY_ACCEPTS_VALIDATION_STATUS = (
    "domain_validation_status" in inspect.signature(AbstentionPolicy.evaluate).parameters
)


def _normalise_status(value: Any) -> str | None:
    """Normalise a raw validation-status value without ever inventing `"validated"`.

    A missing, empty, or unrecognised value returns ``None`` — meaning *unknown*. Unknown is
    never upgraded to validated; the caller treats it exactly like `"unvalidated"`.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    return text if text in _KNOWN_STATUSES else None


def domain_validation_status_for(prediction: Prediction) -> str | None:
    """Read the domain validation status a model recorded for this prediction.

    The status lives in ``prediction.domain_detail["thresholds"]["validation_status"]`` because
    that is where `DomainVerdict.to_dict()` puts the thresholds it judged with. When a model
    stored no thresholds — an uncovered target, a model with no domain attached, an artifact
    written before the field existed — the answer is ``None``, not ``"validated"``.
    """
    detail = prediction.domain_detail or {}
    thresholds = detail.get("thresholds")
    if isinstance(thresholds, Mapping):
        return _normalise_status(thresholds.get("validation_status"))
    return None


def _domain_warning(status: str | None, tier: str | None) -> str | None:
    """The sentence that travels with an out-of-domain verdict we may not act on."""
    if tier != TIER_OUT:
        return None
    if status == VALIDATION_VALIDATED:
        return None
    if status == VALIDATION_PROVISIONAL:
        return DOMAIN_WARNING_PROVISIONAL
    return DOMAIN_WARNING_UNVALIDATED


def _effective_domain_tier(tier: str | None, status: str | None) -> str | None:
    """The tier to hand the policy: out-of-domain only when the rule was validated.

    This is the §2 table expressed as an input transformation rather than as a second copy of
    the policy. `evaluate` abstains on `TIER_OUT`; passing ``None`` instead of an unvalidated
    `TIER_OUT` produces "do not abstain" under both the pre- and post-Phase-3.1 signatures, so
    the security property does not depend on which version of `abstention.py` is loaded.
    """
    if tier == TIER_OUT and status != VALIDATION_VALIDATED:
        return None
    return tier


def decide(prediction: Prediction) -> Abstention:
    """Run the default policy against one prediction.

    The single place that maps a `Prediction` onto policy inputs. Every caller that needs to
    know *whether* a score may be presented uses this, so the mapping cannot drift between
    routes the way it did when `/api/predict` had its own private copy.
    """
    detail = prediction.domain_detail or {}
    tier = detail.get("tier")
    status = domain_validation_status_for(prediction)

    kwargs: dict[str, Any] = {
        "available": prediction.available and prediction.score is not None,
        "score": prediction.score,
        "in_domain": prediction.in_domain,
        "domain_tier": _effective_domain_tier(tier, status),
        "n_positives": detail.get("n_positives"),
        "calibrated": detail.get("calibrated"),
        # The four independent-of-domain reasons. A model adapter that could not compute a
        # prediction records why in `domain_detail`; that is the only channel a `Prediction`
        # has for "I failed" versus "I have no coverage".
        "execution_error": detail.get("execution_error"),
        "invalid_input": detail.get("invalid_input"),
        "model_compatible": detail.get("model_incompatible") is None,
        "model_incompatibility": detail.get("model_incompatible"),
        "scientific_validity_issue": detail.get("scientific_validity_issue"),
    }
    if _POLICY_ACCEPTS_VALIDATION_STATUS:
        kwargs["domain_validation_status"] = status

    decision = DEFAULT_POLICY.evaluate(**kwargs)

    # The decision's detail must always carry the domain facts, whichever signature produced
    # it, and it must report the tier the model actually reached — not the tier the decision
    # was *given*. Those differ exactly in the case that matters: an unvalidated
    # `out_of_domain` is passed as `None` so the policy does not abstain, but a reader still
    # needs to see that the compound was judged out of domain and that the judgement was not
    # validated. Reporting `None` there would hide the reason the score was presented.
    decision.detail["domain_tier"] = tier
    decision.detail["domain_validation_status"] = status
    decision.detail["domain_warning"] = _domain_warning(status, tier)
    return decision


def serialize(prediction: Prediction) -> dict[str, Any]:
    """The only sanctioned way to turn a `Prediction` into a **response** dict.

    * constructs the record from the **declared schema** in `np_core.api.schemas`: only fields
      the schema names are read, at any depth, so an unknown field cannot be published
    * applies `decide`; when the decision withheld a value: ``score=None``,
      ``score_kind=None``, ``available=False``, ``value_withheld=True``, and the number is
      absent from every declared field
    * always includes an ``abstention`` block built from the declared abstention schema
    * reports ``diagnostics_status``: ``"partial"`` when an undeclared optional field was
      quarantined, ``"complete"`` otherwise

    Two failure modes, neither collapsed into the other:

    * **Case 1** — an unknown *optional diagnostic* field is quarantined (and audited); every
      declared field is still released. One unlisted diagnostic does not invalidate a valid
      compound answer.
    * **Case 2** — invalid core semantics (target identity, model/policy provenance, score
      semantics) are **not released as a valid result**. `schemas.build_public_prediction`
      raises `CoreSemanticsError` and this function returns the structured failure record from
      `serialize_failure`, with ``abstained: true`` and ``failure_kind:
      "core_semantics_invalid"``. No substitute value is invented.

    The input prediction is not mutated: `build_public_prediction` reads attributes and builds
    fresh containers, so a caller mutating ``payload["diagnostics"]["nearest"]["sim"]`` cannot
    write through into the source `Prediction` (a review finding under the previous
    deep-copy-based implementation, kept as a test).

    `Prediction.to_dict()` is deliberately **not** called here. It serialises everything, which
    is the defect this function exists to prevent — and the policy-consistency suite patches it
    to fail when a withheld prediction is serialised directly.
    """
    from ..api import schemas

    try:
        public = schemas.build_public_prediction(prediction)
    except schemas.CoreSemanticsError as exc:
        # Case 2. The record is refused rather than published with holes; the mechanism is the
        # existing structured one, so a client still gets a machine-readable reason.
        return serialize_failure(
            model_id=_safe_attribute(prediction, "model_id") or "unknown",
            model_version=_safe_attribute(prediction, "model_version") or "unknown",
            target_id=_safe_attribute(prediction, "target_id") or "*",
            error=exc,
            failure_kind="core_semantics_invalid",
            reason=AbstentionReason.MODEL_INCOMPATIBLE,
            note=(
                "this prediction was not released: its core semantics could not be verified. "
                "It is not a coverage gap and not an abstention on a policy rule"
            ),
        )
    return public.to_dict()


def _safe_attribute(prediction: Any, name: str) -> str | None:
    """A core field read defensively, for the Case-2 failure record itself."""
    value = getattr(prediction, name, None)
    return value if isinstance(value, str) and value.strip() else None


# ---------------------------------------------------------------------------
# The boundary: detection, not release
# ---------------------------------------------------------------------------

#: Any key carrying this prefix is audit-only. A normal response may not contain one, under any
#: spelling that starts this way, because "put it under a different name" is the cheapest way to
#: reopen the defect. The *release* rule is the declared schema in `np_core.api.schemas`; this
#: constant exists so `find_audit_channel_violations` can check a response tree independently of
#: the code that built it.
WITHHELD_KEY_PREFIX = "withheld"

#: Directories that hold audit output. `data/audit/` is gitignored: these records contain the
#: scores that the response boundary exists to withhold, so they are local operator artefacts,
#: not repository contents and not inputs to any build.
AUDIT_DIR = Path("data") / "audit"

#: Tolerance for "this float is the withheld number", used by the detector below. The value
#: travels through at most two JSON round-trips inside one process, both exact for float64, so
#: the comparison could be equality. It is not, because a model may hand back `numpy.float32`
#: whose promotion differs from the Python float a diagnostics field was built from, and a
#: detector that misses the value on a precision technicality is not a detector.
_FLOAT_RTOL = 1e-9
_FLOAT_ATOL = 1e-12


def _same_number(candidate: Any, target: float) -> bool:
    """Whether `candidate` is numerically the withheld value (detector only)."""
    if isinstance(candidate, bool):
        return False
    if isinstance(candidate, (int, float)):
        value = float(candidate)
        if math.isnan(value):
            return False
        if value == target:
            return True
        return math.isclose(value, target, rel_tol=_FLOAT_RTOL, abs_tol=_FLOAT_ATOL)
    return False


def _string_echoes_number(text: str, target: float) -> bool:
    """Whether a string reproduces the withheld number as a literal (detector only).

    A formatted echo — ``f"... withheld 0.9876543 ..."`` — carries the value just as
    effectively as a float field, and it is where an unexamined `detail` string ends up.

    **The matching is by whole token, not by substring, and low-precision formats are excluded.**
    The first version used `f"{target:g}"` with a substring test, so a withheld ``1.0`` produced
    the candidate ``"1"`` and matched *any* string containing a 1 — measured: a withheld score of
    1.0 (which the shipped artifact really returns for three targets) nulled ``target_id``,
    ``model_version`` *and* ``policy_version``, leaving a record that no longer says which target
    it concerns or which artifact produced it. `f"{0.0:g}"` gave ``"0"`` with the same effect via
    ``"1.0.0"``.

    A token must therefore be *at least* four significant characters and must equal a whitespace-
    or punctuation-delimited token of the text. ``0.9876543`` still matches ``"... score 0.9876543"``;
    ``1``, ``1.0`` and ``0`` do not match an identifier or a version string.
    """
    candidates = {
        repr(target),
        str(target),
        f"{target:.6f}",
        f"{target:.10f}",
        f"{target:.2e}",
    }
    tokens = re.split(r"[^0-9eE+\-.]+", text)
    for candidate in candidates:
        if not candidate or len(candidate.replace("-", "").replace(".", "")) < 4:
            # `1.0`, `0`, `1` are too short to be distinguishable from identifiers and version
            # strings; a withheld number that formats to one of these is covered by the numeric
            # rule, not by the string rule.
            continue
        if text == candidate or candidate in tokens:
            return True
    return False


#: Fields from which a withheld score is algebraically recoverable, and so must be withheld too.
#:
#: The boundary's purpose is "the response must not contain what the policy refused to publish".
#: Removing the number while publishing an invertible function of it satisfies the letter of the
#: rule and defeats its purpose. `sea_lite`'s z-score is exactly that:
#:
#:     z       = (max_similarity - null_mu) / null_beta
#:     evalue  = n_ligands * exp(-exp(-z))
#:
#: so `z = -ln(-ln(evalue / n_ligands))` recovers the withheld score from three published
#: numbers. Measured: agreement to 8.9e-16 — bit-exact for float64.
#:
#: These names are declared in `np_core.api.schemas.DOMAIN_DETAIL_SCHEMA` with the
#: ``derived_from_score`` kind; `tests/test_redaction_provenance.py` asserts the two agree, so a
#: name added here without a declaration fails a test instead of being silently released.
#:
#: The inputs themselves (`max_similarity`, `null_mu`, `null_beta`, `n_ligands`) are **not**
#: withheld: they are measurements and training facts a reader needs, and any two of them alone
#: leave the score underdetermined once `evalue` is gone.
DERIVED_SCORE_FIELDS = frozenset(
    {
        "evalue",              # sea_lite: invertible to the z-score
        "score_z",
        "raw_score_z",
        "p_value",
    }
)


def find_audit_channel_violations(payload: Any, withheld: float | None) -> list[str]:
    """Every place a withheld number or `withheld*` key survives in `payload`.

    **Detection, not release.** Nothing calls this on the release path: the schema decides what
    is published, and this reports what an independently-built response tree still contains.
    Exposed so tests can assert the contract over a *real* response without reimplementing the
    walk, and so a route that assembles its own dict can be audited by the same rule.

    With ``withheld=None`` only the key rule runs (no value is known), which is how a caller
    checks "no response may be *named* after a withheld value".
    """
    found: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if str(key).lower().startswith(WITHHELD_KEY_PREFIX):
                    found.append(f"{path}.{key} (withheld-prefixed key)")
                walk(value, f"{path}.{key}")
        elif isinstance(node, (list, tuple)):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")
        elif isinstance(node, str):
            if withheld is not None and _string_echoes_number(node, withheld):
                found.append(f"{path} (string echo of the withheld value)")
        elif withheld is not None and _same_number(node, withheld):
            found.append(f"{path} (numeric equal to the withheld value)")

    walk(payload, "$")
    return found


# ---------------------------------------------------------------------------
# The audit path
# ---------------------------------------------------------------------------


def serialize_audit(prediction: Prediction) -> dict[str, Any]:
    """The **audit** record: the same decision as `serialize`, including the withheld number.

    This exists because the number is real information — a reviewer needs to see what the model
    would have said about a pair the policy refused to publish, and destroying it would make the
    decision unauditable. What it must not do is travel in the response, which is why this is a
    separate function and not a flag.

    It is not reachable from any API route. `tests/test_release_boundary.py` asserts that
    structurally over `app.routes` rather than by inspection of the source, and the audit sink
    (`write_audit_record`) writes to ``data/audit/*.jsonl`` on the server's local disk.

    Built by **calling `serialize` and then adding back what it removed**, rather than by a
    second copy of the response-building logic. That direction matters: a parallel implementation
    would drift from the response serialiser, and the audit record would then disagree with the
    response it is supposed to explain — which is worse than having no record. It also means the
    audit record inherits every future fix to `serialize` for free.
    """
    decision = decide(prediction)
    payload = serialize(prediction)
    if "diagnostics" not in payload:
        # Case 2: the response was a refusal, not a withheld prediction. There is no declared
        # record to enrich and no number to add back, and inventing one here would be the second
        # implementation this function exists to avoid.
        payload["audit_record"] = True
        payload["serialised_at"] = datetime.now(timezone.utc).isoformat()
        return payload

    withheld: float | None = prediction.score if decision.abstained else None
    payload["audit_record"] = True
    payload["audit"] = {
        "reason": decision.reason.value if decision.reason else None,
        "rule": decision.rule,
        "policy_version": POLICY_VERSION,
        "schema_version": payload.get("release_boundary", {}).get("schema_version"),
        "withheld": withheld is not None,
    }

    # `serialize` projected the detail through the declared schema; the audit record keeps the
    # policy's own words and its numbers, because the point of the record is to be complete.
    # Rebuilt from `decide`, which is the same call `serialize` made, so no value is re-derived.
    payload["abstention"] = decision.to_dict()
    payload["abstention"].pop("redacted_numeric_fields", None)

    if withheld is not None:
        payload["diagnostics"]["withheld_score"] = withheld
        payload["withheld_value"] = withheld
    payload["serialised_at"] = datetime.now(timezone.utc).isoformat()
    return payload


def _root_dir() -> Path:
    """The repository root, resolved the same way `api.runtime` resolves it.

    `api/runtime.py` computes ROOT as ``parents[4]`` of its own file. This module sits at
    ``services/np-core/np_core/models/policy.py``, so the root is ``parents[4]`` from here as
    well. Imported lazily rather than at module scope: `runtime` imports the store and the
    registry, and a serialiser that pulls the whole runtime in to find a directory is a
    dependency this module does not need.
    """
    try:
        from ..api.runtime import DATA as _DATA

        return _DATA.parent
    except Exception:  # pragma: no cover - runtime not importable in a bare install
        return Path(__file__).resolve().parents[4]


def _audit_base() -> Path:
    """The directory both audit sinks write to. ``NP_CORE_AUDIT_DIR`` overrides it.

    The override exists so a test run can redirect the sink to a temporary directory instead of
    depositing its fixtures in the repository: the records are real files on real disk, and a
    suite that leaves megabytes of them behind is a suite people stop running.
    """
    override = os.environ.get("NP_CORE_AUDIT_DIR")
    return Path(override) if override else _root_dir() / AUDIT_DIR


def audit_record_path(*, when: datetime | None = None) -> Path:
    """The local JSONL file a withheld-value audit record is appended to.

    One file per UTC day, under ``data/audit/``. Per-day files keep a single file from growing
    without bound on a long-running deployment and make the retention question ("which records
    may I delete?") answerable by filename.
    """
    stamp = (when or datetime.now(timezone.utc)).strftime("%Y%m%d")
    return _audit_base() / f"withheld-audit-{stamp}.jsonl"


def quarantine_record_path(*, when: datetime | None = None) -> Path:
    """The local JSONL file a *quarantine* record is appended to.

    A separate file from the withheld-value audit, because the two sinks hold different things
    and are read for different reasons: `withheld-audit-*.jsonl` holds the numbers a reviewer
    wants, `quarantine-*.jsonl` holds *which fields the schema refused* — field path, reason and
    a digest, never a value. Keeping them apart means reading the second never exposes the first.
    """
    stamp = (when or datetime.now(timezone.utc)).strftime("%Y%m%d")
    return _audit_base() / f"quarantine-{stamp}.jsonl"


def write_audit_record(record: dict[str, Any], *, path: Path | None = None) -> Path:
    """Append one audit record to the local JSONL sink and return the file written.

    **Access boundary.** This file is the audit surface. It lives on the server's local
    filesystem, is not served by any route, and is not reachable from the response tree: no
    endpoint reads it, no route parameter names it, and the API never discloses its path. An
    unauthenticated debug endpoint was explicitly considered and rejected — an endpoint that
    returns the withheld number is the defect with a login page in front of it, and the
    repository has no authentication to put in front of anything, so the record stays on disk
    where filesystem access is the access control. Reading it is an operator action on the host
    (or a reviewer with a copy of the artefact), which is the audience that needs it.

    ``data/audit/`` is gitignored: the repository must not accumulate the withheld numbers that
    the response boundary exists to keep out of circulation.
    """
    target = Path(path) if path is not None else audit_record_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return target


def write_quarantine_record(
    records: Iterable[Any], *, route: str, path: Path | None = None
) -> Path:
    """Append one batch of quarantine records to the local JSONL sink; return the file written.

    **What is recorded**: field path, source component, model id+version, policy version, public
    schema version, quarantine reason, correlation id, and a *digest* of the value (type, and for
    strings/containers its length). **What is not**: the value.

    That restriction is the point rather than a convenience. The existing sink's contract is
    that it holds the withheld *numbers* the policy refused to publish; widening it to arbitrary
    quarantined payloads would turn it into a second copy of the data the boundary just refused,
    reachable by anything that can read a file. A digest is enough for the operator question
    ("which adapter is writing an undeclared field, and how big is it?") and useless for
    recovering the value.

    **Access boundary**, stated honestly and identically to `write_audit_record`: this is a local
    file. No route reads it, no route parameter names it, the API does not disclose its path, and
    this service has no authentication — filesystem access *is* the access control.
    """
    target = Path(path) if path is not None else quarantine_record_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "route": route,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "records": [
            record.to_dict() if hasattr(record, "to_dict") else dict(record)
            for record in records
        ],
    }
    line = json.dumps(payload, ensure_ascii=False, default=str)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return target


def quarantine_records(prediction: Prediction) -> tuple[Any, ...]:
    """The quarantine records for one prediction, for the audit sink.

    Empty for a prediction whose core semantics are invalid: such a record is *refused* (Case 2)
    and the refusal record is the evidence, not a list of quarantined fields.
    """
    from ..api import schemas

    return schemas.quarantine_records(prediction)


def serialize_all_audit(
    predictions: Mapping[str, Iterable[Prediction]],
) -> dict[str, list[dict[str, Any]]]:
    """Serialise a `model_id -> predictions` mapping to audit records, preserving order."""
    return {model_id: [serialize_audit(p) for p in plist] for model_id, plist in predictions.items()}


def serialize_failure(
    *,
    model_id: str,
    error: BaseException | str,
    model_version: str = "unknown",
    target_id: str = "*",
    failure_kind: str = "adapter_exception",
    reason: AbstentionReason | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """A model-level failure record, serialised by the same policy as a prediction.

    A raised adapter is not a `Prediction` — there is no score, no target, no domain — but a
    client still has to tell it apart from missing coverage. Building the record here keeps the
    transport layer from constructing an abstention payload of its own, which is how a second,
    subtly different notion of "abstained" appears.

    The default reason is `execution_failure`, which `abstention-policy.md` classifies as a
    **defect** rather than a limitation. That distinction is the point: an unsupported target and
    a crash look identical if both arrive as "no value".

    ``reason`` and ``failure_kind`` let the same mechanism carry the other refusal this module
    needs — a prediction whose **core semantics** could not be verified (Case 2), which is
    neither a crash nor a policy abstention and must not be presented as a valid result either.
    """
    from ..diagnostics import (
        CODE_ADAPTER_EXECUTION_FAILED,
        CODE_CORE_SEMANTICS_INVALID,
        describe,
        log_exception,
    )

    public_code = (
        CODE_CORE_SEMANTICS_INVALID
        if failure_kind == "core_semantics_invalid"
        else CODE_ADAPTER_EXECUTION_FAILED
    )
    description = describe(error, code=public_code)
    log_exception(description, where="policy.serialize_failure", error=error)
    # `detail` is what reaches the public failure document. It carries the exception CLASS and a
    # stable code, never the raw message: `f"{type(error).__name__}: {error}"` published
    # `/home/sentinel/…/model.pkl` through every prediction route.
    detail = description.code
    error_type: str | None = description.error_type
    public_error = description.public_message
    target_reason = reason or AbstentionReason.EXECUTION_FAILURE
    # `Prediction` has no `execution_error` field — the channel is `domain_detail`. An earlier
    # version of this function passed `execution_error=` as a constructor keyword, which raised
    # `TypeError` inside `_predictions_for`'s own `except` handler and turned every adapter
    # crash into an HTTP 500 on every prediction route. `execution_failure` was therefore
    # unreachable in production while the test suite stayed green, because every
    # `execution_failure` test builds its `Prediction` by hand.
    decision = decide(
        Prediction(
            model_id=model_id,
            model_version=model_version,
            target_id=target_id,
            score=None,
            score_kind="raw",
            available=False,
            domain_detail={"execution_error": detail},
        )
    )
    if not decision.abstained or decision.reason is not target_reason:
        # Defensive: if the policy ever stops keying on `execution_error`, a failure record
        # must still say it was a failure rather than silently becoming a coverage gap.
        decision = Abstention(
            abstained=True,
            reason=target_reason,
            message=(
                "the model raised while computing this prediction"
                if target_reason is AbstentionReason.EXECUTION_FAILURE
                else "this record's core semantics could not be verified, so it was not released"
            ),
            rule=target_reason.value,
            detail={"error": detail, "error_type": error_type},
        )

    from ..api import schemas

    record = schemas.build_public_failure(
        model_id=model_id,
        model_version=model_version,
        target_id=target_id,
        failure_kind=failure_kind,
        error=public_error,
        error_type=error_type,
        decision=decision,
        note=note,
    )
    return record.to_dict()


def serialize_all(
    predictions: dict[str, list[Prediction]],
) -> dict[str, list[dict[str, Any]]]:
    """Serialise a `model_id -> predictions` mapping, preserving order and keys."""
    return {model_id: [serialize(p) for p in plist] for model_id, plist in predictions.items()}
