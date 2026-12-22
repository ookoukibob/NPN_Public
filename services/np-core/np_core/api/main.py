"""FastAPI transport layer.

No science lives here. Each route validates input, calls one domain function, and
serialises the result. Anything a route would be tempted to compute belongs in
`np_core`.

Design rules
------------
* Every response carries `provenance` describing what produced it.
* Errors are structured (`{error: {code, message, detail}}`) with the domain's own
  error codes, never bare 500s.
* Unknown identifiers resolve to an explicit 404 with guidance, not an empty list.
* Model unavailability surfaces as a 200 with `available: false` and a reason — an
  unavailable model is a documented state, not a server fault.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Annotated, Any, Literal

from fastapi import Body, FastAPI, Path, Query
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..chem.descriptors import (
    DESCRIPTOR_NAMES,
    DESCRIPTOR_SET_VERSION,
    cns_drug_likeness,
    compute_descriptors,
)
from ..chem.errors import ChemError
from ..chem.standardize import standardize
from ..evidence.model import Mechanism, compound_key
from ..evidence.scoring import assess_evidence, find_conflicts
from ..mechanism.graph import build_backbone, link_compound_evidence
from ..models import policy
from ..models.applicability import DescriptorDomain, SimilarityDomain, assess_applicability
from ..models.base import Prediction
from ..models.ensemble import EnsembleMetaModel
from ..models.scientific_validity import (
    ENSEMBLE_META_MODEL_ISSUE,
    scientific_validity_issue_for,
)

#: The model whose calibration `data/benchmarks/calibration_analysis.json` describes. The file itself
#: carries no model identifier (verified: the string `model_id` does not appear in it), so the scope is
#: named here. `scripts/calibrate_models.py` is what fits this model's calibrators.
CALIBRATION_MODEL_ID = "boosted_target_clf"
from ..profile.builder import build_profile
from . import schemas
from .runtime import get_runtime

app = FastAPI(
    title="np-core CNS pharmacology intelligence API",
    version=__version__,
    description=(
        "Structure standardization, CNS target prediction, evidence assessment and "
        "mechanistic mapping. Every prediction is kept separate from every measurement."
    ),
)

@app.exception_handler(RequestValidationError)
async def _validation_error_handler(request, exc: RequestValidationError) -> JSONResponse:
    """Validation errors, without echoing the submitted value.

    FastAPI's default 422 body includes `input` — the raw submitted value — so a caller could put
    an arbitrary payload into a public `detail` simply by failing validation. The error is still
    specific about *which* field failed and why; only the echoed value is removed.
    """
    errors = []
    for error in exc.errors():
        errors.append(
            {
                "loc": [str(part) for part in error.get("loc", ())],
                "type": str(error.get("type", "value_error")),
                "msg": str(error.get("msg", "invalid value")),
            }
        )
    return JSONResponse(status_code=422, content={"detail": errors})


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class StructureInput(BaseModel):
    structure: str = Field(..., description="SMILES, InChI, MOL/SDF block, or InChIKey")
    format: Literal["auto", "smiles", "inchi", "inchikey", "mol", "sdf", "mol2"] = "auto"
    compute_tautomer: bool = True


class ProfileInput(StructureInput):
    # **§8 Phase 3.3.4.** Unbounded before: a 200-character identifier, an empty string or a
    # bidi override all reached the resolver, and unresolved ones were echoed back in a 404.
    targets: list[Annotated[str, Field(min_length=1, max_length=128)]] | None = Field(
        default=None,
        max_length=80,
        description="Target ids / gene symbols / UniProt accessions; omit for the registry",
    )
    max_targets: int = Field(default=80, ge=1, le=80)
    max_experimental_per_target: int = Field(default=50, ge=0, le=50)


class EvidenceInput(BaseModel):
    """Evidence lookup input, with explicit bounds.

    `target` and `mechanism` were unbounded strings that were then echoed into error messages, so
    a caller could put an arbitrary payload — including a path or a bidi override — into a public
    `detail`. The bounds match the longest identifier the registry can issue.
    """

    structure: str
    target: str = Field(..., min_length=1, max_length=128)
    mechanism: str | None = Field(default=None, max_length=64)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _error(code: str, message: str, status: int = 400, detail: dict | None = None) -> JSONResponse:
    """The structured error envelope, built from the declared error schema.

    The detail block is projected, not echoed: an adapter's or chemist's exception payload is
    not a place to publish a number the response boundary withheld, and the declared keys are
    the ones the domain actually produces (`allowed`, `unresolved`, `attempted_formats`, …).
    """
    return JSONResponse(status_code=status, content=schemas.build_error_document(code, message, detail))


def _chem_error_response(exc: ChemError) -> JSONResponse:
    status = 422
    return _error(exc.code.value, exc.message, status, exc.detail)


#: A caller-supplied identifier that may be echoed back: bounded, printable, no path separator.
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,127}$")


def _safe_identifier(value: Any) -> str | None:
    """An identifier a client may see repeated. ``None`` when it must not be echoed."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 128:
        return None
    if not _IDENTIFIER_PATTERN.match(text):
        return None
    return text


def _platform_provenance() -> dict[str, Any]:
    rt = get_runtime()
    manifest = rt.dataset_manifest or {}
    return {
        "np_core_version": __version__,
        "descriptor_set_version": DESCRIPTOR_SET_VERSION,
        "target_registry_version": rt.registry.version if rt.registry else None,
        # `source` and `source_license` are manifest strings. `STR` only checks the type, so a
        # manifest could publish a filesystem path through them; this projects by field.
        "dataset": schemas.sanitize_dataset_provenance(manifest) if manifest else None,
        # The **one** public projection. `rt.model_status` carries whatever loaders and adapters
        # put there — paths, adapter-supplied strings, nested objects — and every route that
        # publishes status goes through this instead of returning the dict.
        "models": schemas.sanitize_model_status(rt.model_status),
    }


def _standardize_or_error(payload: StructureInput):
    try:
        return standardize(
            payload.structure, payload.format, compute_tautomer=payload.compute_tautomer
        ), None
    except ChemError as exc:
        return None, _chem_error_response(exc)


def _limit_experimental_per_target(
    records: list[Any], target_ids: list[str], limit: int
) -> list[Any]:
    """Apply an independent evidence limit to each requested target, preserving store order."""
    if limit <= 0:
        return []
    ordered_targets = list(dict.fromkeys(target_ids))
    selected: dict[str, list[Any]] = {target_id: [] for target_id in ordered_targets}
    for record in records:
        bucket = selected.get(getattr(record, "target_id", None))
        if bucket is not None and len(bucket) < limit:
            bucket.append(record)
    return [record for target_id in ordered_targets for record in selected[target_id]]


def _apply_scientific_validity_holds(
    model_id: str, predictions: list[Prediction]
) -> list[Prediction]:
    """Attach target-specific holds without destroying the computed value."""
    held: list[Prediction] = []
    for prediction in predictions:
        issue = scientific_validity_issue_for(model_id, prediction.target_id)
        if issue is None or not prediction.available or prediction.score is None:
            held.append(prediction)
            continue
        detail = dict(prediction.domain_detail or {})
        detail["scientific_validity_issue"] = issue
        held.append(replace(prediction, domain_detail=detail))
    return held



def _predictions_for(
    canonical_smiles: str, target_ids: list[str]
) -> tuple[dict[str, list[Prediction]], list[dict[str, Any]]]:
    """Run every available model over the requested targets.

    A model that **raises** is not the same as a model that predicts nothing, and the
    previous version logged the exception into `models_used` while leaving
    `/api/health` reporting `loaded: true` and the profile looking merely narrower. The
    failure is now recorded as a first-class model-unavailable event that the profile
    surfaces and health reflects.
    """
    rt = get_runtime()
    by_model: dict[str, list[Prediction]] = {}
    used: list[dict[str, Any]] = []
    for model_id, adapter in rt.models.items():
        try:
            preds = adapter.predict(canonical_smiles, target_ids)
            accepted, rejected = _validate_prediction_identity(
                model_id=model_id,
                adapter=adapter,
                predictions=preds,
                requested_targets=target_ids,
            )
            if rejected:
                # An adapter that reports an identity it does not own is a defect, and it is
                # recorded as one. The mismatching predictions are **omitted**, never rewritten
                # to the registry values — a silent rewrite would hide the defect and publish a
                # record whose provenance was never verified.
                #
                # Note the absence of `transient` here. The first version of this block set it,
                # and the very next lines pop any entry carrying that flag, so the violation was
                # written and erased in one call: an adapter spoofing every prediction was
                # indistinguishable from a healthy model with no coverage. The transient flag
                # exists to clear a *crash*; an identity violation is a defect that must persist
                # until the adapter is fixed.
                # **§5** — merge rather than replace, so an `artifact_missing` record recorded at
                # load time is not overwritten by a per-request identity violation. `loaded` stays
                # as the loader left it.
                entry = rt.model_status.setdefault(model_id, {})
                entry["reason"] = (
                    f"{len(rejected)} prediction(s) omitted: adapter output did not match "
                    "its registered identity or the requested targets"
                )
                entry["identity_violations"] = rejected[:5]
                entry["identity_violation_count"] = len(rejected)
                # A violation is a persistent defect; it must not carry the transient flag that a
                # later success would clear.
                entry.pop("transient", None)
            # **§9.3** — nothing is committed yet. `by_model` used to be written before the
            # metadata was built, so a failure while reading `adapter.card` left the predictions
            # in the response *and* recorded the model as failed: one event, two contradictory
            # public statements. The commit moved to the end of the block.
            accepted = _apply_scientific_validity_holds(model_id, accepted)
            card = adapter.card
            used.append(
                # Declared entry, not a dict literal: an adapter field that is not in
                # `schemas.build_model_entry` cannot ride into the response through this channel.
                schemas.build_model_entry(
                    model_id=model_id,
                    version=card.version,
                    task=card.task,
                    display_name=card.display_name,
                    computes=card.computes,
                    does_not_compute=card.does_not_compute,
                    # **S10** — the number published, not the number the adapter returned.
                    # `len(preds)` said 3 while one record was released.
                    n_predictions=len(accepted),
                )
            )
            # --- commit: every step above succeeded ---------------------------
            by_model[model_id] = accepted
            # Clear a *transient* failure recorded by an earlier request. A load-time failure
            # (missing artifact) carries no `transient` flag and is kept.
            if rt.model_status.get(model_id, {}).get("transient"):
                rt.model_status.pop(model_id, None)
        except Exception as exc:  # a broken adapter must not take the request down
            from ..diagnostics import describe, log_exception

            description = describe(exc, code="adapter_execution_failed")
            log_exception(description, where=f"adapter.predict({model_id})", error=exc)
            # `reason` is projected into `/api/health` and `/api/models`, so it carries the safe
            # description and a stable code — never `str(exc)`, which published
            # `D:\Coding\…\artifact.joblib` through both routes.
            rt.model_status[model_id] = {
                "loaded": False,
                "reason": description.public_message,
                "error_code": description.code,
                "error_type": description.error_type,
                # Marks this as a per-request transient so a later success clears it. A
                # load-time failure (artifact missing) is recorded elsewhere without this flag
                # and must NOT be cleared by a successful predict.
                "transient": True,
            }
            # Phase 3.1: a failure must carry the same structured reason the policy uses, or a
            # client keying on `abstention.reason` cannot tell a runtime crash from missing
            # coverage — a different fact with a different remedy. The record is built **by the
            # policy layer**, not by hand: constructing it here would make the transport the
            # second place that decides what an abstention looks like.
            record = policy.serialize_failure(model_id=model_id, error=exc)
            record["note"] = (
                "this model is unavailable for this request; its absence is a "
                "failure, not a negative prediction"
            )
            used.append(record)
    return by_model, used


def _validate_prediction_identity(
    *,
    model_id: str,
    adapter: Any,
    predictions: list[Prediction],
    requested_targets: list[str],
) -> tuple[list[Prediction], list[dict[str, Any]]]:
    """Check each prediction against the serving layer's own trusted context.

    A structurally valid non-empty identity is not a *correct* one. The adapter supplies
    `model_id`, `model_version` and `target_id`, and a `Prediction` is just a dataclass — nothing
    stopped it from claiming another model's identity or a target the caller never asked for.

    The authoritative values are the ones the serving layer holds: the registry key, the adapter's
    model card, and the request's target list. Returns ``(accepted, rejected)`` where each
    rejection is a structured record naming the field and both values, so the mismatch stays
    **observable** rather than being papered over by rewriting.
    """
    card = getattr(adapter, "card", None)
    authoritative_model_id = model_id
    authoritative_version = getattr(card, "version", None)
    card_model_id = getattr(card, "model_id", None)
    allowed_targets = set(requested_targets)

    accepted: list[Prediction] = []
    rejected: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for pred in predictions:
        violation: dict[str, Any] | None = None
        # **§6 (Phase 3.3.4.1)** — `getattr` itself can raise: a property that throws, a `str`
        # subclass whose `__hash__` throws, a descriptor with side effects. That exception used to
        # escape to the model-level handler, which discarded *every* prediction the model produced.
        # A record that cannot be read is one rejected record, not a dead model.
        try:
            got_id = getattr(pred, "model_id", None)
            got_version = getattr(pred, "model_version", None)
            got_target = getattr(pred, "target_id", None)
        except Exception:
            rejected.append({"field": "prediction", "reason": "identity_field_unreadable"})
            continue

        # **§9.1** — validate the identity *types* before any membership test.
        # `got_target not in allowed_targets` raises `TypeError` for a list or dict, and
        # `_predictions_for`'s model-level `except Exception` then discarded **every** prediction
        # that model produced: one malformed record took the whole model down.
        for field_name, raw_value in (
            ("model_id", got_id),
            ("model_version", got_version),
            ("target_id", got_target),
        ):
            if raw_value is not None and not isinstance(raw_value, str):
                violation = {
                    "field": field_name,
                    "reason": "identity_field_not_a_string",
                }
                break
        if violation is not None:
            rejected.append(violation)
            continue

        # **S3** — `isinstance(x, str)` is not enough: a `str` subclass can raise from
        # `__hash__` or `__eq__`, and the membership test below then threw to the model-level
        # handler, which discarded every prediction the model produced. Coerce to a plain `str`
        # once, in a guard, and use only that afterwards.
        try:
            got_id = str(got_id) if got_id is not None else None
            got_version = str(got_version) if got_version is not None else None
            got_target = str(got_target) if got_target is not None else None
            hash(got_target), hash(got_id)
        except Exception:
            rejected.append({"field": "prediction", "reason": "identity_field_unreadable"})
            continue

        # **S3** — `isinstance(x, str)` is not enough: a `str` subclass can raise from `__hash__`
        # or `__eq__`, and the membership test below then threw to the model-level handler, which
        # discarded every prediction the model produced. Coerce to a plain `str` once, in a guard,
        # and use only that afterwards.
        try:
            got_id = str(got_id) if got_id is not None else None
            got_version = str(got_version) if got_version is not None else None
            got_target = str(got_target) if got_target is not None else None
            hash(got_target)
            hash(got_id)
        except Exception:
            rejected.append({"field": "prediction", "reason": "identity_field_unreadable"})
            continue

        if got_id != authoritative_model_id:
            violation = {
                "field": "model_id",
                "reported": got_id,
                "authoritative": authoritative_model_id,
                "reason": "identity_model_id_mismatch",
            }
        elif card_model_id is not None and card_model_id != authoritative_model_id:
            # The registry key and the card id are different semantic slots; when both are
            # present and disagree, that is a registration defect worth surfacing, not a
            # reason to pick one silently.
            violation = {
                "field": "card.model_id",
                "reported": card_model_id,
                "authoritative": authoritative_model_id,
                "reason": "registration_id_disagrees_with_card",
            }
        elif authoritative_version is None:
            # **Fail closed.** A card that declares no version leaves nothing to verify, and the
            # first version skipped the check entirely — measured: a prediction claiming
            # `9.9.9-wrong` was published with its score while `models_used.version` said `null`.
            # "The serving layer holds the authoritative values" is false when it holds none.
            violation = {
                "field": "model_version",
                "reported": got_version,
                "authoritative": None,
                "reason": "identity_version_unverifiable",
            }
        elif got_version != authoritative_version:
            violation = {
                "field": "model_version",
                "reported": got_version,
                "authoritative": authoritative_version,
                "reason": "identity_model_version_mismatch",
            }
        elif got_target not in allowed_targets:
            violation = {
                "field": "target_id",
                "reported": got_target,
                "authoritative": f"one of {len(allowed_targets)} requested targets",
                "reason": "identity_target_not_requested",
            }
        else:
            key = (str(got_id), str(got_target))
            if key in seen:
                violation = {
                    "field": "target_id",
                    "reported": got_target,
                    "authoritative": "one prediction per (model, target)",
                    "reason": "duplicate_model_target_prediction",
                }
            seen.add(key)

        if violation is None:
            accepted.append(pred)
        else:
            rejected.append(violation)

    return accepted, rejected


def _applicability_from_predictions(preds: dict[str, Prediction]):
    """Single source of truth: `np_core.models.applicability.derive_applicability`.

    This function used to be a *second* implementation of the same derivation, and the
    two disagreed (one said "borderline -> in domain", the other "any failure -> out"),
    so a single response could assert both. It now delegates.
    """
    from ..models.applicability import derive_applicability

    return derive_applicability(preds)


# `_apply_abstention` used to live here. It was a private serialiser inside the transport
# layer, which meant "apply the policy" was an optional step every route had to remember —
# and `/api/profile` and `/api/report` did not, so they returned scores the policy withheld.
# Serialisation now goes through `np_core.models.policy.serialize` and there is no second
# implementation to drift. Do not reintroduce one here: a prediction dict built in this
# module is exactly the defect `tests/test_policy_consistency.py` is written to catch.
#
# There is also no audit serialiser call anywhere in this module, by design. `policy.serialize`
# produces the response; `policy.serialize_audit` produces the audit record, which the transport
# layer must not be able to return. Phase 3.2 §4: "Do not create an unauthenticated debug
# endpoint." An endpoint that returns the withheld number is the original defect with an HTTP
# route in front of it, and this service has no authentication to put in front of anything, so
# the audit record is written to a local JSONL file (`_write_audit_sink`) and read by an operator
# with filesystem access. `tests/test_release_boundary.py` scans `app.routes` to prove no route
# reaches it.

#: Whether the last audit write succeeded. Deliberately **not** in `rt.model_status`: that dict
#: is returned on every route under `provenance.models`, so putting the sink there published the
#: server's filesystem layout and a withheld-record counter to every client. This is process-local
#: state reachable only from a test or an operator in the same process.
_AUDIT_SINK_STATE: dict[str, Any] = {}

#: Whether the last *quarantine* write succeeded. Same reasoning, same confinement.
_QUARANTINE_SINK_STATE: dict[str, Any] = {}


def _write_quarantine_sink(records: list[Any], *, route: str) -> None:
    """Append the quarantine records of one request to the local JSONL sink.

    Quarantining a field must not lose the evidence that it existed, so the schema hands each
    refused field to this sink instead of dropping it silently: field path, source component,
    model id+version, policy and schema versions, quarantine reason, correlation id and a
    **digest** of the value (type and size), never the value itself.

    Two properties that matter, mirroring the withheld-value sink:

    * **It cannot fail a request.** The sink is a local file; a read-only filesystem, a full disk
      or a permissions problem must not turn a correct response into an HTTP 500.
    * **It is not published.** The path is not returned, not logged into any response, and no
      route reads it. Access control is filesystem access; this service has no authentication.
    """
    if not records:
        return
    try:
        policy.write_quarantine_record(records, route=route)
        _QUARANTINE_SINK_STATE.clear()
        _QUARANTINE_SINK_STATE.update({"written": True, "records_this_request": len(records)})
    except Exception as exc:  # a local sink must never break a request
        _QUARANTINE_SINK_STATE.clear()
        _QUARANTINE_SINK_STATE.update({"written": False, "reason": type(exc).__name__})


def _write_audit_sink(by_model: dict[str, list[Prediction]], *, route: str) -> None:
    """Append one audit record per withheld prediction, and one quarantine batch, to local disk.

    Called from the prediction-bearing routes so the withheld numbers exist somewhere a
    reviewer can reach and a client cannot. Five properties that matter:

    * **It cannot fail a request.** The sink is a local file; a read-only filesystem, a full
      disk, or a permissions problem must not turn a successful prediction into an HTTP 500.
      Failures are swallowed after being noted on the runtime, because the response is already
      correct without the record.
    * **It records only what was withheld.** Writing every prediction would make the sink a
      second copy of the response, which is not an audit trail and would grow without bound.
    * **It is per request, not per model.** One record per request with the route name, so the
      file stays readable when a profile covers 80 targets.
    * **Quarantine is recorded too**, in its own file, with digests instead of values — see
      `_write_quarantine_sink`.
    * **Nothing about the sink is returned.** An earlier version wrote `path` and
      `last_n_records` into `rt.model_status`, which every route returns under
      `provenance.models`, so the server's filesystem layout and a running count of withheld
      records appeared in every response.
    """
    records: list[dict[str, Any]] = []
    quarantined: list[Any] = []
    for model_id, plist in by_model.items():
        for pred in plist:
            quarantined.extend(policy.quarantine_records(pred))
            decision = policy.decide(pred)
            if not decision.abstained or pred.score is None:
                continue
            record = policy.serialize_audit(pred)
            if "diagnostics" not in record:
                # A Case-2 refusal: the prediction was not released at all, so there is no
                # withheld number to enrich. Writing it here would claim a withholding that did
                # not happen; the refusal itself is returned to the client.
                continue
            record["audit_route"] = route
            record["audit_np_core_version"] = __version__
            records.append(record)
    _write_quarantine_sink(quarantined, route=route)
    if not records:
        return
    try:
        target = policy.write_audit_record({"route": route, "records": records})
        # **The sink's path is NOT published.** An earlier version wrote `path` and
        # `last_n_records` into `rt.model_status`, which every route returns under
        # `provenance.models` — so the server's filesystem layout and a running count of
        # withheld records appeared in every response, contradicting the docstring above and
        # also injecting a non-model `_audit_sink` entry into `/api/models`. The sink is for an
        # operator with filesystem access; the API says only that it ran.
        _AUDIT_SINK_STATE.clear()
        _AUDIT_SINK_STATE.update({"written": True, "records_this_request": len(records)})
    except Exception as exc:  # a local sink must never break a request
        _AUDIT_SINK_STATE.clear()
        _AUDIT_SINK_STATE.update({"written": False, "reason": type(exc).__name__})


def _ensemble_for(
    canonical_smiles: str,
    target_ids: list[str],
    by_model: dict[str, list[Prediction]],
    target_lookup: dict[str, dict[str, Any]],
):
    """Run the meta-ensemble when it is loaded, with per-target context."""
    rt = get_runtime()
    if rt.ensemble is None:
        return {}
    compatible, reason = _ensemble_compatible(rt)
    if not compatible:
        rt.model_status.setdefault("cns_ensemble", {})
        rt.model_status["cns_ensemble"] = {"loaded": False, "reason": reason}
        return {}
    results = {}
    for tid in target_ids:
        preds = {m: next((p for p in plist if p.target_id == tid), None) for m, plist in by_model.items()}
        preds = {m: p for m, p in preds.items() if p is not None}
        tgt = target_lookup.get(tid, {})
        applicability = _applicability_from_predictions(preds)

        # The domain gate, computed from the *same* predictions the ensemble is about to see.
        #
        # **This was missing in the first Phase 3.2 integration, and its absence inverted the
        # phase's premise**: `combine()` keyed on `domain_gate_eligible`, but nothing put that
        # key in the context, so the gate always took its "absent" branch and never withheld.
        # The ensemble was therefore strictly *more* permissive than before the phase — it
        # stopped withholding on `applicability_in_domain` (correct) without starting to
        # withhold on a validated exclusion (the whole point). Measured on the real route: 33
        # ensemble scores published that the parent commit withheld.
        #
        # Using `domain_gate_for` rather than reading `applicability` guarantees the gate is
        # the same object the assessment describes, so the payload cannot say one thing and
        # the ensemble do another.
        from ..models.applicability import domain_gate_for

        gate = domain_gate_for(preds)
        gate_models = sorted(
            k for k, v in (getattr(gate, "contributing_models", None) or {}).items()
            if v.get("eligible")
        )
        context = {
            "target_family": tgt.get("family"),
            "n_training_ligands": tgt.get("n_training_ligands", 0),
            "target_in_training": tgt.get("target_in_training", False),
            "max_similarity_to_ligands": _max_sim(preds),
            # Kept so pre-Phase-3.2 stackers still load; `combine()` no longer reads it.
            "applicability_in_domain": (
                applicability.in_domain if applicability is not None else None
            ),
            "domain_gate_eligible": bool(getattr(gate, "eligible", False)),
            "domain_tier": getattr(gate, "tier", None),
            "domain_validation_status": getattr(gate, "validation_status", None),
            "domain_gate_models": gate_models,
            "scientific_validity_issue": ENSEMBLE_META_MODEL_ISSUE,
        }
        results[tid] = rt.ensemble.combine(target_id=tid, predictions=preds, context=context)
    return results


def _ensemble_compatible(rt) -> tuple[bool, str | None]:
    """Whether the loaded stacker matches the current feature definition.

    The ensemble artifact embeds the feature list it was fitted on. When the feature
    builder changes (this happened: two `*_missing` flags were added), an old artifact
    becomes unusable — and the honest response is to say so and run without it, not to
    raise inside a request or, worse, to pad the vector.
    """
    if rt.ensemble is None:
        # No artifact, no claim. The reason is produced by the caller from the load status, which
        # is projected at publication like every other status value. The previous version read
        # `rt.model_status["cns_ensemble"]["reason"]` raw — unreachable from any route today, but
        # one refactor away from republishing adapter text.
        return False, None
    probe = {
        mid: Prediction(
            model_id=mid, model_version="probe", target_id="TGT_PROBE",
            score=0.0, score_kind="raw", available=True,
        )
        for mid in rt.ensemble.model_ids
    }
    try:
        _x, names, _d = rt.ensemble.build_features(
            target_id="TGT_PROBE", predictions=probe,
            context={"n_training_ligands": 1, "target_family": "gpcr"},
        )
    except Exception as exc:  # pragma: no cover - defensive
        # Same split as every other failure surface: the client gets the category, the operator
        # gets the message. `f"...{exc}"` published a filesystem path through
        # `model_status["cns_ensemble"]["reason"]` on `/api/profile`, `/api/health`,
        # `/api/models` and `/api/reliability`.
        from ..diagnostics import describe, log_exception

        description = describe(exc, code="internal_error")
        log_exception(description, where="ensemble.build_features(probe)", error=exc)
        return False, f"feature builder failed: {description.public_message}"
    if rt.ensemble.coef is not None and len(names) != len(rt.ensemble.coef):
        return False, (
            f"artifact expects {len(rt.ensemble.coef)} features but the current builder "
            f"produces {len(names)}; retrain with scripts/train_models.py"
        )
    return True, None


def _max_sim(preds: dict[str, Prediction]) -> float | None:
    """The largest measured ligand similarity across the base models, or None.

    **Returns `None` when nothing was measured**, not `0.0`. The previous version returned
    `0.0` for "no measurement", which is indistinguishable from a genuinely measured zero — and
    this value feeds the ensemble feature `max_similarity_to_ligands`, whose coefficient is
    +0.9181. `_feature_vector` was specifically built to distinguish these with
    `*_missing` flags; returning `0.0` here erased the distinction upstream, so
    `max_similarity_to_ligands_missing` was always 0.0 on real requests.

    It also read a top-level `max_similarity` key that `boosted` does not write — its value
    lives under `domain_detail["signals"]["max_similarity"]` — so the measured similarity was
    silently replaced by the fallback.
    """
    vals: list[float] = []
    for p in preds.values():
        detail = p.domain_detail or {}
        v = detail.get("max_similarity")
        if not isinstance(v, (int, float)):
            signals = detail.get("signals")
            if isinstance(signals, dict):
                v = signals.get("max_similarity")
        if isinstance(v, (int, float)):
            vals.append(float(v))
    return max(vals) if vals else None


# ---------------------------------------------------------------------------
# Routes: platform
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": __version__, **get_runtime().ready()}


@app.get("/api/reliability")
def reliability_report() -> dict[str, Any]:
    """Applicability domain, calibration status and abstention policy, per model.

    Exposed separately from `/api/models` because these are **measurements**, not card
    metadata. The distinction is the whole point of Phase 3: the card previously *claimed* an
    applicability domain that did not exist, so anything reported here has to come from a
    fitted artifact or a measured calibration file rather than from a declaration.
    """
    rt = get_runtime()
    from ..models.abstention import DEFAULT_POLICY, POLICY_VERSION
    from ..models.domain_tiers import TIER_IN, TIER_MARGINAL, TIER_OUT, TIER_UNKNOWN

    calibration: dict[str, Any] | None = None
    from .runtime import DATA as _DATA

    calib_path = _DATA / "benchmarks" / "calibration_analysis.json"
    if calib_path.exists():
        try:
            raw = json.loads(calib_path.read_text(encoding="utf-8"))
            # `json.loads` succeeding is not the document being well formed: Python's parser
            # accepts NaN and Infinity, and any string can be a key. Every field is projected by
            # semantics, and the dynamic `per_target` / `by_family` keys are checked against
            # vocabularies rather than copied.
            calibration = schemas.sanitize_calibration(
                raw,
                target_ids=([r.target_id for r in rt.registry.records] if rt.registry else ()),
                # Phase 3.8.5: the calibration file carries no model id, so the scope must be named
                # here. The file is produced by `scripts/calibrate_models.py`, which fits the boosted
                # classifier; a gate that cannot name the model cannot decide whether its metrics are
                # qualified, and withholding is the safe answer.
                model_id=CALIBRATION_MODEL_ID,
                # RT-05: family membership comes from the registry, not from the document being
                # audited. Without this a document that omitted a held member would describe a smaller
                # family and be judged against it.
                family_registry=(
                    {r.target_id: getattr(r, "family", None) for r in rt.registry.records}
                    if rt.registry else None
                ),
            )
        except (OSError, json.JSONDecodeError):
            calibration = None

    domain_status: dict[str, Any] = {}
    for model_id, adapter in rt.models.items():
        domain = getattr(adapter, "domain", None)
        if domain is None:
            domain_status[model_id] = {
                "attached": False,
                "reason": (
                    "no applicability reference is stored on this artifact; predictions report "
                    "in_domain=null, which means 'not determined', not 'in domain'"
                ),
            }
            continue
        domain_status[model_id] = {
            "attached": True,
            # Every field here comes from the model object or the artifact, so it is projected
            # by field. The validation fields below are published **only** from this projection,
            # so a route cannot re-read the raw attribute and publish a second, unvalidated copy.
            "thresholds": schemas.sanitize_domain_thresholds(domain.thresholds.to_dict()),
            "n_targets_with_reference": len(getattr(domain, "_ligand_fps", {})),
            "tiers": [TIER_IN, TIER_MARGINAL, TIER_OUT, TIER_UNKNOWN],
            # `validation_status` is read from the artifact's own thresholds — the same value
            # `thresholds.to_dict()` reports. An earlier version hardcoded "provisional: …"
            # here, which contradicted the artifact (both shipped domains record
            # "unvalidated") in the one endpoint whose purpose is to prove provenance.
            "validation_status": schemas.sanitize_domain_thresholds(
                domain.thresholds.to_dict()
            ).get("validation_status"),
            "validation_protocol": schemas.sanitize_domain_thresholds(
                domain.thresholds.to_dict()
            ).get("validation_protocol"),
            "validated_population": schemas.sanitize_domain_thresholds(
                domain.thresholds.to_dict()
            ).get("validated_population"),
        }

    return {
        "applicability_domain": domain_status,
        "calibration": calibration,
        "abstention_policy": {
            "version": POLICY_VERSION,
            "min_positives": DEFAULT_POLICY.min_positives,
            "abstain_on_out_of_domain": DEFAULT_POLICY.abstain_on_out_of_domain,
            "abstain_on_marginal": DEFAULT_POLICY.abstain_on_marginal,
            "abstain_on_uncalibrated": DEFAULT_POLICY.abstain_on_uncalibrated,
            "reasons": [r.value for r in _abstention_reasons()],
        },
        "uncertainty": {
            "served_components": ["isotonic_residual_sd", "1/sqrt(n_positives)"],
            "kind": "empirical",
            "not_served": (
                "no epistemic estimate is served: seed-ensemble and bootstrap spreads are "
                "implemented (np_core.models.uncertainty) but no multi-seed ensemble is fitted"
            ),
        },
        "note": (
            "Everything here is measured from a fitted artifact or a calibration file. A model "
            "whose card claims a capability that is absent from this block does not have it."
        ),
        "provenance": _platform_provenance(),
    }


def _abstention_reasons():
    from ..models.abstention import AbstentionReason

    return list(AbstentionReason)


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    rt = get_runtime()
    # **§6.1 Phase 3.3.4** — the trusted target ids come from the loaded registry, so a
    # well-formed id that no target actually has is rejected rather than published as "supported".
    trusted_target_ids = [r.target_id for r in rt.registry.records] if rt.registry else []

    cards: list[dict[str, Any]] = []
    for model_id, adapter in rt.models.items():
        described = adapter.describe()
        # `describe()` is not our static text: `card` comes from the **artifact file** and
        # `unavailable_reason` from the adapter's own `is_available()`. Both published verbatim,
        # and a stored card string carrying a build path reached the wire — measured by the
        # Phase 3.3.2 review. Project it like any other adapter-supplied value.
        safe = schemas.sanitize_model_card(described, target_ids=trusted_target_ids)
        if safe is not None:
            cards.append(safe)
    for model_id, status in schemas.sanitize_model_status(rt.model_status).items():
        # The ensemble is not a ModelAdapter and is reported in its own block below, so
        # listing it here as well produced "available: false, reason: null" for a model
        # that was in fact loaded. One model, one entry, one truth.
        if model_id == "cns_ensemble" or model_id in rt.models:
            continue
        cards.append(
            {
                "model_id": model_id,
                "available": False,
                # Already projected: `sanitize_model_status` dropped any value that was not a
                # bounded, path-free string, and substituted a generic sentence for a failed
                # model. A raw adapter string never reaches here.
                "unavailable_reason": status.get("reason")
                or "artifact or dependency missing; see runtime status",
                "card": None,
            }
        )
    ensemble_info: dict[str, Any]
    if rt.ensemble is not None:
        # Every value here comes from `cns_ensemble.json`, including `feature_names`, which
        # decides the keys of `feature_importance`. Projected by field, with the feature names
        # checked against the declared stacker vocabulary.
        ensemble_info = {
            "available": False,
            "loaded": True,
            "serving_blocked": True,
            "scientific_validity_issue": ENSEMBLE_META_MODEL_ISSUE,
            "serving_note": (
                "the pooled OOF meta-model was fitted against a label matrix containing "
                "known inactive-as-positive contamination; retraining and independent "
                "validation are required before serving ensemble scores"
            ),
            **schemas.sanitize_ensemble_metadata(
                version=rt.ensemble.version,
                n_train=rt.ensemble.n_train,
                model_ids=rt.ensemble.model_ids,
                feature_importance=rt.ensemble.feature_importance(),
                oof_hash=rt.ensemble.oof_hash,
                # **§6.3** — the feature vocabulary is built from the trusted catalog, not from
                # the artifact's own `model_ids`.
                trusted_model_ids=schemas.TRUSTED_MODEL_IDS,
            ),
        }
    else:
        ensemble_status = schemas.sanitize_model_status(rt.model_status).get("cns_ensemble", {})
        ensemble_info = {
            "model_id": "cns_ensemble",
            "available": False,
            "unavailable_reason": ensemble_status.get("reason"),
        }
    return {
        "models": cards,
        "ensemble": ensemble_info,
        "coverage": _coverage_summary(rt),
        "provenance": _platform_provenance(),
    }


def _coverage_summary(rt) -> dict[str, Any]:
    """State the models' target coverage, because a gap is not a negative prediction.

    The models are fitted on a subset of the registry (`--max-targets`), so many registry
    targets receive no score at all. A user seeing "no coverage" needs to know that this is
    a training-scope limit rather than a statement about the molecule.
    """
    registry_ids = {r.target_id for r in rt.registry.records} if rt.registry else set()
    covered: set[str] = set()
    per_model: dict[str, int] = {}
    for model_id, adapter in rt.models.items():
        try:
            supported = set(adapter.supported_targets())
        except Exception:  # pragma: no cover - defensive
            supported = set()
        per_model[model_id] = len(supported)
        covered |= supported
    return {
        "registry_targets": len(registry_ids),
        "targets_with_any_model": len(covered & registry_ids),
        "targets_without_any_model": len(registry_ids - covered),
        "per_model": per_model,
        "note": (
            "models are trained on a subset of the registry; a target without a model has "
            "no score, which is a coverage gap and not evidence of inactivity"
        ),
    }


@app.get("/api/datasets")
def list_datasets() -> dict[str, Any]:
    """Datasets known to the runtime.

    ``manifest`` is the **training** set the models were fitted on; ``manifests``
    maps every manifest on disk by dataset id. The external validation set is
    listed there but is never reported as the training dataset — conflating the
    two would present out-of-distribution numbers as internal ones.
    """
    rt = get_runtime()
    return {
        # A SQL row is not a public document: `dataset_version` has a `path` column, and the raw
        # manifests carry `activity_file`, `compound_file`, `target_registry_file` and `archive`.
        "datasets": [
            row for row in (
                schemas.sanitize_dataset_record(r)
                for r in (rt.store.list_datasets() if rt.store else [])
            ) if row is not None
        ],
        "manifest": schemas.sanitize_dataset_manifest(rt.dataset_manifest),
        "manifests": {
            key: projected
            for key, projected in (
                (k, schemas.sanitize_dataset_manifest(v))
                for k, v in (rt.dataset_manifests or {}).items()
                # **F3.** `isinstance(k, str)` let a path and `../up` through as public JSON keys.
                if isinstance(k, str) and schemas.sanitize_dataset_key(k) is not None
            )
            if projected is not None
        },
        "training_dataset_id": schemas.sanitize_public_text_tree(
            rt.dataset_manifest.get("dataset_id")
        )
        if rt.dataset_manifest
        else None,
    }


# ---------------------------------------------------------------------------
# Routes: targets
# ---------------------------------------------------------------------------


@app.get("/api/targets")
def list_targets(
    family: str | None = None,
    system: str | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    rt = get_runtime()
    if rt.registry is None:
        return _error("REGISTRY_UNAVAILABLE", "target registry is not loaded", 503)
    fam = family if family in {
        "gpcr", "transporter", "ion_channel", "enzyme", "nuclear_receptor", "kinase", "other"
    } else None
    records = rt.registry.filter(family=fam, system=system)  # type: ignore[arg-type]
    if search:
        q = search.lower()
        records = [
            r for r in records
            if q in r.gene_symbol.lower() or q in r.protein_name.lower()
        ]
    return {
        "count": len(records),
        "coverage": rt.registry.coverage_report(),
        "targets": [r.to_dict() for r in records],
    }


@app.get("/api/targets/{key}")
def get_target(key: str = Path(..., min_length=1, max_length=128)) -> Any:
    rt = get_runtime()
    if rt.registry is None:
        return _error("REGISTRY_UNAVAILABLE", "target registry is not loaded", 503)
    record = rt.registry.resolve(key)
    if record is None:
        return _error(
            "TARGET_NOT_FOUND",
            "no target matches that identifier; try a gene symbol (HTR2A), a UniProt "
            "accession (P28223), a ChEMBL target id (CHEMBL224), or an internal id",
            404,
        )
    store = rt.store
    n_experimental = 0
    if store is not None:
        rows = store.experimental_for_target(record.target_id, limit=1)
        n_experimental = len(rows)
    return {"target": record.to_dict(), "has_stored_evidence": n_experimental > 0}


# ---------------------------------------------------------------------------
# Routes: chemistry
# ---------------------------------------------------------------------------


@app.post("/api/standardize")
def standardize_route(payload: StructureInput) -> Any:
    structure, err = _standardize_or_error(payload)
    if err is not None:
        return err
    from rdkit import Chem

    mol = Chem.MolFromSmiles(structure.canonical_smiles)
    return {
        "structure": structure.to_dict(),
        "identity_key": structure.identity_key,
        "identity_kind": structure.identity_kind,
        "descriptors": compute_descriptors(mol) if mol is not None else None,
        "cns_descriptors": cns_drug_likeness(mol) if mol is not None else None,
        "descriptor_set_version": DESCRIPTOR_SET_VERSION,
        "descriptor_names": list(DESCRIPTOR_NAMES),
        "provenance": _platform_provenance(),
    }


# ---------------------------------------------------------------------------
# Routes: evidence
# ---------------------------------------------------------------------------


@app.post("/api/evidence")
def evidence_route(payload: EvidenceInput) -> Any:
    rt = get_runtime()
    try:
        structure = standardize(payload.structure, compute_tautomer=False)
    except ChemError as exc:
        return _chem_error_response(exc)
    if rt.registry is None:
        return _error("REGISTRY_UNAVAILABLE", "target registry is not loaded", 503)
    target = rt.registry.resolve(payload.target)
    if target is None:
        # The submitted value is not echoed: it is caller-controlled text, and the code already
        # says what went wrong.
        return _error("TARGET_NOT_FOUND", "target not found in the registry", 404)
    key = compound_key(structure.inchikey, structure.canonical_smiles)
    records = rt.store.experimental_for_compound(key, target_id=target.target_id) if rt.store else []
    mechanism = None
    if payload.mechanism:
        try:
            mechanism = Mechanism(payload.mechanism)
        except ValueError:
            return _error(
                "UNKNOWN_MECHANISM",
                "mechanism is not in the supported vocabulary",
                422,
                {"allowed": [m.value for m in Mechanism]},
            )
    if mechanism is None:
        # No caller-supplied claim: default to the consumer-safe dominant mechanism (functional
        # evidence only), never a binding source annotation (Phase 3.9.1.1).
        from ..profile.builder import _dominant_mechanism

        mechanism = _dominant_mechanism(records) if records else None
    assessment = assess_evidence(
        records,
        compound_id=key,
        target_id=target.target_id,
        mechanism=mechanism,
    )
    return {
        "compound": {
            "compound_id": key,
            "canonical_smiles": structure.canonical_smiles,
            "inchikey": structure.inchikey,
        },
        "target": target.to_dict(),
        "records": [r.to_dict() for r in records],
        "assessment": assessment.to_dict(),
        "conflicts": [c.to_dict() for c in find_conflicts(records)],
        "provenance": _platform_provenance(),
    }


@app.get("/api/evidence/{compound_id}")
def evidence_for_compound(compound_id: str, target: str | None = None) -> Any:
    rt = get_runtime()
    if rt.store is None:
        return _error("STORE_UNAVAILABLE", "evidence store is not loaded", 503)
    rows = rt.store.experimental_for_compound(compound_id, target_id=target)
    return {
        "compound_id": compound_id,
        "count": len(rows),
        "by_target": rt.store.evidence_summary_by_target(compound_id),
        "records": [r.to_dict() for r in rows],
    }


# ---------------------------------------------------------------------------
# Routes: prediction + profile
# ---------------------------------------------------------------------------


@app.post("/api/profile")
def profile_route(payload: ProfileInput) -> Any:
    rt = get_runtime()
    structure, err = _standardize_or_error(payload)
    if err is not None:
        return err
    if rt.registry is None:
        return _error("REGISTRY_UNAVAILABLE", "target registry is not loaded", 503)

    if payload.targets:
        resolved = []
        unresolved = []
        for key in payload.targets:
            rec = rt.registry.resolve(key)
            (resolved.append(rec) if rec else unresolved.append(key))
        if not resolved:
            return _error(
                "NO_TARGETS_RESOLVED",
                "none of the requested targets could be resolved",
                404,
                # **§8.3** — the submitted identifiers are not echoed. A count and a safe
                # subset only: a path, a bidi string or a 200-character payload is
                # caller-controlled text and does not belong in a public `detail`.
                {
                    "unresolved_count": len(unresolved),
                    "unresolved": [
                        u for u in (_safe_identifier(x) for x in unresolved[:20])
                        if u is not None
                    ],
                },
            )
        target_records = [r.to_dict() for r in resolved]
    else:
        target_records = [r.to_dict() for r in rt.registry.records]

    if len(target_records) > payload.max_targets:
        target_records = target_records[: payload.max_targets]

    target_ids = [t["target_id"] for t in target_records]
    by_model, models_used = _predictions_for(structure.canonical_smiles, target_ids)
    # The audit record for anything the policy withheld. Written to local disk; never returned.
    _write_audit_sink(by_model, route="/api/profile")

    key = compound_key(structure.inchikey, structure.canonical_smiles)
    experimental = (
        rt.store.experimental_for_compound(key) if rt.store is not None else []
    )
    experimental = _limit_experimental_per_target(
        experimental, target_ids, payload.max_experimental_per_target
    )

    # Training-coverage context used by the ensemble context features.
    target_lookup: dict[str, dict[str, Any]] = {}
    ligand_counts: dict[str, int] = {}
    if rt.dataset_manifest:
        for tid, n in (rt.dataset_manifest.get("per_target") or {}).items():
            ligand_counts[tid] = int(n)
    for t in target_records:
        target_lookup[t["target_id"]] = {
            "family": t["family"],
            "n_training_ligands": ligand_counts.get(t["target_id"], 0),
            "target_in_training": t["target_id"] in ligand_counts,
        }

    ensemble_results = _ensemble_for(structure.canonical_smiles, target_ids, by_model, target_lookup)

    profile = build_profile(
        structure=structure,
        compound_id=key,
        target_records=target_records,
        predictions_by_model=by_model,
        ensemble_results=ensemble_results,
        experimental=experimental,
        models_used=models_used,
        dataset_manifest=rt.dataset_manifest,
    )
    # One ledger for the whole document: the profile blocks (compound, experimental records,
    # applicability, mechanism paths) go through the declared schemas too, and anything they
    # quarantine is recorded with digests in the local sink.
    ledger = schemas.QuarantineLedger()
    body = schemas.build_profile_body(profile, ledger=ledger)
    _write_quarantine_sink(ledger.records, route="/api/profile")
    return schemas.build_profile_document(
        summary=profile.summary(),
        profile=body,
        provenance=_platform_provenance(),
    )


@app.post("/api/predict")
def predict_route(payload: ProfileInput) -> Any:
    """Predictions only — no evidence, no mechanisms. The narrowest useful call."""
    rt = get_runtime()
    structure, err = _standardize_or_error(payload)
    if err is not None:
        return err
    if rt.registry is None:
        return _error("REGISTRY_UNAVAILABLE", "target registry is not loaded", 503)
    if payload.targets:
        recs = [rt.registry.resolve(k) for k in payload.targets]
        target_records = [r.to_dict() for r in recs if r is not None]
    else:
        target_records = [r.to_dict() for r in rt.registry.records][: payload.max_targets]
    target_ids = [t["target_id"] for t in target_records]
    by_model, models_used = _predictions_for(structure.canonical_smiles, target_ids)
    _write_audit_sink(by_model, route="/api/predict")
    # The response is **constructed from the declared schema**, not assembled here and filtered
    # afterwards. `predictions` holds records already built by `policy.serialize`; the envelope
    # is `schemas.PublicPredictResponse`'s declared shape, so a route cannot add a channel.
    return schemas.build_predict_document(
        compound={
            "canonical_smiles": structure.canonical_smiles,
            "inchikey": structure.inchikey,
        },
        predictions=policy.serialize_all(by_model),
        models_used=models_used,
        abstention_policy={
            "version": __import__(
                "np_core.models.abstention", fromlist=["POLICY_VERSION"]
            ).POLICY_VERSION,
            "note": (
                "A prediction with abstention.abstained=true carries no score, and the model's "
                "computed number is absent from this response entirely — not only from `score`. "
                "It is recorded in the local audit sink (data/audit/, no route serves it) for "
                "reviewers. Absence is never rendered as 0.0. Fields the public schema does not "
                "declare are quarantined rather than published: `diagnostics_status: partial` "
                "says part of the optional block was withheld from release, and the quarantine "
                "sink records which field path, without the value."
            ),
        },
        note=(
            "Every score is a model output. score_kind says how to read it; a 'z_score' is "
            "not a probability and a 'probability' is conditional on the model's negative "
            "construction."
        ),
        provenance=_platform_provenance(),
    )


# ---------------------------------------------------------------------------
# Routes: mechanism + report
# ---------------------------------------------------------------------------


@app.post("/api/mechanism")
def mechanism_route(payload: ProfileInput) -> Any:
    """Mechanism graph for this compound.

    Route audit (recorded rather than assumed): this handler builds the curated backbone and
    links **experimental** records only — `link_compound_predictions` is not called here, so the
    response carries no prediction today. It is nevertheless constructed through
    `schemas.build_mechanism_document`, whose declared edge schema gives ``evidence.score`` the
    prediction-score kind, so a future change that starts linking predictions cannot bypass the
    boundary by using this route.
    """
    rt = get_runtime()
    structure, err = _standardize_or_error(payload)
    if err is not None:
        return err
    key = compound_key(structure.inchikey, structure.canonical_smiles)
    graph = build_backbone()
    experimental = rt.store.experimental_for_compound(key) if rt.store else []
    if experimental:
        link_compound_evidence(graph, compound_id=key, evidence_records=experimental)
    paths = graph.paths_from(key, max_depth=4, max_paths=60) if experimental else []
    ledger = schemas.QuarantineLedger()
    document = schemas.build_mechanism_document(
        compound_id=key,
        graph_size=len(graph),
        status_counts=graph.status_counts(),
        paths=[p.to_dict() for p in paths],
        note=(
            "A path's weakest edge determines what it supports. Paths ending in a phenotype "
            "are hypotheses unless every edge on them is experimental. A source action "
            "annotation on a binding measurement is a separate annotated edge and is not a "
            "functional effect demonstrated by that assay."
        ),
        ledger=ledger,
    )
    _write_quarantine_sink(ledger.records, route="/api/mechanism")
    return document


@app.post("/api/report", response_class=PlainTextResponse)
def report_route(payload: ProfileInput) -> Any:
    """Reproducible Markdown research report — the artefact a user actually keeps."""
    rt = get_runtime()
    structure, err = _standardize_or_error(payload)
    if err is not None:
        return err
    if rt.registry is None:
        return _error("REGISTRY_UNAVAILABLE", "target registry is not loaded", 503)

    target_records = (
        [r.to_dict() for r in (rt.registry.resolve(k) for k in payload.targets) if r]
        if payload.targets
        else [r.to_dict() for r in rt.registry.records]
    )[: payload.max_targets]
    target_ids = [t["target_id"] for t in target_records]
    by_model, models_used = _predictions_for(structure.canonical_smiles, target_ids)
    _write_audit_sink(by_model, route="/api/report")
    key = compound_key(structure.inchikey, structure.canonical_smiles)
    experimental = rt.store.experimental_for_compound(key) if rt.store else []
    experimental = _limit_experimental_per_target(
        experimental, target_ids, payload.max_experimental_per_target
    )

    manifest = rt.dataset_manifest or {}
    lines: list[str] = []
    lines.append(f"# CNS pharmacology research report — {structure.inchikey or key}")
    lines.append("")
    lines.append("> Generated by np-core. Predictions and measurements are reported in "
                 "separate sections and are never merged into one number.")
    lines.append("")
    lines.append("## 1. Structure")
    lines.append("")
    lines.append(f"- input format: `{structure.input_format}`")
    lines.append(f"- input (verbatim, first 400 chars): `{structure.raw[:400]}`")
    lines.append(f"- canonical SMILES: `{structure.canonical_smiles}`")
    lines.append(f"- InChIKey: `{structure.inchikey}`")
    lines.append(f"- formula: {structure.molecular_formula}; MW {structure.molecular_weight:.2f}")
    lines.append(f"- formal charge: {structure.formal_charge:+d}")
    lines.append(f"- undefined stereocentres: {structure.undefined_stereo_centres}")
    if structure.removed_fragments:
        lines.append(f"- removed fragments: {', '.join(structure.removed_fragments)}")
    lines.append("")
    lines.append("### Standardization transforms")
    lines.append("")
    lines.append("| step | rule | fired | before | after |")
    lines.append("| --- | --- | --- | --- | --- |")
    for t in structure.transforms:
        lines.append(
            f"| {t.step} | {t.rule} | {t.fired} | `{(t.before_smiles or '')[:60]}` | "
            f"`{(t.after_smiles or '')[:60]}` |"
        )
    lines.append("")
    for w in structure.warnings:
        lines.append(f"> **warning** {w}")
    lines.append("")
    lines.append("## 2. Reproducibility block")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(schemas.build_provenance_block(_platform_provenance()), indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## 3. Experimental evidence held for this compound")
    lines.append("")
    if not experimental:
        lines.append(
            "No stored experimental measurement exists for this compound at the selected "
            "targets. **This is not evidence of inactivity.**"
        )
    else:
        by_target: dict[str, list] = {}
        for r in experimental:
            by_target.setdefault(r.target_id, []).append(r)
        for tid, rows in sorted(by_target.items()):
            assessment = assess_evidence(rows, compound_id=key, target_id=tid)
            lines.append(f"### {tid}")
            lines.append("")
            lines.append(
                f"- records: {assessment.n_records}; independent publication groups: "
                f"{assessment.n_independent}"
            )
            lines.append(
                f"- evidence strength: **{assessment.evidence_strength:.2f}** "
                "(descriptive index, *not* a probability)"
            )
            lines.append("")
            lines.append(
                "| endpoint | value | unit | qualifier | assay modality | source action annotation | "
                "functional effect | mechanism | evidential scope | technique | source | record |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
            for r in rows:
                scope = r.mechanism_scope
                if scope == "source_action_annotation_only":
                    mechanism_display = f"{r.mechanism.value} (source annotation only)"
                elif scope == "functional_effect_supported":
                    mechanism_display = r.mechanism.value
                elif scope == "functional_effect_unknown":
                    mechanism_display = f"{r.mechanism.value} (effect unknown)"
                elif scope == "binding_observation":
                    mechanism_display = f"{r.mechanism.value} (binding observation)"
                else:
                    mechanism_display = f"{r.mechanism.value} (scope unclassified)"
                lines.append(
                    f"| {r.endpoint.value} | {r.value:g} | {r.unit} | {r.qualifier.value} | "
                    f"{r.assay_modality or 'not recorded'} | "
                    f"{r.source_action_type or '—'} | "
                    f"{r.functional_effect if r.functional_effect is not None else 'NULL (not applicable)'} | "
                    f"{mechanism_display} | {scope} | {r.assay.technique.value} | "
                    f"{r.attribution.source if r.attribution else ''} | "
                    f"{r.attribution.record_id if r.attribution else ''} |"
                )
            lines.append("")
            lines.append(
                "_A source action annotation on a binding-category assay is depositor testimony "
                "attached to that record; it is not a functional effect demonstrated by the "
                "binding measurement. Only rows with evidential scope `functional_effect_supported` "
                "carry a functional effect established in this report._"
            )
            lines.append("")
            conflicts = find_conflicts(rows)
            for c in conflicts:
                lines.append(f"> **conflict** {c.note}")
            lines.append("")
    lines.append("## 4. Computational predictions")
    lines.append("")
    if not by_model:
        lines.append("No model artifact is loaded, so no prediction is reported.")
    else:
        for model_id, plist in by_model.items():
            meta = next((m for m in models_used if m.get("model_id") == model_id), {})
            lines.append(f"### {model_id} (version {meta.get('version', '?')})")
            lines.append("")
            lines.append(f"- computes: {meta.get('computes', 'n/a')}")
            lines.append(f"- does **not** compute: {meta.get('does_not_compute', 'n/a')}")
            lines.append("")
            # Scores of different kinds are not comparable and must not share a ranking.
            # The previous version sorted every prediction in one list by `p.score`
            # through an `if`/`else` whose branches were identical, so a z-score of 3.0
            # outranked a probability of 0.9 and the single "score" column asserted a
            # common scale that does not exist.
            #
            # Every row is built from `policy.serialize`, so the report cannot print a score
            # the policy withheld. Before this, section 4 read `p.score` straight off the
            # `Prediction` and reproduced a withheld number as a normal table row — the report
            # is a *kept artefact*, so that leak outlived the request that produced it.
            #
            # The classification and the row values come from
            # `schemas.group_report_rows`, which reads only the declared keys of the released
            # records: rows of different score kinds never share a ranking, and a withheld
            # prediction never becomes a table row.
            report = schemas.group_report_rows([policy.serialize(p) for p in plist])
            if report.uncovered:
                lines.append(
                    f"_{report.uncovered} target(s) are not covered by this model and receive "
                    "no score at all; they are omitted rather than scored zero._"
                )
                lines.append("")
            for kind, items in sorted(report.by_kind.items()):
                lines.append(f"#### score kind: `{kind}`")
                if kind != "probability":
                    lines.append(
                        "_Not a probability. Comparable only within this score kind and this model._"
                    )
                lines.append("")
                lines.append("| target | score | in domain | uncertainty |")
                lines.append("| --- | --- | --- | --- |")
                for row in items[:25]:
                    lines.append(
                        f"| {row.target_id} | {row.score_text} | {row.in_domain} | "
                        f"{row.uncertainty_text} |"
                    )
                lines.append("")
            if report.withheld:
                lines.append(f"#### withheld by the abstention policy ({len(report.withheld)})")
                lines.append("")
                lines.append(
                    "_The model computed a number for these pairs, but the policy does not "
                    "present it as a prediction. **The number itself is not printed.** A report "
                    "is an artefact a user keeps and forwards, so printing it here would publish "
                    "the value the policy withheld, in a document that outlives the request. The "
                    "decision, its rule and its reason are reported; the value is in the local "
                    "audit sink (data/audit/), which no route serves._"
                )
                lines.append("")
                lines.append("| target | value | reason | why |")
                lines.append("| --- | --- | --- | --- |")
                for row in sorted(report.withheld, key=lambda x: x.target_id)[:25]:
                    lines.append(
                        f"| {row.target_id} | withheld | `{row.reason}` | {row.message} |"
                    )
                lines.append("")
    lines.append("## 5. What this report does not say")
    lines.append("")
    for lim in [
        "It does not report an experimentally measured affinity for this compound unless a "
        "record with a source id appears in section 3.",
        "It does not convert a model score into a probability of binding or of clinical effect.",
        "It does not infer agonism, antagonism or efficacy from binding data; a source action "
        "annotation shown beside a binding measurement is labelled as source annotation only.",
        "It does not report a dose, a therapeutic window, or a safety margin.",
        "Dark matter ('no evidence') is reported as absent, never as negative.",
    ]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)
