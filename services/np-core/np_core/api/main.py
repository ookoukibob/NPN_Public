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
from typing import Any, Literal

from fastapi import Body, FastAPI, Query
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
from ..models.applicability import DescriptorDomain, SimilarityDomain, assess_applicability
from ..models.base import Prediction
from ..models.ensemble import EnsembleMetaModel
from ..profile.builder import build_profile
from .runtime import get_runtime

app = FastAPI(
    title="np-core CNS pharmacology intelligence API",
    version=__version__,
    description=(
        "Structure standardization, CNS target prediction, evidence assessment and "
        "mechanistic mapping. Every prediction is kept separate from every measurement."
    ),
)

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
    targets: list[str] | None = Field(
        default=None, description="Target ids / gene symbols / UniProt accessions; omit for the registry"
    )
    max_targets: int = 80
    max_experimental_per_target: int = 50


class EvidenceInput(BaseModel):
    structure: str
    target: str
    mechanism: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _error(code: str, message: str, status: int = 400, detail: dict | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "detail": detail or {}}},
    )


def _chem_error_response(exc: ChemError) -> JSONResponse:
    status = 422
    return _error(exc.code.value, exc.message, status, exc.detail)


def _platform_provenance() -> dict[str, Any]:
    rt = get_runtime()
    manifest = rt.dataset_manifest or {}
    return {
        "np_core_version": __version__,
        "descriptor_set_version": DESCRIPTOR_SET_VERSION,
        "target_registry_version": rt.registry.version if rt.registry else None,
        "dataset": (
            {
                "dataset_id": manifest.get("dataset_id"),
                "created_at": manifest.get("created_at"),
                "activity_sha256": manifest.get("activity_sha256"),
                "n_rows": manifest.get("n_rows"),
                "source": manifest.get("source"),
                "source_license": manifest.get("source_license"),
            }
            if manifest
            else None
        ),
        "models": rt.model_status,
    }


def _standardize_or_error(payload: StructureInput):
    try:
        return standardize(
            payload.structure, payload.format, compute_tautomer=payload.compute_tautomer
        ), None
    except ChemError as exc:
        return None, _chem_error_response(exc)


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
            by_model[model_id] = preds
            card = adapter.card
            used.append(
                {
                    "model_id": model_id,
                    "version": card.version,
                    "task": card.task,
                    "display_name": card.display_name,
                    "computes": card.computes,
                    "does_not_compute": card.does_not_compute,
                    "n_predictions": len(preds),
                    "available": True,
                }
            )
        except Exception as exc:  # a broken adapter must not take the request down
            rt.model_status[model_id] = {
                "loaded": False,
                "reason": f"adapter failed at request time: {exc}",
            }
            used.append(
                {
                    "model_id": model_id,
                    "available": False,
                    "failure_kind": "adapter_exception",
                    "error": str(exc),
                    "note": (
                        "this model is unavailable for this request; its absence is a "
                        "failure, not a negative prediction"
                    ),
                }
            )
    return by_model, used


def _applicability_from_predictions(preds: dict[str, Prediction]):
    """Single source of truth: `np_core.models.applicability.derive_applicability`.

    This function used to be a *second* implementation of the same derivation, and the
    two disagreed (one said "borderline -> in domain", the other "any failure -> out"),
    so a single response could assert both. It now delegates.
    """
    from ..models.applicability import derive_applicability

    return derive_applicability(preds)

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
        context = {
            "target_family": tgt.get("family"),
            "n_training_ligands": tgt.get("n_training_ligands", 0),
            "target_in_training": tgt.get("target_in_training", False),
            "max_similarity_to_ligands": _max_sim(preds),
            "applicability_in_domain": (
                applicability.in_domain if applicability is not None else None
            ),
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
        return False, rt.model_status.get("cns_ensemble", {}).get("reason")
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
        return False, f"feature builder failed: {exc}"
    if rt.ensemble.coef is not None and len(names) != len(rt.ensemble.coef):
        return False, (
            f"artifact expects {len(rt.ensemble.coef)} features but the current builder "
            f"produces {len(names)}; retrain with scripts/train_models.py"
        )
    return True, None


def _max_sim(preds: dict[str, Prediction]) -> float:
    vals = []
    for p in preds.values():
        v = p.domain_detail.get("max_similarity")
        if isinstance(v, (int, float)):
            vals.append(float(v))
    return max(vals) if vals else 0.0


# ---------------------------------------------------------------------------
# Routes: platform
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": __version__, **get_runtime().ready()}


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    rt = get_runtime()
    cards: list[dict[str, Any]] = []
    for model_id, adapter in rt.models.items():
        cards.append(adapter.describe())
    for model_id, status in rt.model_status.items():
        # The ensemble is not a ModelAdapter and is reported in its own block below, so
        # listing it here as well produced "available: false, reason: null" for a model
        # that was in fact loaded. One model, one entry, one truth.
        if model_id == "cns_ensemble" or model_id in rt.models:
            continue
        cards.append(
            {
                "model_id": model_id,
                "available": False,
                "unavailable_reason": status.get("reason")
                or status.get("unavailable_reason")
                or "artifact or dependency missing; see runtime status",
                "card": None,
            }
        )
    ensemble_info: dict[str, Any]
    if rt.ensemble is not None:
        ensemble_info = {
            "model_id": "cns_ensemble",
            "available": True,
            "version": rt.ensemble.version,
            "n_train": rt.ensemble.n_train,
            "base_models": rt.ensemble.model_ids,
            "feature_importance": rt.ensemble.feature_importance(),
            "oof_hash": rt.ensemble.oof_hash,
        }
    else:
        ensemble_info = {
            "model_id": "cns_ensemble",
            "available": False,
            "unavailable_reason": rt.model_status.get("cns_ensemble", {}).get("reason"),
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
    rt = get_runtime()
    return {
        "datasets": rt.store.list_datasets() if rt.store else [],
        "manifest": rt.dataset_manifest,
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
def get_target(key: str) -> Any:
    rt = get_runtime()
    if rt.registry is None:
        return _error("REGISTRY_UNAVAILABLE", "target registry is not loaded", 503)
    record = rt.registry.resolve(key)
    if record is None:
        return _error(
            "TARGET_NOT_FOUND",
            f"no target matches '{key}'; try a gene symbol (HTR2A), a UniProt "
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
        return _error("TARGET_NOT_FOUND", f"no target matches '{payload.target}'", 404)
    key = compound_key(structure.inchikey, structure.canonical_smiles)
    records = rt.store.experimental_for_compound(key, target_id=target.target_id) if rt.store else []
    mechanism = None
    if payload.mechanism:
        try:
            mechanism = Mechanism(payload.mechanism)
        except ValueError:
            return _error(
                "UNKNOWN_MECHANISM",
                f"'{payload.mechanism}' is not in the mechanism vocabulary",
                422,
                {"allowed": [m.value for m in Mechanism]},
            )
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
                {"unresolved": unresolved},
            )
        target_records = [r.to_dict() for r in resolved]
    else:
        target_records = [r.to_dict() for r in rt.registry.records]

    if len(target_records) > payload.max_targets:
        target_records = target_records[: payload.max_targets]

    target_ids = [t["target_id"] for t in target_records]
    by_model, models_used = _predictions_for(structure.canonical_smiles, target_ids)

    key = compound_key(structure.inchikey, structure.canonical_smiles)
    experimental = (
        rt.store.experimental_for_compound(key) if rt.store is not None else []
    )
    experimental = [
        r for r in experimental if r.target_id in set(target_ids)
    ][: payload.max_experimental_per_target * max(1, len(target_ids))]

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
    return {
        "summary": profile.summary(),
        "profile": profile.to_dict(),
        "provenance": _platform_provenance(),
    }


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
    return {
        "compound": {
            "canonical_smiles": structure.canonical_smiles,
            "inchikey": structure.inchikey,
        },
        "predictions": {
            model_id: [p.to_dict() for p in plist] for model_id, plist in by_model.items()
        },
        "models_used": models_used,
        "note": (
            "Every score is a model output. score_kind says how to read it; a 'z_score' is "
            "not a probability and a 'probability' is conditional on the model's negative "
            "construction."
        ),
        "provenance": _platform_provenance(),
    }


# ---------------------------------------------------------------------------
# Routes: mechanism + report
# ---------------------------------------------------------------------------


@app.post("/api/mechanism")
def mechanism_route(payload: ProfileInput) -> Any:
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
    return {
        "compound_id": key,
        "graph_size": len(graph),
        "status_counts": graph.status_counts(),
        "n_paths": len(paths),
        "paths": [p.to_dict() for p in paths],
        "note": (
            "A path's weakest edge determines what it supports. Paths ending in a phenotype "
            "are hypotheses unless every edge on them is experimental."
        ),
    }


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
    key = compound_key(structure.inchikey, structure.canonical_smiles)
    experimental = rt.store.experimental_for_compound(key) if rt.store else []
    experimental = [r for r in experimental if r.target_id in set(target_ids)]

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
    lines.append(json.dumps(_platform_provenance(), indent=2))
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
            lines.append("| endpoint | value | unit | qualifier | mechanism | technique | source | record |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for r in rows:
                lines.append(
                    f"| {r.endpoint.value} | {r.value:g} | {r.unit} | {r.qualifier.value} | "
                    f"{r.mechanism.value} | {r.assay.technique.value} | "
                    f"{r.attribution.source if r.attribution else ''} | "
                    f"{r.attribution.record_id if r.attribution else ''} |"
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
            groups: dict[str, list] = {}
            for p in plist:
                if not getattr(p, "available", True):
                    continue
                groups.setdefault(p.score_kind, []).append(p)
            unavailable_count = sum(1 for p in plist if not getattr(p, "available", True))
            if unavailable_count:
                lines.append(
                    f"_{unavailable_count} target(s) are not covered by this model and receive "
                    "no score at all; they are omitted rather than scored zero._"
                )
                lines.append("")
            for kind, items in sorted(groups.items()):
                lines.append(f"#### score kind: `{kind}`")
                if kind != "probability":
                    lines.append(
                        "_Not a probability. Comparable only within this score kind and this model._"
                    )
                lines.append("")
                lines.append("| target | score | in domain | uncertainty |")
                lines.append("| --- | --- | --- | --- |")
                for p in sorted(items, key=lambda x: -x.score)[:25]:
                    lines.append(
                        f"| {p.target_id} | {p.score:.3f} | {p.in_domain} | "
                        f"{p.uncertainty if p.uncertainty is not None else '—'} |"
                    )
                lines.append("")
    lines.append("## 5. What this report does not say")
    lines.append("")
    for lim in [
        "It does not report an experimentally measured affinity for this compound unless a "
        "record with a source id appears in section 3.",
        "It does not convert a model score into a probability of binding or of clinical effect.",
        "It does not infer agonism, antagonism or efficacy from binding data.",
        "It does not report a dose, a therapeutic window, or a safety margin.",
        "Dark matter ('no evidence') is reported as absent, never as negative.",
    ]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)
