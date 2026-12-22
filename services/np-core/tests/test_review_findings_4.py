"""Regression tests for the Phase 3.2 post-integration review (R1-R8).

Each test pins a defect the independent reviewer proved and that the suite did not catch. The
common thread: the guards tested components in isolation and never asserted that the components
were *wired together* in the production request path.
"""

from __future__ import annotations

import ast
import inspect
import json
import math

import pytest
from fastapi.testclient import TestClient

import np_core.api.main as api_main
from np_core.api.main import app
from np_core.models.base import Prediction
from np_core.models.domain_tiers import DomainThresholds
from np_core.models.policy import serialize, serialize_audit


# ---------------------------------------------------------------------------
# R1 (P0) — the domain gate must reach combine() in the real request path
# ---------------------------------------------------------------------------


def test_api_main_sends_the_domain_gate():
    """The defining regression of Phase 3.2.

    The gate module was correct and fully tested in isolation, and `combine()` keyed on
    `domain_gate_eligible` — but `_ensemble_for` never put that key in the context, so the gate
    always took its "absent" branch. The ensemble was therefore *stricter* than nothing:
    it stopped withholding on the deprecated boolean (correct) without ever withholding on a
    validated exclusion (the point). Measured then: 33 ensemble scores published that the parent
    commit withheld.
    """
    # `inspect.getsource` on the imported module, so the test reads what is actually loaded.
    # Written as a single expression: an earlier version read
    #     open(...).read() if False else inspect.getsource(api_main)
    # which evaluates the live branch but reads like a disabled check.
    src = inspect.getsource(api_main)
    tree = ast.parse(src)
    sent = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    sent.add(key.value)
    for required in (
        "domain_gate_eligible",
        "domain_tier",
        "domain_validation_status",
        "domain_gate_models",
    ):
        assert required in sent, (
            f"api/main.py never puts {required!r} in the ensemble context; the gate is dead code"
        )


def test_a_validated_exclusion_withholds_the_ensemble_end_to_end():
    """Drives the real route with validated thresholds forced on the shipped artifacts."""
    with TestClient(app) as c:
        rt = api_main.get_runtime()
        saved: dict[str, DomainThresholds] = {}
        for mid, adapter in rt.models.items():
            dom = getattr(adapter, "domain", None)
            if dom is not None:
                saved[mid] = dom.thresholds
                object.__setattr__(
                    dom,
                    "thresholds",
                    DomainThresholds(
                        max_similarity_low=999.0,
                        max_similarity_high=1000.0,
                        descriptor_z_high=3.0,
                        descriptor_z_low=2.0,
                        min_positives_for_reliable=50,
                        source="forced for the test",
                        validation_status="validated",
                        validation_protocol="test",
                        validated_population="test",
                    ),
                )
        try:
            r = c.post(
                "/api/profile",
                json={
                    "structure": "c1ccc2[nH]ccc2c1",
                    "targets": ["TGT_HTR2A_HUMAN"],
                    "max_targets": 1,
                },
            )
            assert r.status_code == 200
            targets = r.json()["profile"]["targets"]
            assert targets, "no targets in the profile response"
            t = targets[0]
            app_block = t.get("applicability") or {}
            ens = t.get("ensemble") or {}
            if ens.get("abstain") is None:
                pytest.skip("no servable ensemble in this checkout")
            assert app_block.get("gate_eligible") is True, (
                "the forced-validated domain should be eligible"
            )
            assert ens.get("abstain") is True, (
                "an eligible gate did not withhold the ensemble; the gate is not wired"
            )
            assert ens.get("ensemble_score") is None
        finally:
            for mid, th in saved.items():
                dom = getattr(rt.models[mid], "domain", None)
                if dom is not None:
                    object.__setattr__(dom, "thresholds", th)


# ---------------------------------------------------------------------------
# R2 (P0) — redaction must not destroy record identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("score", [1.0, 0.0, 0.9876543, 0.4, 0.25, 1e-9])
def test_withheld_redaction_preserves_identity(score):
    """A withheld `1.0` used to null `target_id`, `model_version` and `policy_version`.

    The matcher built candidate strings with `f"{target:g}"` and used a substring test, so a
    withheld 1.0 produced `"1"` and matched any string containing a 1 — which is every version
    string and most target ids. A withheld record then no longer said which target it concerned
    or which artifact produced it, and the pattern of destroyed fields partitioned the withheld
    value (identity intact iff score ∉ {0.0, 1.0}), so the over-redaction was itself an oracle.
    """
    p = Prediction(
        model_id="boosted_target_clf",
        model_version="1.0.0",
        target_id="TGT_ADRA1A_HUMAN",
        score=score,
        score_kind="probability",
        in_domain=False,
        domain_detail={
            "calibrated": True,
            "tier": "out_of_domain",
            "thresholds": {
                "validation_status": "validated",
                "validation_protocol": "t",
                "validated_population": "t",
            },
        },
    )
    out = serialize(p)
    assert out["score"] is None, "the score must be withheld"
    for field in ("model_id", "target_id", "model_version", "policy_version"):
        assert out.get(field) is not None, (
            f"{field} was destroyed by redaction for score={score!r}; the record is no longer "
            "auditable"
        )


# ---------------------------------------------------------------------------
# R3 (P0) — the withheld score must not be recoverable from published fields
# ---------------------------------------------------------------------------


def test_sea_lite_score_is_not_recoverable_from_published_fields():
    """`evalue` is an invertible function of the z-score, and was published.

    z = (max_similarity - null_mu) / null_beta;  evalue = n_ligands * exp(-exp(-z))
    so z = -ln(-ln(evalue / n_ligands)) recovers the withheld number to float round-off
    (measured 8.9e-16). Removing the number while publishing an invertible function of it
    satisfies the letter of the boundary and defeats its purpose — the same argument the
    profile builder already makes for `ensemble_score`.
    """
    max_sim, null_mu, null_beta, n_lig = 0.4123, 0.28, 0.045, 220
    z = (max_sim - null_mu) / null_beta
    p = Prediction(
        model_id="sea_lite",
        model_version="1.0.0",
        target_id="TGT_HTR2A_HUMAN",
        score=z,
        score_kind="z_score",
        in_domain=False,
        domain_detail={
            "tier": "out_of_domain",
            "thresholds": {
                "validation_status": "validated",
                "validation_protocol": "t",
                "validated_population": "t",
            },
            "max_similarity": max_sim,
            "null_mu": null_mu,
            "null_beta": null_beta,
            "evalue": float(n_lig * math.exp(-math.exp(-z))),
            "n_ligands": n_lig,
        },
    )
    out = serialize(p)
    dd = out.get("domain_detail") or {}
    assert dd.get("evalue") is None, (
        "evalue is still published; the withheld score is algebraically recoverable from it"
    )
    # Phase 3.3 review: withholding `evalue` alone was not enough. `max_similarity`, `null_mu`
    # and `null_beta` are adapter-supplied and together reconstruct `z = (max_sim - mu) / beta`
    # exactly (measured: 0.0 error), so they are withheld with the record they describe.
    assert dd.get("max_similarity") is None
    assert dd.get("null_mu") is None
    assert dd.get("null_beta") is None
    # A ligand count cannot invert to the score and is not adapter-supplied arithmetic.
    assert dd.get("n_ligands") == n_lig


def test_the_audit_record_still_has_the_withheld_value():
    """The boundary must withhold from clients, not destroy the evidence."""
    p = Prediction(
        model_id="m", model_version="1", target_id="T",
        score=0.42, score_kind="probability", in_domain=False,
        domain_detail={
            "tier": "out_of_domain",
            "thresholds": {"validation_status": "validated",
                           "validation_protocol": "t", "validated_population": "t"},
        },
    )
    assert serialize(p)["score"] is None
    audit = serialize_audit(p)
    assert audit["withheld_value"] == pytest.approx(0.42)


# ---------------------------------------------------------------------------
# R4/R5 (P1) — unknown must not vanish, and a corrupt tier must not read as absent
# ---------------------------------------------------------------------------


def test_a_tier_only_validated_exclusion_reaches_the_gate():
    """R4: the gate was computed *after* an early `return None` keyed on the deprecated boolean.

    A model that reports a validated `out_of_domain` tier but leaves `in_domain=None` — what any
    adapter written before that boolean existed does — was filtered out before the gate was
    asked, so the exclusion never reached the ensemble.
    """
    from np_core.models.applicability import derive_applicability

    p = Prediction(
        model_id="m", model_version="1", target_id="T",
        score=0.5, score_kind="probability", available=True,
        in_domain=None,
        domain_detail={
            "tier": "out_of_domain",
            "thresholds": {"validation_status": "validated",
                           "validation_protocol": "t", "validated_population": "t"},
        },
    )
    assessment = derive_applicability({"m": p})
    assert assessment is not None, (
        "a tier-only validated exclusion produced no assessment at all"
    )
    assert assessment.gate_eligible is True, (
        "the structured gate was not consulted because the boolean was None"
    )


def test_a_corrupt_tier_is_unknown_not_absent():
    """R5: a non-string tier became `None` = "reported nothing", so it contributed nothing.

    A corrupt artifact next to an `in_domain` model then aggregated to `in_domain` — the
    positive claim the phase forbids. `normalize_tier` maps anything unrecognised to `unknown`,
    which ranks above `in_domain`.
    """
    from np_core.models.applicability import derive_applicability

    corrupt = Prediction(
        model_id="bad", model_version="1", target_id="T",
        score=0.5, score_kind="probability", available=True, in_domain=None,
        domain_detail={"tier": 12345, "thresholds": {}},
    )
    good = Prediction(
        model_id="good", model_version="1", target_id="T",
        score=0.5, score_kind="probability", available=True, in_domain=True,
        domain_detail={"tier": "in_domain", "thresholds": {}},
    )
    assessment = derive_applicability({"bad": corrupt, "good": good})
    assert assessment is not None
    assert assessment.worst_tier != "in_domain", (
        "a corrupt tier was treated as absent and the aggregate claimed in_domain"
    )


# ---------------------------------------------------------------------------
# R6 (P1) — a coverage gap is not a policy withholding
# ---------------------------------------------------------------------------


def test_a_coverage_gap_is_not_reported_as_a_policy_withholding():
    """R6: `abstained` covers both "withheld a number" and "had no number".

    107 of 147 real targets reported "a contributing model's score was withheld by the
    abstention policy" when nothing was withheld. Only `value_withheld` separates the two.
    """
    from np_core.models.ensemble import EnsembleContribution, EnsembleResult
    from np_core.profile.builder import TargetProfile

    coverage_gap = Prediction(
        model_id="uncovered", model_version="1", target_id="T",
        score=None, score_kind="raw", available=False, in_domain=None,
        domain_detail={"reason": "target not covered"},
    )
    ensemble = EnsembleResult(
        target_id="T", ensemble_score=None, score_kind="probability", uncertainty=None,
        contributions=[], context={}, abstain=True, abstain_reason="no contributing model",
        meta_model_id="cns_ensemble", meta_model_version="1",
        feature_names=[], feature_values={},
    )
    profile = TargetProfile(
        target_id="T", gene_symbol="T", protein_name="t", family="gpcr",
        subfamily="x", systems=[], predictions=[coverage_gap], ensemble=ensemble,
    )
    assert profile.withheld_model_ids() == set(), (
        "a model with no score was reported as withheld by the policy"
    )


# ---------------------------------------------------------------------------
# R8 (P2) — the audit sink's path is not published
# ---------------------------------------------------------------------------


def test_the_audit_sink_path_is_not_published():
    """The sink location and a withheld-record counter appeared on every route.

    It was written into `rt.model_status`, which every response returns under
    `provenance.models`, disclosing the server's filesystem layout — and injecting a non-model
    `_audit_sink` entry into `/api/models`.
    """
    with TestClient(app) as c:
        for route, body in (
            ("/api/health", None),
            ("/api/predict", {"structure": "OCCOCCOCCOCCOCCOCCOCCOCCO",
                              "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1}),
        ):
            r = c.get(route) if body is None else c.post(route, json=body)
            text = r.text
            assert "_audit_sink" not in text, f"{route} publishes the audit sink entry"
            assert "withheld-audit" not in text, f"{route} publishes the audit file name"
