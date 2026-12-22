"""Policy consistency: a score withheld by one route must be withheld by every route.

The defect this file exists for
-------------------------------
`/api/predict` applied the abstention policy through a private helper in `api/main.py`.
`/api/profile` did not: it passed raw `Prediction` objects into `build_profile`, which called
`Prediction.to_dict()`. A score the policy had withheld therefore came back in full through the
profile workflow — the primary user-facing path — and `/api/report` printed it as a normal
table row, and `/api/profile`'s mechanism edges embedded it as edge evidence.

Testing only `/api/predict` could never have caught that, and neither could a unit test of the
policy. The property is **cross-route consistency**, so every test here goes through the real
FastAPI app and compares routes against each other for the same compound/model/target.

How the cases are reached deterministically
-------------------------------------------
The brief's seven cases (unsupported target, insufficient data, provisional out-of-domain,
validated out-of-domain, uncalibrated, execution failure, success) cannot all be produced from
the shipped artifacts: which targets are uncovered, and which thresholds carry which validation
status, depend on whichever artifact happens to be on disk. Relying on that would make the suite
pass vacuously or fail for environmental reasons.

So a *scripted adapter* is installed into the runtime for the duration of a test. It is a real
`ModelAdapter` returning real `Prediction` objects with the exact `domain_detail` shapes the
shipped adapters produce (`boosted.py` and `sea_lite.py` both put the verdict's
`thresholds` dict under `domain_detail["thresholds"]`). The routes, the policy layer and the
serialisation are the production ones; only the model's answers are chosen by the test.

The anti-bypass guard at the end is different: it is a structural check over `app.routes`, it
uses whatever real artifacts exist, and it fails on any prediction dict anywhere in any response
that lacks an `abstention` key. That is the check that makes a future route unable to reopen
this defect.
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from np_core.api.main import app
from np_core.api.runtime import get_runtime
from np_core.models import policy
from np_core.models.base import ModelAdapter, ModelCard, Prediction

CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
HALOPERIDOL = "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1"

#: Real registry targets, one per case. The routes resolve a target through the registry
#: before any adapter sees it, so a synthetic id never reaches the model. Binding each case
#: to a distinct real target keeps every case reachable in a single request while remaining
#: independent of which targets the shipped artifacts happen to cover.
CASE_TARGETS: dict[str, str] = {
    "unsupported_target": "TGT_HTR1A_HUMAN",
    "insufficient_training_data": "TGT_HTR1B_HUMAN",
    "provisional_out_of_domain": "TGT_HTR1D_HUMAN",
    "validated_out_of_domain": "TGT_HTR1E_HUMAN",
    "uncalibrated_output": "TGT_HTR1F_HUMAN",
    "execution_failure": "TGT_HTR2A_HUMAN",
    "successful_prediction": "TGT_HTR2B_HUMAN",
    "scientific_validity_blocked": "TGT_NTRK2_HUMAN",
}


# ---------------------------------------------------------------------------
# A scripted adapter: real ModelAdapter, chosen answers
# ---------------------------------------------------------------------------


class ScriptedAdapter(ModelAdapter):
    """Returns one canned `Prediction` per requested target, from a table."""

    card = ModelCard(
        model_id="scripted_test_model",
        version="test-1",
        task="target_classification",
        display_name="scripted test model",
        family=None,
        computes="whatever the test table says",
        does_not_compute="anything else",
        feature_set_version="test",
        training_dataset_id=None,
        training_n_rows=None,
        training_n_targets=None,
        calibration_method=None,
        uncertainty_method=None,
        applicability_method="canned",
        hardware="cpu",
        dependencies=(),
        license="test",
        citation=None,
    )

    def __init__(self, table: dict[str, dict[str, Any]]):
        self.table = table

    def supported_targets(self) -> list[str]:
        return sorted(self.table)

    def predict(self, smiles: str, target_ids: list[str]) -> list[Prediction]:
        out: list[Prediction] = []
        for tid in target_ids:
            spec = dict(self.table.get(tid) or {})
            if not spec:
                out.append(
                    Prediction(
                        model_id=self.card.model_id,
                        model_version=self.card.version,
                        target_id=tid,
                        score=None,
                        score_kind="probability",
                        available=False,
                        in_domain=None,
                        domain_detail={"reason": "target not covered"},
                    )
                )
                continue
            out.append(
                Prediction(
                    model_id=self.card.model_id,
                    model_version=self.card.version,
                    target_id=tid,
                    **spec,
                )
            )
        return out


VALIDATED_THRESHOLDS = {
    "validation_status": "validated",
    "validation_protocol": "scaffold-fold refit sweep",
    "validated_population": "CNS ChEMBL v1",
    "source": "scripts/calibrate_applicability.py",
}
PROVISIONAL_THRESHOLDS = {
    "validation_status": "provisional",
    "source": "scripts/calibrate_applicability.py, confounded negative construction",
}
UNVALIDATED_THRESHOLDS = {"source": "default (NOT validated)"}

#: The brief's seven cases, expressed as `domain_detail` payloads.
CASES: dict[str, dict[str, Any]] = {
    "unsupported_target": dict(
        score=None,
        score_kind="probability",
        available=False,
        in_domain=None,
        domain_detail={"reason": "target not covered (insufficient labelled data)"},
    ),
    "insufficient_training_data": dict(
        score=0.42,
        score_kind="probability",
        available=True,
        in_domain=True,
        domain_detail={
            "n_positives": 7,
            "calibrated": True,
            "tier": "in_domain",
            "thresholds": VALIDATED_THRESHOLDS,
        },
    ),
    "provisional_out_of_domain": dict(
        score=0.61,
        score_kind="probability",
        available=True,
        in_domain=False,
        domain_detail={
            "n_positives": 250,
            "calibrated": True,
            "tier": "out_of_domain",
            "thresholds": PROVISIONAL_THRESHOLDS,
        },
    ),
    "validated_out_of_domain": dict(
        score=0.77,
        score_kind="probability",
        available=True,
        in_domain=False,
        domain_detail={
            "n_positives": 250,
            "calibrated": True,
            "tier": "out_of_domain",
            "thresholds": VALIDATED_THRESHOLDS,
        },
    ),
    "uncalibrated_output": dict(
        score=0.33,
        score_kind="raw",
        available=True,
        in_domain=True,
        domain_detail={
            "n_positives": 250,
            "calibrated": False,
            "tier": "in_domain",
            "thresholds": VALIDATED_THRESHOLDS,
        },
    ),
    "execution_failure": dict(
        score=0.19,
        score_kind="probability",
        available=True,
        in_domain=True,
        domain_detail={
            "calibrated": True,
            "tier": "in_domain",
            "execution_error": "ValueError: booster raised on this feature vector",
        },
    ),
    "scientific_validity_blocked": dict(
        score=0.75,
        score_kind="probability",
        available=True,
        in_domain=True,
        domain_detail={
            "n_positives": 250,
            "calibrated": True,
            "tier": "in_domain",
            "thresholds": VALIDATED_THRESHOLDS,
            "scientific_validity_issue": "C3_LABEL_INTEGRITY",
        },
    ),
    "successful_prediction": dict(
        score=0.88,
        score_kind="probability",
        available=True,
        in_domain=True,
        domain_detail={
            "n_positives": 250,
            "calibrated": True,
            "tier": "in_domain",
            "thresholds": VALIDATED_THRESHOLDS,
        },
    ),
}

#: What the policy must decide for each case.
EXPECTED = {
    "unsupported_target": ("unsupported_target", True),
    "insufficient_training_data": ("insufficient_training_data", True),
    "provisional_out_of_domain": (None, False),
    "validated_out_of_domain": ("out_of_domain", True),
    "uncalibrated_output": ("uncalibrated_output", True),
    "execution_failure": ("execution_failure", True),
    "successful_prediction": (None, False),
    "scientific_validity_blocked": ("scientific_validity_blocked", True),
}


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def scripted(client) -> Iterator[ScriptedAdapter]:
    """Install one scripted model covering every case, then restore the runtime.

    The table is keyed by the real registry targets in `CASE_TARGETS`, so the request path
    (registry resolution, prediction, policy, serialisation) is entirely the production one.
    """
    rt = get_runtime()
    saved_models = dict(rt.models)
    saved_status = dict(rt.model_status)
    table = {CASE_TARGETS[case]: spec for case, spec in CASES.items()}
    adapter = ScriptedAdapter(table)
    rt.models = {adapter.card.model_id: adapter}
    rt.model_status = {adapter.card.model_id: {"loaded": True, "path": "scripted"}}
    try:
        yield adapter
    finally:
        rt.models = saved_models
        rt.model_status = saved_status


def _predict(client: TestClient, target: str) -> dict[str, Any]:
    r = client.post("/api/predict", json={"structure": CAFFEINE, "targets": [target]})
    assert r.status_code == 200, r.text
    body = r.json()
    for _model_id, plist in body["predictions"].items():
        for p in plist:
            if p["target_id"] == target:
                return p
    raise AssertionError(f"{target} produced no prediction in /api/predict")


def _profile(client: TestClient, target: str) -> dict[str, Any]:
    r = client.post("/api/profile", json={"structure": CAFFEINE, "targets": [target]})
    assert r.status_code == 200, r.text
    body = r.json()
    for entry in body["profile"]["targets"]:
        if entry["target_id"] == target:
            for p in entry["predictions"]:
                if p["target_id"] == target:
                    return p
    raise AssertionError(f"{target} produced no prediction in /api/profile")


# ---------------------------------------------------------------------------
# The seven cases, each compared across /api/predict and /api/profile
# ---------------------------------------------------------------------------


class TestPredictAndProfileAgree:
    """For every policy case, the two routes must reach the same decision.

    A parameterised test rather than seven copies, so a new reason cannot be added to the
    policy without a case appearing here — the ids name the reason that must be covered.
    """

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_same_decision_on_both_routes(self, client, scripted, case):
        target = CASE_TARGETS[case]
        reason, must_abstain = EXPECTED[case]

        pred = _predict(client, target)
        prof = _profile(client, target)

        assert "abstention" in pred, "/api/predict dropped the abstention block"
        assert "abstention" in prof, "/api/profile dropped the abstention block"
        assert pred["abstention"]["abstained"] is must_abstain, (
            f"/api/predict decided {pred['abstention']} for {case}"
        )
        assert prof["abstention"]["abstained"] is must_abstain, (
            f"/api/profile decided {prof['abstention']} for {case}"
        )
        assert pred["abstention"]["reason"] == reason
        assert prof["abstention"]["reason"] == reason

        # The substance: same presented score, same availability, same decision.
        assert prof["score"] == pred["score"], (
            f"{case}: /api/predict score={pred['score']} but /api/profile score={prof['score']}"
        )
        assert prof["available"] == pred["available"]
        assert prof["score_kind"] == pred["score_kind"]
        assert prof["abstention"] == pred["abstention"]

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_both_routes_withhold_the_same_value(self, client, scripted, case):
        """Phase 3.2: neither route may expose the withheld number in the normal response.

        The previous assertion compared `diagnostics["withheld_score"]` across the two routes,
        which required the value to be published. That is the disclosure this phase removes:
        both routes must agree that nothing was published, and both must withhold for the same
        reason.
        """
        target = CASE_TARGETS[case]
        pred = _predict(client, target)
        prof = _profile(client, target)
        for route, payload in (("/api/predict", pred), ("/api/profile", prof)):
            assert "withheld_score" not in (payload.get("diagnostics") or {}), (
                f"{case}: {route} still publishes the withheld value in diagnostics"
            )
        assert prof["abstention"]["abstained"] == pred["abstention"]["abstained"], (
            f"{case}: the two routes disagree on whether to withhold"
        )


class TestWithholdingSemantics:
    """A withheld score is absent from `score` AND absent from the normal response tree."""

    def test_withheld_score_never_appears_as_a_score(self, client, scripted):
        """The core invariant, on both routes, for every case that withholds.

        Phase 3.2 tightened this: the value used to be required in `diagnostics`, which made it
        readable by any client. Now the normal response must contain neither the number nor a
        `withheld_*` key; the audit record is the only place it survives.
        """
        checked = 0
        for case, (_reason, must_abstain) in EXPECTED.items():
            if not must_abstain:
                continue
            target = CASE_TARGETS[case]
            for route, payload in (
                ("/api/predict", _predict(client, target)),
                ("/api/profile", _profile(client, target)),
            ):
                assert payload["score"] is None, f"{route} presented a withheld score for {case}"
                assert payload["score_kind"] is None, f"{route} labelled a withheld score"
                assert payload["available"] is False

                def _clean(node):
                    if isinstance(node, dict):
                        return all(
                            not k.startswith("withheld") and _clean(v)
                            for k, v in node.items()
                        )
                    if isinstance(node, list):
                        return all(_clean(v) for v in node)
                    return True

                assert _clean(payload), (
                    f"{route} exposes a withheld value or key for {case}"
                )
                checked += 1
        assert checked >= 10, f"only {checked} withholding assertions ran"

    def test_presented_score_is_the_model_score(self, client, scripted):
        for case in ("successful_prediction", "provisional_out_of_domain"):
            target = CASE_TARGETS[case]
            for route, payload in (
                ("/api/predict", _predict(client, target)),
                ("/api/profile", _profile(client, target)),
            ):
                assert payload["score"] == CASES[case]["score"], route
                assert "withheld_score" not in payload["diagnostics"], (
                    f"{route} recorded a withheld score for a presented prediction"
                )

    def test_unsupported_target_is_not_a_zero(self, client, scripted):
        """Absence must never be rendered as 0.0 — the failure mode the type was built for."""
        target = CASE_TARGETS["unsupported_target"]
        for payload in (_predict(client, target), _profile(client, target)):
            assert payload["score"] is None
            assert payload["score"] != 0.0
            assert payload["abstention"]["reason"] == "unsupported_target"

    def test_validated_out_of_domain_withholds_but_provisional_does_not(self, client, scripted):
        """The §2 rule, asserted as a difference rather than twice in isolation."""
        provisional = _predict(client, CASE_TARGETS["provisional_out_of_domain"])
        validated = _predict(client, CASE_TARGETS["validated_out_of_domain"])

        assert provisional["abstention"]["abstained"] is False
        assert provisional["score"] is not None
        assert provisional["abstention"]["detail"]["domain_warning"], (
            "an unvalidated out-of-domain verdict must carry a warning"
        )
        assert provisional["abstention"]["detail"]["domain_tier"] == "out_of_domain", (
            "the tier must still be reported even when it does not license abstention"
        )

        assert validated["abstention"]["abstained"] is True
        assert validated["score"] is None
        assert validated["abstention"]["detail"]["domain_warning"] is None

    def test_missing_validation_status_behaves_as_unvalidated(self, client, scripted):
        """A threshold set with no `validation_status` is unknown, never validated."""
        from np_core.models.base import Prediction

        pred = Prediction(
            model_id="m",
            model_version="1",
            target_id="T",
            score=0.5,
            score_kind="probability",
            in_domain=False,
            domain_detail={"calibrated": True, "tier": "out_of_domain",
                           "thresholds": dict(UNVALIDATED_THRESHOLDS)},
        )
        decision = policy.decide(pred)
        assert decision.abstained is False
        assert decision.detail["domain_validation_status"] is None
        assert decision.detail["domain_warning"]
        assert policy.serialize(pred)["score"] == 0.5

    def test_validation_status_is_read_from_domain_detail_thresholds(self):
        """The documented location: `domain_detail["thresholds"]["validation_status"]`."""
        from np_core.models.base import Prediction

        base = dict(
            model_id="m", model_version="1", target_id="T",
            score=0.5, score_kind="probability",
        )
        for status, expected in (
            ("validated", "validated"),
            ("provisional", "provisional"),
            ("unvalidated", "unvalidated"),
            ("  VALIDATED  ", "validated"),
            ("nonsense", None),
            (None, None),
            ("", None),
        ):
            pred = Prediction(
                **base,
                domain_detail={"thresholds": {"validation_status": status}},
            )
            assert policy.domain_validation_status_for(pred) == expected, status

        # No thresholds at all -> unknown.
        assert policy.domain_validation_status_for(Prediction(**base, domain_detail={})) is None
        # Thresholds present but no status -> unknown.
        assert (
            policy.domain_validation_status_for(
                Prediction(**base, domain_detail={"thresholds": {"source": "default"}})
            )
            is None
        )

    def test_decide_passes_validation_status_when_the_policy_accepts_it(self, monkeypatch):
        """The Phase 3.1 §2 keyword must reach the policy and change the outcome.

        This test was originally written while `abstention.py` was being changed by another
        agent, against a stub that *stripped* the keyword before delegating — so it asserted
        the outcome that only the keyword can produce, while removing it. It failed as soon as
        the real implementation landed, which is the correct behaviour for a test that
        contradicts itself.

        Rewritten to assert the property that actually matters: forwarding is real (captured),
        and the forwarded value changes the decision. The delegation now passes every keyword
        through, so the real policy sees the same inputs `decide()` sent.
        """
        import inspect as _inspect

        from np_core.models.abstention import AbstentionPolicy
        from np_core.models.base import Prediction

        actual = "domain_validation_status" in _inspect.signature(
            AbstentionPolicy.evaluate
        ).parameters
        assert policy._POLICY_ACCEPTS_VALIDATION_STATUS is actual, (
            "the capability probe disagrees with the loaded abstention.py"
        )
        assert actual is True, (
            "the merged abstention.py must accept domain_validation_status; if this fails the "
            "§2 interface was not integrated"
        )

        captured: dict[str, Any] = {}
        real_evaluate = AbstentionPolicy.evaluate

        def spy(self, **kwargs):
            captured.update(kwargs)
            return real_evaluate(self, **kwargs)

        pred = Prediction(
            model_id="m", model_version="1", target_id="T",
            score=0.5, score_kind="probability", in_domain=False,
            domain_detail={"calibrated": True, "tier": "out_of_domain",
                           "thresholds": dict(VALIDATED_THRESHOLDS)},
        )

        monkeypatch.setattr(AbstentionPolicy, "evaluate", spy)
        decision = policy.decide(pred)

        assert captured.get("domain_validation_status") == "validated", (
            "decide() did not forward domain_validation_status"
        )
        assert decision.abstained is True, (
            "a validated out-of-domain prediction must be withheld"
        )

        # The same tier with a provisional status must NOT be withheld — the distinction is
        # the whole point of §2, and it has to survive the real policy, not just the spy.
        provisional = Prediction(
            model_id="m", model_version="1", target_id="T",
            score=0.5, score_kind="probability", in_domain=False,
            domain_detail={
                "calibrated": True,
                "tier": "out_of_domain",
                "thresholds": {**dict(VALIDATED_THRESHOLDS),
                               "validation_status": "provisional"},
            },
        )
        captured.clear()
        decision2 = policy.decide(provisional)
        assert captured.get("domain_validation_status") == "provisional"
        assert decision2.abstained is False, (
            "a provisional threshold must warn, not withhold"
        )
        assert decision2.detail.get("domain_warning")


# ---------------------------------------------------------------------------
# /api/report and /api/mechanism — the other two routes that embed predictions
# ---------------------------------------------------------------------------


class TestReportAndMechanism:
    def test_report_never_prints_a_withheld_score_as_a_row(self, client, scripted):
        """Section 4 used to read `p.score` directly and print a withheld number."""
        r = client.post(
            "/api/report",
            json={"structure": CAFFEINE, "targets": [CASE_TARGETS["validated_out_of_domain"]]},
        )
        assert r.status_code == 200
        text = r.text
        section = text.split("## 4. Computational predictions")[1].split("## 5.")[0]

        withheld = CASES["validated_out_of_domain"]["score"]
        presented = f"{withheld:.3f}"
        for line in section.splitlines():
            if CASE_TARGETS["validated_out_of_domain"] not in line:
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            assert cells[1] != presented, (
                f"the report printed a withheld score as a prediction row: {line!r}"
            )
        # It must be reported, but under the withheld heading, not as a result.
        assert "withheld by the abstention policy" in section
        assert CASE_TARGETS["validated_out_of_domain"] in section

    def test_report_prints_a_presented_score(self, client, scripted):
        r = client.post(
            "/api/report",
            json={"structure": CAFFEINE, "targets": [CASE_TARGETS["successful_prediction"]]},
        )
        section = r.text.split("## 4. Computational predictions")[1].split("## 5.")[0]
        assert CASE_TARGETS["successful_prediction"] in section
        assert f"{CASES['successful_prediction']['score']:.3f}" in section

    def test_mechanism_does_not_emit_prediction_evidence_at_all(self, client, scripted):
        """/api/mechanism builds only experimental edges; it must not leak a score.

        The route calls `_predictions_for` and then discards the result, so no prediction is
        embedded. Asserted rather than assumed, because a future edit that starts using those
        predictions has to go through the policy layer and this test will say so.
        """
        r = client.post("/api/mechanism", json={"structure": CAFFEINE})
        assert r.status_code == 200
        body = r.json()
        computational = [
            edge
            for path in body["paths"]
            for edge in path["edges"]
            if edge["epistemic_status"] == "computational"
        ]
        assert computational == [], (
            "/api/mechanism embedded computational edges; they must carry an abstention "
            "decision from np_core.models.policy"
        )

    def test_profile_mechanism_edges_never_embed_a_withheld_score(self):
        """`profile.mechanisms[].edges[].evidence` is a second place a score can escape.

        `MechanismEdge.to_dict()` copies `evidence` verbatim into the response, and the profile
        builder populates it from `pred.score`. That made the mechanism array a bypass: a
        withheld score appeared there while `targets[].predictions[].score` correctly said
        null.

        The HTTP routes only reach this path when a target has signal, which needs an ensemble
        that did not abstain. Rather than depend on a servable artifact, `build_profile` is
        called directly with one withheld prediction and one presented one, and the resulting
        edges are inspected. This is the only way to exercise the branch deterministically.
        """
        from np_core.chem.standardize import standardize
        from np_core.models.base import Prediction
        from np_core.models.ensemble import EnsembleResult
        from np_core.profile.builder import build_profile

        structure = standardize(CAFFEINE, compute_tautomer=False)
        tid = "TGT_HTR2B_HUMAN"
        withheld = Prediction(
            model_id="m_withheld",
            model_version="1",
            target_id=tid,
            score=0.913,
            score_kind="probability",
            available=True,
            in_domain=True,
            domain_detail={
                "n_positives": 250,
                "calibrated": False,  # -> uncalibrated_output, withheld
                "tier": "in_domain",
                "thresholds": dict(VALIDATED_THRESHOLDS),
            },
        )
        presented = Prediction(
            model_id="m_presented",
            model_version="1",
            target_id=tid,
            score=0.211,
            score_kind="probability",
            available=True,
            in_domain=True,
            domain_detail={
                "n_positives": 250,
                "calibrated": True,
                "tier": "in_domain",
                "thresholds": dict(VALIDATED_THRESHOLDS),
            },
        )
        ensemble = EnsembleResult(
            target_id=tid,
            ensemble_score=0.4,
            score_kind="probability",
            uncertainty=None,
            contributions=[],
            context={},
            abstain=False,
            abstain_reason=None,
            meta_model_id="cns_ensemble",
            meta_model_version="test",
        )

        profile = build_profile(
            structure=structure,
            compound_id="IK:TEST",
            target_records=[
                {
                    "target_id": tid,
                    "gene_symbol": "HTR2B",
                    "protein_name": "test",
                    "family": "gpcr",
                    "subfamily": "serotonin",
                    "systems": [],
                }
            ],
            predictions_by_model={"m_withheld": [withheld], "m_presented": [presented]},
            ensemble_results={tid: ensemble},
            experimental=[],
            models_used=[],
        )
        payload = profile.to_dict()

        edges = [
            edge
            for path in payload["mechanisms"]
            for edge in path["edges"]
            if edge["epistemic_status"] == "computational"
        ]
        assert edges, "the fixture produced no computational edges; the test would be vacuous"

        leaked = [e for e in edges if e["evidence"].get("model_id") == "m_withheld"]
        assert leaked == [], (
            "a withheld prediction was embedded as mechanism-edge evidence: "
            f"{[e['evidence'] for e in leaked]}"
        )
        # And the presented one is still there, so the redaction is not indiscriminate.
        assert any(e["evidence"].get("model_id") == "m_presented" for e in edges), (
            "the presented prediction's edge disappeared; the filter is too broad"
        )


# ---------------------------------------------------------------------------
# The anti-bypass guard: structural, over app.routes, not a hardcoded list
# ---------------------------------------------------------------------------


def _recompute_decision(node: dict[str, Any]):
    """Reconstruct the policy decision from a response dict, independently of its own block.

    This is what makes the route audit a real guard rather than documentation. The previous
    version checked only that an `abstention` key existed and that its `abstained` flag did not
    contradict a present score — so a route returning the raw score alongside a fabricated
    `{"abstained": false}` satisfied it while leaking the withheld value.

    The inputs are read from the same fields `policy.decide` consumes, so agreement is
    meaningful: a route that fabricates its decision disagrees with this recomputation.
    """
    from np_core.models import policy
    from np_core.models.base import Prediction

    detail = node.get("domain_detail") or {}
    thresholds = detail.get("thresholds") or {}
    n_positives = detail.get("n_positives")
    if n_positives is None:
        signals = detail.get("signals")
        if isinstance(signals, dict):
            n_positives = signals.get("n_positives")

    probe = Prediction(
        model_id=node.get("model_id") or "probe",
        model_version=node.get("model_version") or "0",
        target_id=node.get("target_id") or "*",
        # The decision must not depend on the score's magnitude, only on whether one exists.
        score=0.5 if node.get("score") is not None else None,
        score_kind=node.get("score_kind") or "raw",
        available=bool(node.get("available", True)),
        in_domain=node.get("in_domain"),
        domain_detail={
            "calibrated": detail.get("calibrated"),
            "tier": detail.get("tier"),
            "n_positives": n_positives,
            "thresholds": thresholds,
        },
    )
    return policy.decide(probe)


def _iter_prediction_shaped_dicts(node: Any, path: str = "$") -> Iterator[tuple[str, dict]]:
    """Yield every dict in a response that reports a model score for a target.

    Two shapes count, because two shapes exist in the API:

    * a serialised `Prediction`: `model_id` + `target_id` + `score`
    * a mechanism edge's `evidence`: `model_id` + `score`, with the target on the parent edge
      (`target_node`). `MechanismEdge.to_dict()` copies `evidence` verbatim into the response,
      so a score published here reaches the client just as directly as one in `predictions`.

    Anything carrying `model_id` and `score` is reporting a model's answer and is therefore
    subject to the policy. `EnsembleContribution` uses `raw_score`/`calibrated_score`, which
    are audited by their own test below.
    """
    if isinstance(node, dict):
        keys = set(node)
        if {"model_id", "score"} <= keys:
            yield path, node
        for key, value in node.items():
            yield from _iter_prediction_shaped_dicts(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _iter_prediction_shaped_dicts(value, f"{path}[{i}]")


def _sample_requests() -> list[tuple[str, str, dict[str, Any] | None]]:
    """One representative request per route, discovered from `app.routes`.

    Only routes that can reach a prediction are called with a body that triggers prediction;
    the rest are probed so their responses are inspected too. Nothing is hardcoded to a route
    name: the mapping is by HTTP method and path shape, so a *new* route is simply called with
    the generic body and its response inspected.
    """
    out: list[tuple[str, str, dict[str, Any] | None]] = []
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None) or set()
        if not path or not path.startswith("/api"):
            continue
        if "POST" in methods:
            if "{" in path:
                continue
            out.append(("POST", path, {"structure": CAFFEINE, "max_targets": 8}))
        elif "GET" in methods and "{" not in path:
            out.append(("GET", path, None))
    return out


class TestNoRouteCanBypassThePolicy:
    """Every response from every route, inspected for a prediction dict without a decision."""

    def test_every_route_response_is_policy_serialised(self, client, scripted):
        """Structural audit: no route may emit a prediction dict without a decision.

        Runs with the scripted adapter installed so predictions definitely exist — an audit
        that finds nothing would pass vacuously, which is why it asserts on `inspected`. The
        routes, the policy layer and the serialisation are the production ones.
        """
        requests = _sample_requests()
        # The guard is worthless if it inspects nothing; require real coverage.
        assert len(requests) >= 8, f"only discovered {len(requests)} routes to audit"

        inspected = 0
        per_route: dict[str, int] = {}
        violations: list[str] = []
        for method, path, body in requests:
            response = client.request(method, path, json=body)
            if response.status_code >= 500:
                violations.append(f"{method} {path} -> HTTP {response.status_code}")
                continue
            content_type = response.headers.get("content-type", "")
            if "application/json" not in content_type:
                # A plain-text route (the report) is audited by the next test, which knows
                # the markdown shape. Nothing JSON-shaped can hide in it.
                continue
            payload = response.json()
            for where, node in _iter_prediction_shaped_dicts(payload):
                inspected += 1
                per_route[f"{method} {path}"] = per_route.get(f"{method} {path}", 0) + 1

                # Invariant 1: a score may only appear where a decision accompanies it.
                # Invariant 2: a score that appears must be a *presented* score. A prediction
                # that abstained has score None, so any numeric score in a prediction-shaped
                # dict is by definition presented and must not be contradicted by a nearby
                # abstention block. Both are checked because a route could satisfy the first
                # by attaching a stale block to a leaked number.
                if "abstention" not in node:
                    violations.append(
                        f"{method} {path} at {where}: prediction dict with model_id="
                        f"{node.get('model_id')!r} score={node.get('score')!r} has no "
                        f"'abstention' key"
                    )
                    continue
                decision = node["abstention"]
                if not isinstance(decision, dict) or "abstained" not in decision:
                    violations.append(
                        f"{method} {path} at {where}: 'abstention' is not a decision object"
                    )
                    continue
                if decision["abstained"] and node.get("score") is not None:
                    violations.append(
                        f"{method} {path} at {where}: abstained but still presents "
                        f"score={node.get('score')!r}"
                    )

                # Invariant 3: the decision must agree with an INDEPENDENT recomputation.
                #
                # Without this, the guard trusts the very block it audits: a route that
                # returned a raw score with a fabricated `{"abstained": false}` satisfied
                # invariants 1 and 2 while leaking the withheld value over HTTP. Recompute
                # `decide` from the same fields the policy would have seen, and compare.
                expected = _recompute_decision(node)
                if expected.abstained and node.get("score") is not None:
                    violations.append(
                        f"{method} {path} at {where}: the policy would withhold this "
                        f"prediction ({expected.reason.value if expected.reason else '?'}) but "
                        f"the response presents score={node.get('score')!r}; the abstention "
                        f"block reports abstained={decision['abstained']!r}"
                    )
                if not expected.abstained and decision["abstained"]:
                    violations.append(
                        f"{method} {path} at {where}: the response claims abstention "
                        f"({decision.get('reason')!r}) but an independent recomputation does "
                        "not abstain"
                    )

        assert inspected > 0, (
            "the audit found no prediction dict in any route response; it would pass "
            "vacuously, so it fails instead"
        )
        # Both prediction-bearing routes must actually have been audited, not just one.
        assert "/api/predict" in " ".join(per_route), per_route
        assert "/api/profile" in " ".join(per_route), per_route
        assert not violations, "policy bypass found:\n  " + "\n  ".join(violations)

    def test_the_report_route_does_not_leak_a_raw_prediction(self, client):
        """The markdown route is audited on its own terms."""
        r = client.post(
            "/api/report",
            json={"structure": CAFFEINE, "targets": [CASE_TARGETS["unsupported_target"]], "max_targets": 4},
        )
        assert r.status_code == 200
        section = r.text.split("## 4. Computational predictions")[1].split("## 5.")[0]
        # No row may present a score for a target whose prediction abstained. The report
        # separates presented rows from withheld ones; a withheld value must only ever appear
        # under the withheld heading.
        if "withheld by the abstention policy" in section:
            presented_part, withheld_part = section.split("withheld by the abstention policy")
            for line in presented_part.splitlines():
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) >= 2 and cells[0].startswith("TGT_"):
                    assert cells[1] != "None", f"a null score was rendered as a table row: {line!r}"

    def test_policy_layer_is_the_only_serialiser(self):
        """`_apply_abstention` is gone and the transport layer does not build the block."""
        import ast
        import inspect

        import np_core.api.main as api_main

        assert not hasattr(api_main, "_apply_abstention"), (
            "the private serialiser is back in the transport layer; every route must call "
            "np_core.models.policy.serialize"
        )

        tree = ast.parse(inspect.getsource(api_main))

        # Only *constructing* an "abstention" dict key is a bypass; reading the key out of a
        # dict the policy layer already produced is exactly what a correct route does.
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            for key in node.keys:
                if isinstance(key, ast.Constant) and key.value == "abstention":
                    raise AssertionError(
                        f"api/main.py constructs an 'abstention' payload key at line "
                        f"{key.lineno} instead of using np_core.models.policy"
                    )

        # The dict-literal scan above is defeated by subscript assignment —
        # `block = {}; block["abstention"] = ...` builds the same payload without ever
        # producing an `ast.Dict` with that key. Check the assignment form too.
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = list(node.targets)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                if not isinstance(target, ast.Subscript):
                    continue
                # Python 3.9+ exposes the subscript as the expression directly. An earlier
                # version looked for `.slice.value`, which is the pre-3.9 `ast.Index` shape,
                # so the predicate matched nothing and the guard was inert.
                key_node = target.slice
                if isinstance(key_node, ast.Constant) and key_node.value == "abstention":
                    raise AssertionError(
                        f"api/main.py assigns an 'abstention' payload key by subscript at "
                        f"line {target.lineno} instead of using np_core.models.policy"
                    )

        called = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert {"serialize", "serialize_all"} & called, (
            "api/main.py never calls policy.serialize/serialize_all"
        )

    def test_no_route_serialises_a_withheld_prediction(self, client, scripted, monkeypatch):
        """Runtime guard: serialising a withheld prediction directly must be impossible.

        `Prediction.to_dict()` is the primitive that leaked. This patches it so that any call
        on a prediction the policy would withhold raises, then drives every route. A route
        that builds its payload from a raw `Prediction` — rather than through
        `policy.serialize`, which nulls the score first — fails here with the route named.

        This is what a source scan cannot do: it is insensitive to variable names, comments
        and control flow, and it observes the actual call graph under real requests.
        """
        from np_core.models.base import Prediction as PredictionCls

        original = PredictionCls.to_dict
        offenders: list[str] = []
        policy_file = os.path.basename(policy.__file__)
        # Whitelist the *functions* that may call `to_dict` on a withholdable prediction, not
        # the whole file. A filename check let any helper added to policy.py inherit the
        # exemption, so a second serialiser inside the module bypassed the guard.
        policy_functions = {"serialize", "serialize_all", "decide", "serialize_failure",
                            "domain_validation_status_for", "_normalise_status",
                            "_effective_domain_tier", "_domain_warning"}

        def guarded(self):
            # `policy.serialize` legitimately calls `to_dict()` — after it has already nulled
            # the score. Only a call from *outside* the policy layer is a bypass.
            caller = inspect.stack()[1]
            if (
                os.path.basename(caller.filename) == policy_file
                and caller.function in policy_functions
            ):
                return original(self)
            try:
                decision = policy.decide(self)
            except Exception:  # a prediction the policy cannot judge is not a bypass
                return original(self)
            if decision.abstained and self.score is not None:
                offenders.append(
                    f"{self.model_id}@{self.target_id} score={self.score!r} "
                    f"reason={decision.reason.value if decision.reason else None}"
                )
                raise AssertionError(
                    f"a withheld prediction was serialised directly: {self.model_id}"
                    f"@{self.target_id} (reason="
                    f"{decision.reason.value if decision.reason else None}) from "
                    f"{caller.filename}:{caller.lineno}. It must go through "
                    "np_core.models.policy.serialize, which nulls the score first."
                )
            return original(self)

        monkeypatch.setattr(PredictionCls, "to_dict", guarded)

        exercised = 0
        for method, path, body in _sample_requests():
            client.request(method, path, json=body)
            exercised += 1

        monkeypatch.setattr(PredictionCls, "to_dict", original)
        assert exercised >= 8, f"only exercised {exercised} routes"
        assert not offenders, "routes serialised withheld predictions: " + "; ".join(offenders)

    def test_builder_serialises_through_the_policy(self):
        """`profile/builder.py` must not call `Prediction.to_dict()` on a prediction."""
        import ast
        import inspect

        import np_core.profile.builder as builder

        tree = ast.parse(inspect.getsource(builder))
        called = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert "serialize" in called, "profile/builder.py never calls policy.serialize"
        assert "serialized_predictions" in called, (
            "profile/builder.py never uses its policy-serialising accessor"
        )
