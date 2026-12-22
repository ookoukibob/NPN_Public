"""API integration tests against the real FastAPI app.

Every test here exercises the HTTP surface a frontend would actually call, with the
real registry and the real (possibly empty) evidence store. Nothing is mocked except
the model artifacts, which the runtime already handles by reporting them unavailable.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from np_core.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


COCAINE = "COC(=O)[C@H]1CC[C@@H]2CN1C[C@@H](OC(=O)c1ccccc1)C2"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
HALOPERIDOL = "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1"


class TestPlatformRoutes:
    def test_health_reports_registry_and_store(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["registry_loaded"] is True
        assert body["registry_targets"] > 100

    def test_models_route_lists_availability_with_reasons(self, client):
        r = client.get("/api/models")
        body = r.json()
        assert "models" in body and "ensemble" in body
        for m in body["models"]:
            if not m.get("available"):
                assert m.get("unavailable_reason")

    def test_datasets_route_exposes_manifest_and_hash(self, client):
        body = client.get("/api/datasets").json()
        assert body["manifest"] is not None
        assert len(body["manifest"]["activity_sha256"]) == 64

    def test_training_manifest_is_not_displaced_by_the_external_set(self, client):
        """`data/datasets/` holds more than one manifest; the training one must win.

        Phase 2 added `external_pdsp_ki.manifest.json`. A manifest picked by
        filename sort would have made the external validation set "the" dataset,
        which is how an out-of-distribution number gets presented as an internal
        one. The route must report the training dataset by identity.
        """
        body = client.get("/api/datasets").json()
        assert body["training_dataset_id"] == "cns_chembl_v1"
        assert body["manifest"]["dataset_id"] == "cns_chembl_v1"
        external_manifest = Path(__file__).resolve().parents[3] / "data" / "datasets" / "external_pdsp_ki.manifest.json"
        if external_manifest.is_file():
            assert "external_pdsp_ki" in body["manifests"]
            # the external set is listed, but is never the reported training set
            assert body["manifests"]["external_pdsp_ki"]["dataset_id"] == "external_pdsp_ki"
        else:
            # Public-copy policy omits the PDSP/BindingDB-derived manifest pending redistribution review.
            assert "external_pdsp_ki" not in body["manifests"]


class TestReliabilityRoute:
    """Phase 3: the platform must expose what it knows about its own reliability."""

    def test_reliability_route_reports_domain_calibration_and_policy(self, client):
        r = client.get("/api/reliability")
        assert r.status_code == 200
        body = r.json()
        assert "applicability_domain" in body
        assert "calibration" in body
        assert "abstention_policy" in body
        assert body["abstention_policy"]["version"]
        assert len(body["abstention_policy"]["reasons"]) == 9

    def test_every_model_reports_whether_a_domain_is_actually_attached(self, client):
        """`attached: false` must be distinguishable from "attached and permissive".

        The Phase 3 defect was a model card *claiming* an applicability domain that the
        serving code did not implement. The route must report the artifact's real state.
        """
        body = client.get("/api/reliability").json()
        for model_id, status in body["applicability_domain"].items():
            assert "attached" in status
            if not status["attached"]:
                assert status.get("reason"), f"{model_id} says no domain but gives no reason"

    def test_calibration_block_states_its_partition_and_event(self, client):
        """An ECE without its partition and event is not interpretable."""
        body = client.get("/api/reliability").json()
        calibration = body.get("calibration")
        if calibration is None:
            pytest.skip("calibration analysis not run in this checkout")
        assert calibration["partition"]
        assert calibration["event"]
        assert "NOT" in calibration["event"].upper() or "not" in calibration["event"]


class TestAbstentionEnforcement:
    """Phase 3 B5: abstention must be enforced in the request path, not just declared."""

    def test_predictions_carry_an_abstention_block(self, client):
        r = client.post(
            "/api/predict",
            json={"structure": "c1ccc2[nH]ccc2c1", "targets": ["TGT_ACHE_HUMAN"],
                  "max_targets": 1},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["abstention_policy"]["version"]
        for model_id, plist in body["predictions"].items():
            for p in plist:
                assert "abstention" in p
                assert "abstained" in p["abstention"]

    def test_an_abstained_prediction_has_no_score(self, client):
        """The core invariant: a withheld score must not be readable as a prediction.

        Phase 3.1 §5 changed *which* predictions abstain: an out-of-domain tier only withholds
        when its thresholds carry `validation_status == "validated"`. The shipped artifacts
        carry `unvalidated` thresholds, so a PEG chain now warns rather than abstains — this
        test previously asserted the unconditional behaviour and correctly failed.

        The invariant is asserted two ways: over whatever the live artifacts produce, and over
        a synthetic abstention so the property is checked even when nothing abstains live.
        """
        from np_core.models.abstention import AbstentionPolicy
        from np_core.models.base import Prediction
        from np_core.models.policy import serialize

        # (a) live: whatever abstains must carry no score
        r = client.post(
            "/api/predict",
            json={"structure": "OCCOCCOCCOCCOCCOCCOCCOCCO", "targets": ["TGT_ACHE_HUMAN"],
                  "max_targets": 1},
        )
        for model_id, plist in r.json()["predictions"].items():
            for p in plist:
                if p["abstention"]["abstained"]:
                    assert p["score"] is None, (
                        f"{model_id} abstained but still exposed a score"
                    )
                    assert p["available"] is False
                    # Phase 3.2: the withheld number is NOT in the normal response, under any
                    # key. It lives in the audit record instead.
                    def _no_withheld_number(node):
                        if isinstance(node, dict):
                            return all(
                                not k.startswith("withheld") and _no_withheld_number(v)
                                for k, v in node.items()
                            )
                        if isinstance(node, list):
                            return all(_no_withheld_number(v) for v in node)
                        return True

                    assert _no_withheld_number(p), (
                        "the normal response still carries a withheld value or a withheld_* key"
                    )

        # (b) synthetic: a validated out-of-domain prediction must withhold, and the
        # serialiser must be what removes the score.
        pred = Prediction(
            model_id="probe", model_version="1", target_id="TGT_ACHE_HUMAN",
            score=0.93, score_kind="probability", in_domain=False,
            domain_detail={
                "calibrated": True,
                "tier": "out_of_domain",
                "thresholds": {"validation_status": "validated",
                               "validation_protocol": "probe",
                               "validated_population": "probe"},
            },
        )
        payload = serialize(pred)
        assert payload["abstention"]["abstained"] is True
        assert payload["score"] is None
        assert payload["score_kind"] is None
        assert payload["available"] is False
        # The withheld number must NOT reach the normal response; the audit record keeps it.
        from np_core.models.policy import serialize_audit

        assert "withheld_score" not in payload.get("diagnostics", {})
        audit = serialize_audit(pred)
        assert audit["withheld_value"] == pytest.approx(0.93)
        assert audit["value_withheld"] is True

        # (c) and the same tier with provisional thresholds must NOT withhold.
        provisional = Prediction(
            model_id="probe", model_version="1", target_id="TGT_ACHE_HUMAN",
            score=0.93, score_kind="probability", in_domain=False,
            domain_detail={
                "calibrated": True,
                "tier": "out_of_domain",
                "thresholds": {"validation_status": "provisional"},
            },
        )
        payload2 = serialize(provisional)
        assert payload2["abstention"]["abstained"] is False
        assert payload2["score"] == pytest.approx(0.93)
        assert payload2["abstention"]["detail"]["domain_warning"]

    def test_absence_is_never_rendered_as_zero(self, client):
        r = client.post(
            "/api/predict",
            json={"structure": "OCCOCCOCCOCCOCCOCCOCCOCCO", "targets": ["TGT_ACHE_HUMAN"],
                  "max_targets": 1},
        )
        for model_id, plist in r.json()["predictions"].items():
            for p in plist:
                if not p["available"]:
                    assert p["score"] is None
                    assert p["score_kind"] is None


class TestTargetRoutes:
    def test_list_all(self, client):
        body = client.get("/api/targets").json()
        assert body["count"] > 100
        assert body["coverage"]["n_targets"] == body["count"]

    def test_filter_by_family(self, client):
        body = client.get("/api/targets?family=gpcr").json()
        assert body["count"] > 50
        assert all(t["family"] == "gpcr" for t in body["targets"])

    def test_search(self, client):
        body = client.get("/api/targets?search=HTR2A").json()
        assert any(t["gene_symbol"] == "HTR2A" for t in body["targets"])

    @pytest.mark.parametrize("key", ["HTR2A", "TGT_HTR2A_HUMAN", "P28223", "CHEMBL224"])
    def test_resolve_by_four_identity_spaces(self, client, key):
        r = client.get(f"/api/targets/{key}")
        assert r.status_code == 200
        assert r.json()["target"]["gene_symbol"] == "HTR2A"

    def test_unknown_target_is_404_with_guidance(self, client):
        r = client.get("/api/targets/NOT_A_TARGET")
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "TARGET_NOT_FOUND"
        assert "gene symbol" in r.json()["error"]["message"]


class TestStandardizeRoute:
    def test_smiles(self, client):
        body = client.post("/api/standardize", json={"structure": COCAINE}).json()
        assert body["structure"]["molecular_formula"] == "C17H21NO4"
        assert body["descriptor_set_version"] == "desc-v1"
        assert len(body["descriptor_names"]) == 21
        assert 0.0 <= body["cns_descriptors"]["score"] <= 1.0

    def test_salt_stripping_is_reported(self, client):
        body = client.post(
            "/api/standardize", json={"structure": COCAINE + ".Cl"}
        ).json()
        assert body["structure"]["removed_fragments"] == ["Cl"]
        assert any("multi-fragment" in w for w in body["structure"]["warnings"])

    def test_inchi(self, client):
        body = client.post(
            "/api/standardize",
            json={"structure": "InChI=1S/C8H10N4O2/c1-10-4-9-6-5(10)7(13)12(3)8(14)11(6)2/h4H,1-3H3"},
        ).json()
        assert body["structure"]["input_format"] == "inchi"
        assert body["structure"]["inchikey"] == "RYYVLZVUVIJVGH-UHFFFAOYSA-N"

    def test_invalid_structure_is_422_with_a_code(self, client):
        r = client.post("/api/standardize", json={"structure": "not a molecule!!"})
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "PARSE_FAILED"
        assert "attempted_formats" in r.json()["error"]["detail"]

    def test_empty_is_refused(self, client):
        r = client.post("/api/standardize", json={"structure": "  "})
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "EMPTY_INPUT"


class TestEvidenceRoute:
    def test_no_evidence_is_reported_as_absent_not_negative(self, client):
        body = client.post(
            "/api/evidence", json={"structure": CAFFEINE, "target": "HTR2A"}
        ).json()
        assert body["records"] == []
        assert body["assessment"]["abstain"] is True
        assert "no evidence records" in body["assessment"]["abstain_reason"]

    def test_unknown_mechanism_is_rejected_with_the_vocabulary(self, client):
        r = client.post(
            "/api/evidence",
            json={"structure": CAFFEINE, "target": "HTR2A", "mechanism": "wobbly"},
        )
        assert r.status_code == 422
        assert "allowed" in r.json()["error"]["detail"]

    def test_binding_evidence_cannot_be_asked_for_an_agonist_claim(self, client):
        body = client.post(
            "/api/evidence",
            json={"structure": CAFFEINE, "target": "HTR2A", "mechanism": "agonist"},
        ).json()
        assert body["assessment"]["abstain"] is True


class TestProfileRoute:
    def test_profile_shape_and_separation_of_kinds(self, client):
        body = client.post(
            "/api/profile",
            json={"structure": CAFFEINE, "targets": ["HTR2A", "DRD2"], "max_targets": 5},
        ).json()
        assert "profile" in body and "summary" in body
        prof = body["profile"]
        assert prof["compound"]["canonical_smiles"]
        for t in prof["targets"]:
            # Experimental and predictions are separate arrays, by construction.
            assert isinstance(t["experimental"], list)
            assert isinstance(t["predictions"], list)
            assert t["claim"]
        assert prof["limitations"]

    def test_unavailable_predictions_do_not_carry_a_score(self, client):
        """A model with no coverage for a target must not emit `score: 0.0`.

        Regression: both adapters returned `score=0.0, in_domain=False, available` for
        uncovered targets, the UI rendered "0.00 probability", and the ensemble combined
        those zeros into 0.047 for DRD2 — a target with 14 measured records.
        """
        body = client.post(
            "/api/profile", json={"structure": CAFFEINE, "targets": ["SCN11A"]}
        ).json()
        target = body["profile"]["targets"][0]
        unavailable = [p for p in target["predictions"] if not p["available"]]
        assert unavailable, "SCN11A has too few ligands/positives to be covered"
        for p in unavailable:
            assert p["score"] is None
            assert p["score_kind"] is None
            assert p["notes"]

    def test_ensemble_abstains_when_no_model_covers_the_target(self, client):
        body = client.post(
            "/api/profile", json={"structure": CAFFEINE, "targets": ["SCN11A"]}
        ).json()
        target = body["profile"]["targets"][0]
        ens = target["ensemble"]
        if ens is None:
            pytest.skip("ensemble artifact not loaded in this environment")
        assert ens["abstain"] is True
        assert ens["ensemble_score"] is None
        assert "coverage" in ens["abstain_reason"]

    def test_applicability_verdict_and_ensemble_disagree_never_happen(self, client):
        """One response must not say "in domain" and "outside the domain" at once.

        Regression: `profile.builder` and `api.main` each derived an applicability verdict
        from the same flags, with different thresholds, so a single payload could contain
        `applicability.in_domain: true` alongside
        `ensemble.abstain_reason: "outside the applicability domain"`.
        """
        body = client.post(
            "/api/profile", json={"structure": HALOPERIDOL, "max_targets": 40}
        ).json()
        examined = 0
        for target in body["profile"]["targets"]:
            app = target["applicability"]
            ens = target["ensemble"]
            if app is None or ens is None:
                continue
            examined += 1
            if app["in_domain"] is True and ens["abstain"]:
                reason = ens["abstain_reason"] or ""
                assert "applicability domain" not in reason, (
                    f"{target['gene_symbol']}: applicability says in-domain, ensemble says "
                    f"{reason!r}"
                )
        if examined == 0:
            pytest.skip("no target produced both an applicability verdict and an ensemble")

    def test_ensemble_domain_abstention_is_validation_aware(self, client):
        """Phase 3.2: only a *validated* exclusion may withhold the ensemble.

        This test previously asserted `applicability.in_domain is False ⇒ ensemble abstains`.
        That is now wrong by design: `in_domain=False` covers both `marginal` and `unvalidated
        out_of_domain`, neither of which may withhold. The invariant it checks now is that the
        ensemble abstains on domain grounds **only** when the domain gate is eligible, and that
        the reason names eligibility rather than the deprecated boolean.
        """
        body = client.post(
            "/api/profile", json={"structure": HALOPERIDOL, "max_targets": 40}
        ).json()
        checked = 0
        for target in body["profile"]["targets"]:
            app = target["applicability"]
            ens = target["ensemble"]
            if app is None or ens is None:
                continue
            checked += 1

            eligible = bool(app.get("gate_eligible", False))
            if not eligible:
                # An ineligible gate must never be the *reason* the ensemble withheld.
                reason = (ens.get("abstain_reason") or "").lower()
                assert "applicability" not in reason, (
                    f"{target['gene_symbol']}: the ensemble abstained on domain grounds "
                    f"({ens.get('abstain_reason')!r}) but the gate was not eligible "
                    f"(tier={app.get('worst_tier')!r}, "
                    f"status={app.get('validation_status')!r})"
                )

        if checked == 0:
            models = client.get("/api/models").json()
            pytest.skip(
                "no servable ensemble: "
                + str(models["ensemble"].get("unavailable_reason"))
            )

    def test_unresolvable_targets_are_404(self, client):
        r = client.post(
            "/api/profile", json={"structure": CAFFEINE, "targets": ["NOPE", "ALSO_NOPE"]}
        )
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "NO_TARGETS_RESOLVED"

    def test_full_registry_is_capped(self, client):
        body = client.post(
            "/api/profile", json={"structure": CAFFEINE, "max_targets": 10}
        ).json()
        assert len(body["profile"]["targets"]) <= 10

    def test_profile_carries_provenance_block(self, client):
        body = client.post("/api/profile", json={"structure": CAFFEINE}).json()
        prov = body["provenance"]
        assert prov["np_core_version"]
        assert prov["descriptor_set_version"] == "desc-v1"
        assert prov["target_registry_version"]


class TestPredictRoute:
    def test_predict_reports_model_availability_honestly(self, client):
        body = client.post(
            "/api/predict", json={"structure": CAFFEINE, "targets": ["HTR2A"]}
        ).json()
        assert "predictions" in body
        assert body["note"].startswith("Every score is a model output")
        # whatever ran, it must declare itself
        for m in body["models_used"]:
            assert "model_id" in m


class TestMechanismRoute:
    def test_mechanism_without_evidence_returns_no_paths(self, client):
        # A molecule deliberately absent from the loaded evidence store: no
        # compound–target relationship is held, so no path may be invented.
        body = client.post(
            "/api/mechanism", json={"structure": "CCCCCCCCCCCCCCCCCC(=O)O"}
        ).json()
        assert body["n_paths"] == 0
        assert body["status_counts"]
        assert "weakest edge" in body["note"]

    def test_mechanism_with_evidence_produces_typed_paths(self, client):
        """Caffeine is in the loaded ChEMBL evidence (adenosine receptors)."""
        body = client.post("/api/mechanism", json={"structure": CAFFEINE}).json()
        if body["n_paths"] == 0:
            pytest.skip("evidence store not loaded in this environment")
        assert body["n_paths"] > 0
        for path in body["paths"]:
            assert path["weakest_status"] in {
                "experimental", "curated", "computational", "hypothesis"
            }
            # A chain of separately-established edges is never a single finding.
            assert path["supports_conclusion"] is False
            assert path["caveat"]


class TestReportRoute:
    def test_report_is_markdown_with_the_mandatory_sections(self, client):
        r = client.post(
            "/api/report", json={"structure": CAFFEINE, "targets": ["HTR2A"], "max_targets": 1}
        )
        assert r.status_code == 200
        text = r.text
        assert text.startswith("# CNS pharmacology research report")
        for section in (
            "## 1. Structure",
            "## 2. Reproducibility block",
            "## 3. Experimental evidence",
            "## 4. Computational predictions",
            "## 5. What this report does not say",
        ):
            assert section in text
        assert "This is not evidence of inactivity" in text or "No stored experimental" in text
        # The reproducibility block must be valid JSON inside the fence.
        block = text.split("```json")[1].split("```")[0]
        parsed = json.loads(block)
        assert "np_core_version" in parsed

    def test_report_for_invalid_structure_is_422(self, client):
        r = client.post("/api/report", json={"structure": "!!!!"})
        assert r.status_code == 422


class TestCORS:
    def test_cors_allows_any_origin(self, client):
        r = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert r.headers.get("access-control-allow-origin") in ("*", "http://localhost:5173")
