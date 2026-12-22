"""API integration tests against the real FastAPI app.

Every test here exercises the HTTP surface a frontend would actually call, with the
real registry and the real (possibly empty) evidence store. Nothing is mocked except
the model artifacts, which the runtime already handles by reporting them unavailable.
"""

from __future__ import annotations

import json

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

    def test_out_of_domain_molecule_makes_the_ensemble_abstain(self, client):
        """The applicability gate must run before the ensemble, not after.

        Without that ordering the rule was dead code in the real request path and an
        out-of-domain molecule still received a confident ensemble number (haloperidol at
        ADORA2A: max Tanimoto 0.28, ensemble 0.047).

        The gate is asserted structurally rather than through one hand-picked molecule:
        for every target in a real profile, if the applicability verdict is False then the
        ensemble must have abstained.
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
            if app["in_domain"] is False:
                assert ens["abstain"] is True, (
                    f"{target['gene_symbol']}: out of domain but the ensemble still "
                    f"reported {ens['ensemble_score']}"
                )
                assert "applicability domain" in (ens["abstain_reason"] or "")
        if checked == 0:
            # No ensemble artifact is servable in this environment (absent, or a feature
            # -set mismatch that `_ensemble_compatible` refuses). The wiring cannot be
            # exercised, and saying so is better than a test that passes vacuously.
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
