"""Phase 3.3.1 — release-boundary closure regressions.

A: numeric collections (FLOAT_LIST) are withheld with a withheld record.
B: STR_LIST is strict and free-form adapter text cannot carry a score.
C: prediction identity is checked against trusted serving context.
D: evidence provenance is an exact full path, not a basename.
F: public status routes do not disclose absolute filesystem paths.
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

import np_core.api.main as api_main
import np_core.api.schemas as schemas
from np_core.api.main import app
from np_core.models.base import Prediction
from np_core.models import policy
from np_core.models.policy import serialize

SENT = 0.765432109876


def _withheld(**domain_detail):
    detail = {
        "tier": "out_of_domain",
        "thresholds": {"validation_status": "validated",
                       "validation_protocol": "t", "validated_population": "t"},
    }
    detail.update(domain_detail)
    return Prediction(
        model_id="m", model_version="1.0.0", target_id="TGT_HTR2A_HUMAN",
        score=SENT, score_kind="z_score", in_domain=False, domain_detail=detail,
    )


# ---------------------------------------------------------------------------
# A — numeric collections
# ---------------------------------------------------------------------------


def test_float_list_is_withheld_with_the_record():
    """The defect: `FLOAT_LIST` had no withholding, so `top_similarities` published the score."""
    pred = _withheld()
    pred.diagnostics = {"top_similarities": [SENT, 0.31, 0.22]}
    out = serialize(pred)
    assert out["score"] is None
    assert out["diagnostics"]["top_similarities"] is None
    # The status must not claim the diagnostics are complete when a value was withheld.
    assert out["diagnostics_status"] == "partial"


def test_nested_float_lists_are_withheld():
    pred = _withheld()
    pred.diagnostics = {"per_fold": [{"fold": "0", "auc": SENT}]}
    out = serialize(pred)
    assert out["diagnostics"]["per_fold"][0]["auc"] is None


def test_a_presented_prediction_keeps_its_collections():
    pred = Prediction(
        model_id="m", model_version="1.0.0", target_id="TGT_HTR2A_HUMAN",
        score=0.31, score_kind="probability", in_domain=True,
        domain_detail={"tier": "in_domain"},
        diagnostics={"top_similarities": [0.42, 0.31]},
    )
    out = serialize(pred)
    assert out["diagnostics"]["top_similarities"] == [0.42, 0.31]
    assert out["diagnostics_status"] == "complete"


def test_a_malformed_collection_element_does_not_crash_the_response():
    pred = _withheld()
    pred.diagnostics = {"top_similarities": [0.4, {"oops": 1}, None, 0.2]}
    out = serialize(pred)  # must not raise
    assert isinstance(out, dict)


def _real_sea_lite():
    """A deterministic `SEALite` built from real fingerprints — no artifact, no mock.

    Ten fixed, valid, chemically distinct SMILES give a real ECFP4 matrix; `predict()` then runs
    the production `sphere_exclusion_similarity` path and produces a genuine z-score plus a
    genuine `top_similarities` list. Nothing here is hand-built: the whole point is to prove the
    real adapter's own diagnostics are withheld, which a fabricated `Prediction` cannot show.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    from np_core.chem.descriptors import fingerprint_matrix
    from np_core.models.sea_lite import SEALite, TargetLigandSet

    ligands = [
        "c1ccc2[nH]ccc2c1",
        "NCCc1ccc(O)c(O)c1",
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1",
        "c1ccc(cc1)C(=O)O",
        "CC(=O)Oc1ccccc1C(=O)O",
        "c1ccncc1",
        "CCN(CC)CC",
        "O=C1NC(=O)C(=O)N1",
    ]
    mols = [Chem.MolFromSmiles(s) for s in ligands]
    assert all(m is not None for m in mols), "a fixture SMILES failed to parse"
    matrix = fingerprint_matrix(mols, "ecfp4")
    ts = TargetLigandSet(
        target_id="TGT_HTR2A_HUMAN",
        matrix=matrix,
        n_ligands=len(ligands),
        null_mu=0.20,
        null_beta=0.05,
        null_n=200,
    )
    return SEALite({"TGT_HTR2A_HUMAN": ts}, min_ligands_for_null=8)


def test_the_real_sea_lite_adapter_diagnostics_are_withheld():
    """Adapter → real predict() → production serialize. No artifact, no skip, no mock.

    The previous version of this test built `Runtime()` without calling `.load()`, so `models` was
    always empty and the test skipped forever — while its assertion sat inside
    `if sims is not None`, so it would have passed vacuously even if it had run.
    """
    model = _real_sea_lite()
    preds = model.predict("c1ccc2[nH]ccc2c1", ["TGT_HTR2A_HUMAN"])
    assert len(preds) == 1
    pred = preds[0]

    # 1. The adapter genuinely produced a score and real numeric diagnostics.
    assert pred.available is True
    assert isinstance(pred.score, float) and pred.score == pred.score  # not NaN
    sims = (pred.diagnostics or {}).get("top_similarities")
    assert isinstance(sims, list) and sims, "the adapter produced no top_similarities"
    assert all(isinstance(v, (int, float)) for v in sims)
    assert sims[0] == pytest.approx(1.0, abs=1e-6), (
        "the query is identical to a ligand, so the top similarity must be 1.0"
    )
    real_score = pred.score

    # 2. Force the withheld state using real policy inputs, not a fabricated score.
    pred.in_domain = False
    pred.domain_detail = {
        **(pred.domain_detail or {}),
        "tier": "out_of_domain",
        "thresholds": {"validation_status": "validated",
                       "validation_protocol": "t", "validated_population": "t"},
    }

    # 3. Production serialisation.
    out = serialize(pred)
    assert out["score"] is None, "the real adapter score was published on a withheld record"
    assert out["value_withheld"] is True
    assert out["diagnostics_status"] == "partial"
    # 4. The adapter's own numeric collection is gone, and the real score is nowhere in the body.
    assert (out.get("diagnostics") or {}).get("top_similarities") is None
    assert str(real_score) not in str(out)
    detector = policy.find_audit_channel_violations(out, real_score)
    assert detector == [], f"the real score survived at {detector}"


def test_the_sea_lite_adapter_keeps_its_diagnostics_when_presented():
    """The complement: a non-withheld real prediction still reports its similarities.

    This fixture is presented (in-domain), so there is no conditional skip: if a future change
    makes it withheld, the assertion below fails rather than silently disappearing.
    """
    model = _real_sea_lite()
    pred = model.predict("c1ccc2[nH]ccc2c1", ["TGT_HTR2A_HUMAN"])[0]
    out = serialize(pred)
    assert out["value_withheld"] is False, (
        "the in-domain fixture became withheld; investigate before relaxing this"
    )
    sims = (out.get("diagnostics") or {}).get("top_similarities")
    assert isinstance(sims, list) and sims, (
        "a presented prediction lost its declared numeric diagnostics"
    )


# ---------------------------------------------------------------------------
# B — text channels
# ---------------------------------------------------------------------------


def test_str_list_does_not_stringify_arbitrary_objects():
    """`str(item)` produced `"{'hidden': 0.765432109876}"` — a score published as text."""
    pred = _withheld(reasons=[{"hidden": SENT}, f"score was {SENT}", "plain reason"])
    out = serialize(pred)
    reasons = (out.get("domain_detail") or {}).get("reasons")
    assert reasons is None, "free-form adapter text was published for a withheld record"
    assert str(SENT) not in str(out.get("domain_detail"))


def test_a_safe_identifier_list_survives_when_withheld():
    """Structural identifiers are not free-form text and must not be withheld."""
    pred = _withheld(signals={"missing_signals": ["scaffold_novel", "descriptor_z"]})
    out = serialize(pred)
    signals = (out.get("domain_detail") or {}).get("signals") or {}
    assert signals.get("missing_signals") == ["scaffold_novel", "descriptor_z"]


def test_a_non_string_in_a_strict_list_is_rejected_not_coerced():
    pred = _withheld(signals={"missing_signals": ["ok", {"nested": 1}, 42]})
    out = serialize(pred)
    vals = ((out.get("domain_detail") or {}).get("signals") or {}).get("missing_signals")
    assert vals == ["ok"], "a non-string element was coerced or published"


def test_a_presented_prediction_keeps_its_reasons():
    pred = Prediction(
        model_id="m", model_version="1", target_id="TGT_HTR2A_HUMAN",
        score=0.3, score_kind="probability", in_domain=True,
        domain_detail={"tier": "in_domain", "reasons": ["inside on all axes"]},
    )
    out = serialize(pred)
    assert (out.get("domain_detail") or {}).get("reasons") == ["inside on all axes"]


# ---------------------------------------------------------------------------
# C — identity validation at the serving boundary
# ---------------------------------------------------------------------------


class _Card:
    def __init__(self, model_id, version):
        self.model_id = model_id
        self.version = version
        self.task = "t"
        self.display_name = "d"
        self.computes = "c"
        self.does_not_compute = "n"


class _Adapter:
    def __init__(self, model_id, version, preds):
        self.card = _Card(model_id, version)
        self._preds = preds

    def predict(self, smiles, targets):
        return list(self._preds)


def _pred(model_id, version, target):
    return Prediction(model_id=model_id, model_version=version, target_id=target,
                      score=0.5, score_kind="probability")


def test_correct_identity_is_accepted():
    ok = _pred("m1", "1.0", "T1")
    acc, rej = api_main._validate_prediction_identity(
        model_id="m1", adapter=_Adapter("m1", "1.0", []),
        predictions=[ok], requested_targets=["T1"],
    )
    assert acc == [ok] and rej == []


def test_spoofed_model_id_is_rejected():
    bad = _pred("other_model", "1.0", "T1")
    acc, rej = api_main._validate_prediction_identity(
        model_id="m1", adapter=_Adapter("m1", "1.0", []),
        predictions=[bad], requested_targets=["T1"],
    )
    assert acc == []
    assert rej[0]["reason"] == "identity_model_id_mismatch"
    assert rej[0]["reported"] == "other_model"
    assert rej[0]["authoritative"] == "m1"


def test_mismatched_version_is_rejected():
    bad = _pred("m1", "9.9", "T1")
    acc, rej = api_main._validate_prediction_identity(
        model_id="m1", adapter=_Adapter("m1", "1.0", []),
        predictions=[bad], requested_targets=["T1"],
    )
    assert acc == []
    assert rej[0]["reason"] == "identity_model_version_mismatch"


def test_unrequested_target_is_rejected():
    bad = _pred("m1", "1.0", "T_OTHER")
    acc, rej = api_main._validate_prediction_identity(
        model_id="m1", adapter=_Adapter("m1", "1.0", []),
        predictions=[bad], requested_targets=["T1"],
    )
    assert acc == []
    assert rej[0]["reason"] == "identity_target_not_requested"


def test_duplicate_model_target_is_rejected():
    a = _pred("m1", "1.0", "T1")
    b = _pred("m1", "1.0", "T1")
    acc, rej = api_main._validate_prediction_identity(
        model_id="m1", adapter=_Adapter("m1", "1.0", []),
        predictions=[a, b], requested_targets=["T1"],
    )
    assert len(acc) == 1
    assert rej[0]["reason"] == "duplicate_model_target_prediction"


def test_registration_id_disagreeing_with_card_is_surfaced():
    acc, rej = api_main._validate_prediction_identity(
        model_id="registry_key", adapter=_Adapter("card_id", "1.0", []),
        predictions=[_pred("registry_key", "1.0", "T1")], requested_targets=["T1"],
    )
    assert rej[0]["reason"] == "registration_id_disagrees_with_card"


def test_missing_identity_is_rejected():
    acc, rej = api_main._validate_prediction_identity(
        model_id="m1", adapter=_Adapter("m1", "1.0", []),
        predictions=[Prediction(model_id="m1", model_version="", target_id="T1",
                                score=0.5, score_kind="probability")],
        requested_targets=["T1"],
    )
    assert acc == []


def test_an_adapter_reporting_a_foreign_identity_is_omitted():
    """A mismatching prediction is omitted at the serving boundary, never rewritten."""
    acc, rej = api_main._validate_prediction_identity(
        model_id="m1", adapter=_Adapter("m1", "1.0", []),
        predictions=[_pred("impostor", "1.0", "T1")], requested_targets=["T1"],
    )
    assert acc == []
    assert rej and rej[0]["reason"] == "identity_model_id_mismatch"


# ---------------------------------------------------------------------------
# D — evidence provenance is an exact path
# ---------------------------------------------------------------------------


def test_registration_does_not_authorise_a_same_named_field_elsewhere(monkeypatch):
    monkeypatch.setattr(schemas, "EVIDENCE_PROVENANCE_FIELDS",
                        frozenset({"diagnostics.affinity"}))
    assert schemas.is_evidence_sourced("diagnostics.affinity") is True
    assert schemas.is_evidence_sourced("domain_detail.affinity") is False
    assert schemas.is_evidence_sourced("domain_detail.nested.affinity") is False


def test_an_adapter_cannot_self_declare_provenance():
    """The registry is a module constant; nothing in `Prediction` can reach it."""
    assert schemas.EVIDENCE_PROVENANCE_FIELDS == frozenset()
    pred = _withheld()
    pred.diagnostics = {"evidence_sourced": True, "provenance": "evidence"}
    out = serialize(pred)
    # The claim is just an undeclared field, quarantined like any other.
    assert "evidence_sourced" not in (out.get("diagnostics") or {})


def test_empty_registry_means_nothing_is_publishable():
    assert schemas.is_evidence_sourced("diagnostics.experimental_ki_nM") is False


# ---------------------------------------------------------------------------
# F — no absolute filesystem paths on public status routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "route", ["/api/health", "/api/models", "/api/reliability", "/api/datasets"]
)
def test_status_routes_do_not_disclose_absolute_paths(route):
    with TestClient(app) as c:
        text = c.get(route).text
    for marker in ("D:\\", "C:\\", "\\\\Users", "/home/", "/Users/", "/tmp/"):
        assert marker not in text, f"{route} discloses a filesystem path ({marker})"


def test_model_status_keeps_operational_information():
    """The fix removes the path, not the status."""
    with TestClient(app) as c:
        body = c.get("/api/health").json()
    models = (body.get("provenance") or {}).get("models") or body.get("models") or {}
    for entry in models.values():
        if not isinstance(entry, dict):
            continue
        assert "path" not in entry
        if entry.get("loaded"):
            assert entry.get("artifact"), "the artifact name should still be reported"


# ---------------------------------------------------------------------------
# Phase 3.3.1 review findings
# ---------------------------------------------------------------------------


def test_a_numeric_map_is_withheld_like_a_list():
    """`MAP_SCALAR` projected through `_project_scalar(FLOAT, …)`, which had no withholding.

    Measured before the fix: `uncertainty_components` published the withheld z-score twice while
    `diagnostics_status` said "complete" — the same defect closed for FLOAT_LIST, one container
    over.
    """
    pred = _withheld()
    pred.uncertainty_components = {"isotonic_residual_sd": SENT, "label_count_adequacy": SENT}
    out = serialize(pred)
    comps = out.get("uncertainty_components") or {}
    assert all(v is None for v in comps.values()), "a numeric map published the withheld score"
    assert SENT not in comps.values()
    assert out["diagnostics_status"] == "partial"


def test_free_form_scalar_text_is_withheld_with_the_record():
    """`interpretation` is an adapter explanation and can embed a score."""
    pred = _withheld(interpretation=f"z={SENT}")
    out = serialize(pred)
    assert (out.get("domain_detail") or {}).get("interpretation") is None


def test_triggered_by_is_treated_as_adapter_text_not_an_identifier():
    """It carries signal names but is adapter-produced prose; withheld with the record."""
    pred = _withheld(triggered_by=[f"z={SENT}"])
    out = serialize(pred)
    assert (out.get("domain_detail") or {}).get("triggered_by") is None


def test_an_identity_violation_persists_in_model_status():
    """The record was written and then popped by the transient-clearing branch in one call."""
    from np_core.api.runtime import Runtime  # noqa: F401  (import for symmetry)

    with TestClient(app) as c:
        rt = api_main.get_runtime()
        original = dict(rt.models)

        class _Card:
            model_id = "fixture"
            version = "1.0"
            task = "t"
            display_name = "d"
            computes = "c"
            does_not_compute = "n"

        class _Adapter:
            card = _Card()
            is_available = staticmethod(lambda: True)

            def predict(self, smiles, targets):
                return [Prediction(model_id="impostor", model_version="1.0",
                                   target_id=targets[0], score=0.5, score_kind="probability")]

        rt.models["fixture"] = _Adapter()
        try:
            c.post("/api/predict", json={"structure": "c1ccc2[nH]ccc2c1",
                                         "targets": ["TGT_HTR2A_HUMAN"], "max_targets": 1})
            status = rt.model_status.get("fixture", {})
            assert status, "the identity violation was erased in the same call"
            assert status.get("identity_violation_count") == 1
            assert status.get("reason")
        finally:
            rt.models.clear()
            rt.models.update(original)
            rt.model_status.pop("fixture", None)


def test_an_unverifiable_version_fails_closed():
    """A card with no version used to disable the check, publishing a bogus claim."""
    acc, rej = api_main._validate_prediction_identity(
        model_id="m1", adapter=_Adapter("m1", None, []),
        predictions=[_pred("m1", "9.9.9-wrong", "T1")], requested_targets=["T1"],
    )
    assert acc == [], "a prediction with an unverifiable version was published"
    assert rej[0]["reason"] == "identity_version_unverifiable"
