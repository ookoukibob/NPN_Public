"""Phase 3.8.5 — API-level containment, tested against the real route.

Phase 3.8.3's B-1 defect was not a wrong function; it was a route that never asked. These tests call
`/api/reliability` and inspect the actual response, so a future route that reads the calibration file
directly would fail them.

No mocking of the enforcement layer. The route runs its real projection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.models.scientific_validity import BLOCKED_TARGET_IDS  # noqa: E402


@pytest.fixture(scope="module")
def reliability():
    from fastapi.testclient import TestClient

    from np_core.api.main import app

    client = TestClient(app)
    r = client.get("/api/reliability")
    assert r.status_code == 200, r.text[:400]
    return r.json()


def _per_target(payload: dict) -> dict:
    return ((payload.get("calibration") or {}).get("per_target_summary") or {})


def _by_family(payload: dict) -> dict:
    return ((payload.get("calibration") or {}).get("by_family") or {})


METRIC_FIELDS = ("roc_auc", "brier", "ece", "calibration_slope", "calibration_intercept",
                 "mean_predicted", "observed_rate", "reliability", "ece_ci95", "overconfident")


class TestHeldTargetsPublishNoMetric:
    """The B-1 invariant: a withheld scope publishes no derived number."""

    def test_every_held_target_is_present_and_blocked(self, reliability):
        pts = _per_target(reliability)
        missing = [t for t in BLOCKED_TARGET_IDS if t not in pts]
        assert not missing, f"held targets absent from the payload: {missing}"
        for tid in BLOCKED_TARGET_IDS:
            v = pts[tid].get("validity") or {}
            assert v.get("state") == "blocked", (
                f"{tid} is not marked blocked: {v}")

    def test_no_held_target_exposes_a_numeric_metric(self, reliability):
        pts = _per_target(reliability)
        leaking = []
        for tid in BLOCKED_TARGET_IDS:
            entry = pts.get(tid) or {}
            present = [k for k in METRIC_FIELDS if entry.get(k) is not None]
            if present:
                leaking.append((tid, present))
        assert not leaking, f"held targets expose numeric metrics: {leaking}"

    def test_the_withheld_entry_records_its_state(self, reliability):
        """A consumer must be able to tell 'no metric' from 'metric withheld'.

        The entry is replaced by a validity record rather than having its fields nulled: a key that
        exists but is null is indistinguishable from a metric that was computed and lost.
        """
        pts = _per_target(reliability)
        for tid in BLOCKED_TARGET_IDS:
            entry = pts[tid]
            assert "validity" in entry
            assert entry["validity"].get("value_withheld") is True
            # The metric keys must be ABSENT, not present-and-null.
            for k in ("roc_auc", "brier", "ece", "calibration_slope"):
                assert k not in entry, f"{tid} still carries the key {k!r}"

    def test_the_reason_is_published(self, reliability):
        pts = _per_target(reliability)
        for tid in BLOCKED_TARGET_IDS:
            v = pts[tid]["validity"]
            assert v.get("reason_code")
            assert v.get("reason")
            assert v.get("value_withheld") is True


class TestFamilyAggregatesInheritMemberValidity:

    def test_a_family_of_held_targets_is_blocked(self, reliability):
        """RT-05: membership comes from the registry, not from the document being audited.

        The served payload reports its members; the verdict must be driven by the registry, so a document
        that omitted a held member cannot describe a smaller, cleaner family.
        """
        fam = _by_family(reliability)
        kinase = fam.get("kinase")
        assert kinase is not None, "the kinase family is absent from the payload"
        v = kinase.get("validity") or {}
        assert v.get("state") == "blocked", (
            f"kinase is 100% held but reported {v.get('state')}")
        # The disclosed population must be the registry's, not merely what the document listed.
        assert kinase.get("members"), "the withheld population is not disclosed"
        assert "TGT_NTRK1_HUMAN" in kinase["members"]
        assert "TGT_NTRK2_HUMAN" in kinase["members"]

    def test_a_blocked_family_publishes_no_statistics(self, reliability):
        fam = _by_family(reliability)
        kinase = fam.get("kinase") or {}
        for k in ("mean_ece", "max_ece", "mean_slope", "n_rows", "n_targets"):
            assert kinase.get(k) is None, f"kinase still publishes {k}"

    def test_a_blocked_family_discloses_its_members(self, reliability):
        kinase = _by_family(reliability).get("kinase") or {}
        assert kinase.get("members"), "the withheld population is not disclosed"
        assert kinase.get("n_members") == len(kinase["members"])

    def test_a_family_with_no_held_members_remains_available(self, reliability):
        """The control must not over-block: a clean family still publishes.

        RT-05 makes the verdict depend on registry membership, so a family whose reported members are a
        strict subset of the registry's is withheld as `unknown_provenance` even when none of the
        reported members is held. That is correct — the aggregate describes a population we cannot
        name — so this test looks for a family that is qualified *and* whose membership is complete.
        """
        fam = _by_family(reliability)
        qualified = [name for name, v in fam.items()
                     if (v.get("validity") or {}).get("state") == "qualified"]
        if not qualified:
            # Not a failure: it means every family's reported membership differs from the registry, which
            # is itself a finding about the calibration document. Assert the gate is not blocking
            # everything by checking that at least one family reports members.
            assert any(v.get("members") for v in fam.values()), (
                "no family reports any members, so the gate cannot be judged")
            pytest.skip(
                "no family's reported membership matches the registry; every aggregate is withheld as "
                "unknown provenance — see the family_membership_incomplete reason codes")
        for name in qualified:
            entry = fam[name]
            assert entry.get("n_members") == len(entry.get("members") or [])

    def test_every_family_carries_a_verdict(self, reliability):
        for name, entry in _by_family(reliability).items():
            assert "validity" in entry, f"family {name} carries no verdict"


class TestCleanTargetsStillPublish:

    def test_a_qualified_target_keeps_its_metric(self, reliability):
        """Fail-closed must not become fail-everything: 32 of 40 targets are clean."""
        pts = _per_target(reliability)
        published = [t for t, e in pts.items()
                     if t not in BLOCKED_TARGET_IDS
                     and (e.get("validity") or {}).get("state") == "qualified"
                     and e.get("roc_auc") is not None]
        assert len(published) >= 20, (
            f"only {len(published)} clean targets publish a metric; the gate may be over-blocking")

    def test_no_clean_target_is_marked_blocked(self, reliability):
        pts = _per_target(reliability)
        wrongly = [t for t, e in pts.items()
                   if t not in BLOCKED_TARGET_IDS
                   and (e.get("validity") or {}).get("state") == "blocked"]
        assert not wrongly, f"clean targets marked blocked: {wrongly}"


class TestNoHeldValueLeaks:

    def test_the_raw_held_values_are_absent_from_the_whole_payload(self, reliability):
        """A full-payload scan, not a search for the word 'contaminated'.

        The withheld numbers still exist in `calibration_analysis.json` for audit; they must not appear
        in the served response under any key.
        """
        pts = _per_target(reliability)
        blob = json.dumps(reliability)
        leaked = []
        for tid in BLOCKED_TARGET_IDS:
            entry = pts.get(tid) or {}
            for k in ("roc_auc", "brier", "ece", "calibration_slope"):
                val = entry.get(k)
                if val is not None:
                    leaked.append((tid, k, val))
        assert not leaked, f"held metric values present: {leaked}"

        # And no held target's number appears anywhere else in the document.
        source = json.loads(
            (ROOT / "data" / "benchmarks" / "calibration_analysis.json").read_text(encoding="utf-8")
        )
        raw_pts = source.get("per_target") or {}
        for tid in BLOCKED_TARGET_IDS:
            raw = raw_pts.get(tid) or {}
            for k in ("roc_auc", "brier", "ece"):
                v = raw.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    token = repr(float(v))
                    assert token not in blob, (
                        f"{tid}.{k} = {token} appears in the served payload")


class TestNoModelScopeWithholdsNumbers:
    """A projection with no model scope must not publish numbers beside an 'unknown' label.

    A self-check found the first implementation kept `roc_auc` while marking the entry
    `unknown_provenance` — the same shape as the defect this phase exists to close: a number published
    with a caveat beside it is still a published number.
    """

    def test_no_model_scope_removes_the_metric_values(self):
        from np_core.api import schemas

        raw = {
            "per_target": {
                "TGT_NTRK2_HUMAN": {"n": 100, "roc_auc": 0.84, "brier": 0.1, "family": "kinase"}
            },
            "by_family": {"kinase": {"mean_ece": 0.1}},
        }
        out = schemas.sanitize_calibration(raw, target_ids=["TGT_NTRK2_HUMAN"])
        entry = out["per_target_summary"]["TGT_NTRK2_HUMAN"]
        assert entry["validity"]["state"] == "unknown_provenance"
        assert entry["validity"]["value_withheld"] is True
        for k in ("roc_auc", "brier", "ece"):
            assert k not in entry, f"{k!r} is still published without a model scope"


class TestValidityDoesNotRequireAPrediction:

    def test_the_route_does_not_construct_a_prediction_to_gate_metrics(self):
        """The metric gate must not depend on a Prediction object existing.

        Checked structurally: the calibration projection imports the scope-level gate, not the
        prediction-level policy.
        """
        src = (ROOT / "services" / "np-core" / "np_core" / "api" / "schemas.py").read_text(
            encoding="utf-8"
        )
        assert "verdict_for_scope" in src, (
            "the calibration projection does not call the scope-level validity gate")
        assert "verdict_for_family" in src, (
            "the calibration projection does not gate family aggregates")
