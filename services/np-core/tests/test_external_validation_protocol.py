"""The external-validation protocol must not overstate its own freeze condition.

An earlier version claimed it was written "before any external data exists". A PDSP Ki file with 1,438 DRD2
records had been tracked for 14 days by then. The claim was corrected in Phase 3.8.1 §6a.

These tests pin the corrected position so the overstatement cannot return, and pin the arithmetic of the
falsification thresholds so a future edit cannot quietly retune them.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PROTO = ROOT / "docs" / "validation" / "phase-03.8-external-validation-protocol.md"
EVAL = ROOT / "data" / "experiments" / "phase-03.6" / "drd2_ki_regression" / "evaluation.json"
PDSP = ROOT / "data" / "datasets" / "external_pdsp_ki.manifest.json"


def _text() -> str:
    if not PROTO.exists():
        pytest.skip("protocol not present")
    return PROTO.read_text(encoding="utf-8")


class TestFreezeClaimIsQualified:

    def test_protocol_does_not_claim_no_external_data_existed(self):
        t = _text()
        assert "before any external data exists" not in t.split("## 6a")[0].replace(
            "written \"before any external data exists\". That is not accurate", ""), (
            "the unqualified freeze claim has returned outside the correction section")

    def test_protocol_records_the_correction(self):
        t = _text()
        assert "6a." in t and "Correction" in t, "the correction section is missing"
        assert "2026-11-28" in t, "the earlier file's date is not recorded"
        assert "1,438" in t or "1438" in t, "the DRD2 row count is not recorded"

    def test_corrected_claim_is_the_narrow_one(self):
        t = _text()
        assert "Ki regression" in t
        assert "classification" in t, (
            "the protocol must distinguish classification use from regression use")


class TestThresholdsAreDerivedNotChosen:

    def test_mae_threshold_equals_twice_the_internal_mae(self):
        if not EVAL.exists():
            pytest.skip("evaluation.json absent")
        ev = json.loads(EVAL.read_text(encoding="utf-8"))
        mae = ev["evaluation_scaffold_disjoint"]["model"]["mae"]
        t = _text()
        m = re.search(r"twice\*\* the internal scaffold-disjoint MAE \(i\.e\. > ([\d.]+) pKi\)", t)
        assert m, "the MAE threshold is not stated with its derivation"
        stated = float(m.group(1))
        assert abs(stated - 2 * mae) < 0.01, (
            f"protocol states {stated} but 2 x {mae:.4f} = {2*mae:.4f}")

    def test_coverage_threshold_is_stated(self):
        t = _text()
        assert "75%" in t

    def test_r2_threshold_is_stated(self):
        t = _text()
        assert "negative" in t.lower()

    def test_minimum_structure_count_is_stated(self):
        t = _text()
        assert "100" in t


class TestProtocolHandlesTheRequiredCases:

    def test_censored_measurements_are_excluded_not_converted(self):
        t = _text()
        assert "Censored" in t
        assert "excluded" in t.lower()
        assert "Never converted" in t or "never converted" in t.lower()

    def test_bindingdb_pdsp_is_explicitly_disqualified(self):
        t = _text()
        assert "BindingDB-PDSP does not qualify" in t or "cannot serve" in t

    def test_structure_and_source_overlap_audits_are_required(self):
        t = _text()
        assert "InChIKey" in t
        assert "DOI" in t

    def test_interval_is_not_refitted_on_external_data(self):
        t = _text()
        assert "not refitted" in t.lower() or "not refitted" in t

    def test_retuning_invalidates_the_test_set(self):
        t = _text()
        assert "re-tuning" in t or "reported as such" in t


class TestPdspFileFactsAreAsRecorded:
    """The correction cites specific numbers; they must match the file."""

    def test_drd2_row_count_matches_the_manifest(self):
        if not PDSP.exists():
            pytest.skip("PDSP manifest absent")
        m = json.loads(PDSP.read_text(encoding="utf-8"))
        d2 = m.get("top_targets", {}).get("D(2) dopamine receptor")
        if d2 is None:
            pytest.skip("manifest does not list D(2)")
        t = _text()
        assert str(d2) in t.replace(",", ""), (
            f"manifest says {d2} DRD2 rows but the protocol does not record that figure")

    def test_pdsp_endpoint_is_ki(self):
        if not PDSP.exists():
            pytest.skip("PDSP manifest absent")
        m = json.loads(PDSP.read_text(encoding="utf-8"))
        assert m.get("endpoint", "").lower().startswith("ki")
