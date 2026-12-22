"""Documentation consistency tests (Phase 3.5.2).

Rule 7: a scientifically correct query paired with a contradictory report is an incomplete result.
These tests read the committed documents and assert that the numbers they state agree with the
machine-readable artifacts, and that superseded documents are labelled as such.

They do not regenerate documents - that would duplicate the generator. They check that the generator's
output has not been hand-edited away from its source.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs" / "validation"
QUAL = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"

SNAP = "chembl-snapshot-20261201T075425Z"

FINAL = DOCS / "phase-03.5.2-final-reconciliation.md"
SUPERSEDED = DOCS / "phase-03.5-final-report.md"
QUALDOC = DOCS / "phase-03.5-multitarget-qualification.md"


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8") if p.exists() else ""


class TestAuthoritativeReportExists:

    def test_final_reconciliation_exists_and_states_the_contract(self):
        txt = _read(FINAL)
        assert txt, "the authoritative Phase 3.5.2 report is missing"
        for token in ("8,267", "7,693", "6,127"):
            assert token in txt, f"authoritative report omits cohort size {token}"

    def test_it_names_the_canonical_queries(self):
        txt = _read(FINAL)
        for q in ("eligible_v3", "eligible_v1", "eligible_v2", "exclusions_v3"):
            assert q in txt, f"authoritative report omits {q}"

    def test_it_states_the_validator_scope_honestly(self):
        txt = _read(FINAL)
        low = txt.lower()
        assert "not" in low and "sql" in low
        # It must not claim semantic equivalence.
        assert "prove semantic equivalence" in low or "cannot prove" in low, (
            "the report must state that the validator cannot prove semantic equivalence")


class TestSupersededReportIsLabelled:

    def test_old_final_report_is_marked_superseded(self):
        txt = _read(SUPERSEDED)
        assert txt
        head = txt[:1200].upper()
        assert "SUPERSEDED" in head, "the old final report must be marked superseded at the top"
        assert "DO NOT USE" in head or "NOT" in head

    def test_it_points_at_the_current_document(self):
        txt = _read(SUPERSEDED)
        assert "phase-03.5.2-final-reconciliation.md" in txt[:2000], (
            "the superseded report must name the authoritative successor")

    def test_it_explains_what_was_refuted(self):
        head = _read(SUPERSEDED)[:2500].lower()
        assert "refuted" in head or "was **refuted**" in head
        assert "displacement" in head


class TestQualificationDocHasNoStaleNumbers:

    @pytest.mark.parametrize("pattern,label", [
        (r"\b11,953\b", "v1 KCNH2 cohort size"),
        (r"\|\s*1,942\s*\|", "v1 KCNH2 assay count"),
        (r"\|\s*511\s*\|", "v1 OPRM1 assay count"),
        (r"\b6,673\b", "v1 OPRM1 cohort size"),
    ])
    def test_no_stale_v1_figures(self, pattern, label):
        txt = _read(QUALDOC)
        assert txt, "qualification document missing"
        assert not re.search(pattern, txt), (
            f"{label} still appears in the qualification document; it was superseded by the "
            f"stratified contracts and must be labelled historical or removed")

    def test_oprm1_rule_is_not_stated_as_assay_type_b(self):
        txt = _read(QUALDOC)
        # The rule may be MENTIONED as refuted, but must not be presented as the contract.
        for m in re.finditer(r"^\|.*OPRM1.*$", txt, re.M):
            line = m.group(0)
            if "assay_type = 'B'" in line and "neither" not in line.lower():
                pytest.fail(f"OPRM1 rule presented as assay_type='B': {line[:140]}")

    def test_generated_numbers_match_artifacts(self):
        """Spot-check the cohort table against the qualification summary."""
        if not (QUAL / "qualification_summary.json").exists():
            pytest.skip("qualification summary not generated in this checkout")
        summ = json.loads((QUAL / "qualification_summary.json").read_text(encoding="utf-8"))
        txt = _read(QUALDOC)
        for cid, m in summ.get("candidates", {}).items():
            a = m["accepted_composition"]
            assert f"{a['assays']:,}" in txt, (
                f"{cid} assay count {a['assays']:,} from the artifact does not appear in the "
                f"qualification document")


class TestRegistryStatesVerifiedEvidence:

    def test_residual_mixtures_carry_explicit_denominators(self):
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        for c in reg["candidates"]:
            me = c.get("measured_evidence") or {}
            rm = me.get("residual_mixture")
            if not rm:
                continue
            assert rm.get("denominator"), (
                f"{c['candidate_id']}: residual mixture has no denominator - a percentage without "
                f"one is meaningless")
            assert rm.get("percentage_denominator_explicit"), (
                f"{c['candidate_id']}: the percentage's denominator is not stated")

    def test_ache_has_a_witness(self):
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "ache_ic50")
        rm = c["measured_evidence"]["residual_mixture"]
        assert rm.get("witness_source_activity_id"), (
            "the ACHE BChE finding has no witness; a count without an example is an assertion")

    def test_oprm1_records_the_withdrawn_figure(self):
        reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "oprm1_ki")
        rec = c["measured_evidence"]["residual_mixture"]["set_reconciliation"]
        assert rec["withdrawn_figure"] == 152
        assert "unsupported inference" in rec["withdrawal_reason"].lower()
        assert rec["names_no_radiolabel"] == 481
        assert "155 + 481 = 636" in rec["identity"]


class TestAgentsCharter:

    def test_charter_exists_with_all_twelve_rules(self):
        p = ROOT / "AGENTS.md"
        assert p.exists(), "the root AGENTS.md charter is missing"
        txt = p.read_text(encoding="utf-8")
        for n in range(1, 13):
            assert f"## Rule {n} " in txt, f"Rule {n} is missing from AGENTS.md"

    def test_charter_forbids_merging(self):
        txt = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        assert "never merge a pull request" in txt.lower()

    def test_charter_requires_strict_database_mode(self):
        txt = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        assert "NPN_REQUIRE_DATABASE_TESTS" in txt
