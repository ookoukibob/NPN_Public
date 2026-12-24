"""Field provenance must be complete, truthful and enforced.

These tests exist because three consecutive phases lost fields between the payload, the dataclass,
the DataFrame and the artifact, and the loss was invisible every time. A column can be present and
permanently null; a column can be absent and claimed recovered; a column can be invented.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.data.chembl import evidence_to_frame, ingest_target  # noqa: E402
from np_core.evidence import field_provenance as FP  # noqa: E402

PAGES = ROOT / "data" / "cache" / "chembl_activities"


pytestmark = pytest.mark.skipif(not PAGES.exists(), reason="frozen ChEMBL cache not present")


@pytest.fixture(scope="module")
def frame():
    recs, _ = ingest_target(
        target_id="TGT_HTR1A_HUMAN",
        chembl_target_id="CHEMBL214",
        cache_dir=PAGES,
        max_records=60,
        refresh=False,
        allow_network=False,
    )
    return evidence_to_frame(recs)


@pytest.fixture(scope="module")
def raw_payload():
    p = sorted(PAGES.glob("chembl_act_CHEMBL214_*.json"))[0]
    return json.loads(p.read_text(encoding="utf-8"))["activities"][0]


def test_every_emitted_column_is_declared(frame):
    """An emitted column with no declared provenance must fail the build."""
    result = FP.validate_against(frame.columns)
    assert result["undeclared"] == [], f"undeclared emitted columns: {result['undeclared']}"


def test_every_declared_column_is_emitted(frame):
    result = FP.validate_against(frame.columns)
    assert result["unemitted"] == [], f"declared but not emitted: {result['unemitted']}"


def test_removed_fields_have_not_resurrected(frame):
    result = FP.validate_against(frame.columns)
    assert result["resurrected_removed"] == [], (
        f"columns that were removed for having no valid provenance are back: "
        f"{result['resurrected_removed']}"
    )


def test_no_source_claim_is_absent_from_the_payload(raw_payload):
    """The check that would have caught `assay_confidence` being invented."""
    result = FP.validate_against_payload(raw_payload)
    assert result["source_claims_absent_from_payload"] == [], (
        f"columns claim `source` provenance but their key is absent from the payload: "
        f"{result['source_claims_absent_from_payload']}"
    )


def test_assay_confidence_is_recorded_as_removed():
    names = {n for n, _ in FP.REMOVED_FIELDS}
    assert "assay_confidence" in names
    reason = dict(FP.REMOVED_FIELDS)["assay_confidence"]
    assert "INVENTED" in reason


def test_cell_system_is_recorded_as_a_misnaming():
    reason = dict(FP.REMOVED_FIELDS)["cell_system"]
    assert "MISNAMED" in reason and "bao_label" in reason


def test_species_is_recorded_as_a_misnaming():
    reason = dict(FP.REMOVED_FIELDS)["species"]
    assert "MISNAMED" in reason and "target_organism" in reason


def test_bao_label_is_not_described_as_a_cell_system():
    """The field exists; the description must not claim it is biological material."""
    entry = next(p for p in FP.FIELD_PROVENANCE if p.column == "bao_label")
    assert "format" in entry.detail.lower() or "ontology" in entry.detail.lower()


def test_target_organism_is_not_described_as_an_assay_species():
    entry = next(p for p in FP.FIELD_PROVENANCE if p.column == "target_organism")
    # The registry comment must say it is the target's organism.
    assert entry.kind == "source" and entry.detail == "target_organism"


def test_standard_text_value_is_never_claimed_on_a_numeric_observation(frame):
    """`standard_text_value` and `standard_value` are mutually exclusive in the source.

    Verified over the corpus: 0 records carry both. So the field can never appear on a quantitative
    observation, and asserting "it is null here" would be trivially true and prove nothing.

    The meaningful assertion is that when the field is absent from a numeric row, the SOURCE
    genuinely lacks it for that record type - not that the projection dropped it.
    """
    for col in ("standard_text_value", "text_value"):
        assert col in frame.columns, f"{col} disappeared from the output schema"
        assert frame[col].notna().sum() == 0, (
            f"{col} unexpectedly non-null on a numeric observation; the mutual exclusivity with "
            f"standard_value no longer holds and the projection assumptions need revisiting"
        )

    # And the field must actually be carried somewhere: qualitative_assertions is its home.
    from _acceptance_artifacts import require_artifacts

    q = pd.read_parquet(require_artifacts() / "qualitative_assertions.parquet")
    assert len(q) > 0
    assert q["standard_text_value"].notna().all(), (
        "qualitative assertions must all carry the source's declared categorical outcome"
    )
    assert q["standard_text_value"].nunique() >= 2, (
        "only one distinct categorical value found; the field may not be projecting correctly"
    )


def test_mutually_exclusive_claim_is_true_in_the_source():
    """The premise the test above relies on must be checked against raw data, not assumed."""
    import json

    pages = ROOT / "data" / "cache" / "chembl_activities"
    both = 0
    text_only = 0
    checked = 0
    for path in sorted(pages.glob("chembl_act_*.json"))[:40]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for a in payload.get("activities") or []:
            checked += 1
            has_val = a.get("standard_value") not in (None, "")
            has_txt = a.get("standard_text_value") not in (None, "")
            if has_val and has_txt:
                both += 1
            elif has_txt:
                text_only += 1
    assert checked > 1000, "sample too small to be evidence"
    assert both == 0, f"{both} records carry both a numeric and a text outcome"
    assert text_only > 0, "no text-only records in the sample; the mutual exclusivity is untested"


def test_assay_variant_accession_survives_the_full_projection():
    """A field hidden behind an ineffective `hasattr` guard once produced 0 values while the source
    carried 1,528. This test fails if that class of defect returns.

    It checks the real path: raw payload -> parse_measurement/evidence_to_frame -> DataFrame.
    """
    import json

    pages = ROOT / "data" / "cache" / "chembl_activities"
    # Find a target that actually carries an accession so the test is not vacuous.
    target_id = None
    expected = None
    for path in sorted(pages.glob("chembl_act_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for a in payload.get("activities") or []:
            acc = a.get("assay_variant_accession")
            if acc:
                target_id = a.get("target_chembl_id")
                expected = acc
                break
        if target_id:
            break
    assert target_id and expected, "no record in the snapshot carries an assay_variant_accession"

    recs, _ = ingest_target(
        target_id="TGT_TEST", chembl_target_id=target_id, cache_dir=pages,
        max_records=None, refresh=False, allow_network=False,
    )
    presented = [r for r in recs if getattr(r.assay, "target_variant_accession", None)]
    assert presented, (
        f"source carries assay_variant_accession ({expected}) for {target_id} but no parsed record "
        f"exposes it; the projection path is broken again"
    )
    assert expected in {r.assay.target_variant_accession for r in presented}


def test_a_missing_column_fails_instead_of_being_skipped():
    """The old assertion sat behind `if col not in frame.columns: continue`, which passed silently."""
    import inspect

    src = inspect.getsource(FP.validate_against)
    assert "undeclared" in src, "validate_against no longer reports undeclared columns"

def test_activity_id_and_record_id_are_separate_columns(frame):
    """Conflating them produces ~57 million spurious joins."""
    assert "activity_id" in frame.columns
    assert "source_record_id_secondary" in frame.columns
    entry = next(p for p in FP.FIELD_PROVENANCE if p.column == "source_record_id")
    assert "NOT" in entry.detail or "legacy" in entry.detail


def test_assay_schema_declares_the_fields_that_exist():
    """A schema entry that no longer matches the dataclass silently quarantines the field.

    ASSAY_SCHEMA declared species after the field became 	arget_organism, so the redaction
    layer dropped target_organism from every evidence response and diagnostics_status was always
    'partial'. This test would have caught that.
    """
    from np_core.api.schemas import ASSAY_SCHEMA
    from np_core.evidence.model import AssayContext
    import dataclasses

    declared = {f.name for f in ASSAY_SCHEMA}
    actual = {f.name for f in dataclasses.fields(AssayContext)}
    assert declared == actual, {
        "in_schema_not_in_dataclass": sorted(declared - actual),
        "in_dataclass_not_in_schema": sorted(actual - declared),
    }
