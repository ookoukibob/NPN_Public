"""Build synthetic qualification gate validation artifacts (Phase 3.9.5, Workstream F).

All cases are synthetic fixtures; expected gate outcomes are policy expectations (not
independent scientific ground truth). No record is qualified and training_qualification stays
NOT_QUALIFIED.

Usage: python -B scripts/build_qualification_gate_validation_v1.py --output-dir <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.evidence_contract import build_contract_record  # noqa: E402
from np_core.evidence_contract.contract import AssaySystemContext  # noqa: E402
from np_core.evidence_validation.qualification_gates import validate_gates  # noqa: E402
from np_core.evidence_remediation.models import TaskScope  # noqa: E402


def _activity(**overrides):
    base = {
        "activity_id": 99600001, "activity_comment": None, "action_type": None,
        "assay_chembl_id": "CHEMBL_SYN_ASSAY",
        "assay_description": "Synthetic assay description only.",
        "assay_type": "B", "assay_variant_accession": None, "assay_variant_mutation": None,
        "bao_endpoint": "BAO_0000188", "bao_label": "single protein format",
        "canonical_smiles": "CCO", "data_validity_comment": None,
        "document_chembl_id": "CHEMBL_SYN_DOC", "molecule_chembl_id": "CHEMBL_SYN_MOL",
        "parent_molecule_chembl_id": "CHEMBL_SYN_MOL", "pchembl_value": None,
        "potential_duplicate": 0, "record_id": 1, "src_id": 1, "standard_relation": "=",
        "standard_text_value": None, "standard_type": "Ki", "standard_units": "nM",
        "standard_value": "10.0", "target_chembl_id": "CHEMBL_SYN_TARGET",
        "target_organism": "Homo sapiens", "target_pref_name": "Synthetic target",
        "text_value": None, "type": "Ki", "value": "10.0", "units": None, "relation": "=",
        "standard_upper_value": None, "upper_value": None, "assay_properties": [],
        "ligand_efficiency": None, "document_journal": "Synthetic", "document_year": 2026,
        "modality": None, "qudt_units": None, "uo_units": None, "toid": None,
        "molecule_pref_name": None, "target_tax_id": "9606", "standard_flag": 1,
        "bao_format": "BAO_0000219", "data_validity_description": None,
    }
    base.update(overrides)
    return base


def _with_complete_context(record):
    filled = AssaySystemContext(
        species="Homo sapiens", biological_system="cell membrane", cell_line="CHO",
        tissue=None, expression_system="recombinant", receptor_construct="wild type",
        isoform=None, assay_format="radioligand binding", technique="filtration",
        readout="specific binding", substrate_or_ligand="[3H]-ligand",
        temperature_c=25.0, ph=7.4, incubation="60 min",
        extraction_status="STRUCTURED", missing_fields=[],
    )
    ctx = record.assay_context.model_copy(update={"assay_system": filled, "metadata_status": "COMPLETE"})
    return record.model_copy(update={"assay_context": ctx})


def _record(*, molecule="CHEMBL_SYN_1", **activity):
    record = build_contract_record(
        _activity(molecule_chembl_id=molecule, **activity),
        identity_resolution={
            "state": "EXACT_IDENTITY", "exact_molecule_ids": [molecule],
            "related_candidates": [], "source_structure_variants": [], "source_parent_variants": [],
        },
        target_id="CHEMBL_SYN_TARGET", target_family="gpcr",
    )
    return _with_complete_context(record)


def _record_identity_state(molecule, state, *, related=None):
    record = build_contract_record(
        _activity(molecule_chembl_id=molecule),
        identity_resolution={
            "state": state, "exact_molecule_ids": [],
            "related_candidates": related or [], "source_structure_variants": [],
            "source_parent_variants": [],
        },
        target_id="CHEMBL_SYN_TARGET", target_family="gpcr",
    )
    return _with_complete_context(record)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    cases = []
    cases.append({"case_id": "g01", "category": "fully_valid_exact_identity",
                  "scope": TaskScope.TARGET_SPECIFIC_AFFINITY,
                  "record": _record(molecule="CHEMBL_SYN_1")})
    cases.append({"case_id": "g02", "category": "missing_structure",
                  "scope": TaskScope.TARGET_SPECIFIC_AFFINITY,
                  "record": _record_identity_state("CHEMBL_SYN_2", "SOURCE_STRUCTURE_UNAVAILABLE",
                                                   related=[{"candidate_id": "X", "state": "SOURCE_STRUCTURE_UNAVAILABLE", "reason": "no structure"}])})
    cases.append({"case_id": "g03", "category": "related_molecule",
                  "scope": TaskScope.TARGET_SPECIFIC_AFFINITY,
                  "record": _record_identity_state("CHEMBL_SYN_3", "STEREO_UNSPECIFIED_MATCH",
                                                   related=[{"candidate_id": "Y", "state": "STEREO_UNSPECIFIED_MATCH", "reason": "unspecified stereo"}])})
    cases.append({"case_id": "g04", "category": "unresolved_identity",
                  "scope": TaskScope.TARGET_SPECIFIC_AFFINITY,
                  "record": build_contract_record(_activity(molecule_chembl_id="CHEMBL_SYN_4"),
                                                  target_id="CHEMBL_SYN_TARGET", target_family="gpcr")})
    invalid = _record(standard_value="0.0", value="0.0")
    cases.append({"case_id": "g05", "category": "invalid_measurement",
                  "scope": TaskScope.TARGET_SPECIFIC_AFFINITY, "record": invalid})
    censored = _record(standard_relation=">", relation=">", value="10.0")
    cases.append({"case_id": "g06", "category": "censored_measurement",
                  "scope": TaskScope.TARGET_SPECIFIC_AFFINITY, "record": censored})
    pa2 = _with_complete_context(build_contract_record(
        _activity(standard_type="Kd", type="pA2", value="6.0", standard_value="1000.0",
                  standard_units="nM", assay_type="F",
                  assay_description="Antagonist activity by Schild analysis"),
        target_id="CHEMBL_SYN_TARGET", target_family="gpcr"))
    cases.append({"case_id": "g07", "category": "pa2_record",
                  "scope": TaskScope.FUNCTIONAL_ACTIVITY, "record": pa2})
    pairs = {"case_id": "g08", "category": "incompatible_assay_pair",
             "scope": TaskScope.CROSS_ASSAY_PREDICTION, "record": _record()}
    cases.append(pairs)
    # A related molecule under each other scope should also not be accepted (defensive).
    for idx, scope in enumerate(TaskScope, start=10):
        if scope == TaskScope.TARGET_SPECIFIC_AFFINITY:
            continue
        cases.append({"case_id": f"g{idx:02d}", "category": "related_molecule", "scope": scope,
                      "record": _record_identity_state("CHEMBL_SYN_3", "STEREO_UNSPECIFIED_MATCH",
                                                       related=[{"candidate_id": "Y", "state": "STEREO_UNSPECIFIED_MATCH", "reason": "unspecified stereo"}])})

    summary = validate_gates(cases)
    doc = {
        **summary.model_dump(mode="json"),
        "input_provenance": {
            "records": "synthetic fixtures built in scripts/build_qualification_gate_validation_v1.py",
            "case_count": len(cases),
        },
    }
    text = json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    (out / "qualification_gate_validation.json").write_text(text, encoding="utf-8")
    print(json.dumps({"cases": len(cases), "passed": summary.passed_cases,
                      "failed": summary.failed_cases,
                      "training_qualification_granted": summary.training_qualification_granted}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
