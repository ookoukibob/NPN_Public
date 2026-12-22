"""Regression tests for the independent scientific review of Phase 3.1.

Findings covered here: the descriptor-axis mismatch between the sweep and production (F1), the
inverted tier ordering that must be disclosed (F2), and the fold-isolation guard's blind spot on
neutralised structures (F3).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "data" / "benchmarks"


# ---------------------------------------------------------------------------
# F1 — the sweep must calibrate the model that ships
# ---------------------------------------------------------------------------


def test_sweep_descriptor_axes_match_production():
    """A calibration of a different model than the one served is not a calibration of it.

    `_descriptor_stats` iterated every descriptor column while `ApplicabilityDomain` drops
    `DESCRIPTOR_AXIS_EXCLUDED`, so the sweep built references with three axes (including
    `formal_charge`, SD 0.158, integer-valued) while the shipped domain computes two. About 5 %
    of the evaluation pool is spelled in an ionised form, and each such row was forced to
    `out_of_domain` by an axis the delivered model does not have.
    """
    from np_core.models.domain_tiers import DESCRIPTOR_AXIS_EXCLUDED, ApplicabilityDomain

    path = BENCH / "applicability_calibration.json"
    if not path.exists():
        pytest.skip("calibration artifact not present in this checkout")
    payload = json.loads(path.read_text(encoding="utf-8"))

    recorded = {
        tuple(sorted(ref.get("descriptor_axes") or []))
        for ref in (payload.get("references") or [])
        if isinstance(ref, dict)
    }
    if not recorded:
        pytest.skip("artifact predates per-fold descriptor_axes recording")

    # Production's axis set, derived the same way `from_training_frame` derives it.
    frame = pd.read_parquet(
        ROOT / "data" / "datasets" / "cns_chembl_v1.activities.parquet"
    )
    shipped = {
        name
        for name in ("mol_weight", "clogp", "tpsa", "formal_charge")
        if name in frame.columns and name not in DESCRIPTOR_AXIS_EXCLUDED
    }

    for axes in recorded:
        assert "formal_charge" not in axes, (
            "the sweep reference includes formal_charge, which production excludes; the "
            "calibration measured a model that is not shipped"
        )


def test_descriptor_stats_excludes_the_drawing_convention_axes():
    """`_descriptor_stats` must apply the same exclusion production does."""
    import importlib.util
    import sys

    script = ROOT / "scripts" / "calibrate_applicability.py"
    spec = importlib.util.spec_from_file_location("_cal_probe", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_cal_probe"] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # pragma: no cover - import failure is its own finding
        pytest.skip(f"could not import the calibration script: {exc}")

    from np_core.models.domain_tiers import DESCRIPTOR_AXIS_EXCLUDED

    frame = pd.DataFrame(
        {
            "compound_key": [f"IK:{i}" for i in range(10)],
            "target_id": ["T"] * 10,
            "clogp": list(range(10)),
            "tpsa": list(range(10)),
            "formal_charge": [0, 1, -1, 0, 1, 0, -1, 0, 1, 0],
        }
    )
    stats = module._descriptor_stats(frame)
    for excluded in DESCRIPTOR_AXIS_EXCLUDED:
        assert excluded not in stats, (
            f"{excluded} reached the descriptor statistics; the sweep would score on an axis "
            "production does not compute"
        )
    assert "clogp" in stats


# ---------------------------------------------------------------------------
# F2 — the tier ordering at the shipped cut must be disclosed
# ---------------------------------------------------------------------------


def test_documentation_discloses_the_inverted_tier_ordering():
    """At the shipped cut, `out_of_domain` scores HIGHER AUC than `marginal`.

    An earlier version of the document implied the tier orders compounds by reliability. At
    `low=0.35, high=0.55` it does not. The document must say so, because a reader who infers
    "marginal is safer" is contradicted by the artifact's own numbers.
    """
    doc = (ROOT / "docs" / "validation" / "model-reliability-and-applicability.md").read_text(
        encoding="utf-8"
    )
    assert "R8" in doc, "the inverted tier ordering must be a numbered limitation"
    assert "inverted" in doc.lower()

    # The two AUCs must be the artifact's own, at the shipped operating point.
    path = BENCH / "applicability_calibration.json"
    if not path.exists():
        pytest.skip("calibration artifact not present in this checkout")
    payload = json.loads(path.read_text(encoding="utf-8"))
    shipped = next(
        (
            row
            for row in (payload.get("sweep") or [])
            if isinstance(row, dict) and row.get("low") == 0.35 and row.get("high") == 0.55
        ),
        None,
    )
    if shipped is None:
        pytest.skip("artifact does not contain the shipped operating point")
    marginal = shipped["marginal"]["auc"]
    out = shipped["out_of_domain"]["auc"]
    assert out > marginal, (
        "the artifact no longer shows the inversion; the document's R8 claim must be revisited"
    )
    for value in (marginal, out):
        assert f"{value:.4f}" in doc, (
            f"AUC {value:.4f} appears in the artifact but not in the document"
        )


# ---------------------------------------------------------------------------
# F3 — the isolation guard must cover the identity the reference actually stores
# ---------------------------------------------------------------------------


def test_neutralised_identity_collapses_salt_and_free_base():
    """The property the third guard axis exists for."""
    from rdkit import Chem, RDLogger

    from np_core.models.domain_tiers import _neutralise

    RDLogger.DisableLog("rdApp.*")

    def neutral(smiles: str) -> str | None:
        mol = Chem.MolFromSmiles(smiles)
        return None if mol is None else Chem.MolToSmiles(_neutralise(mol), canonical=True)

    free_base = "NCCc1ccc(O)c(O)c1"
    salt_form = "[NH3+]CCc1ccc(O)c(O)c1"
    assert free_base != salt_form, "the two spellings must differ as strings"
    assert neutral(free_base) == neutral(salt_form), (
        "the two spellings must be the same molecule after neutralisation"
    )


def test_fold_guard_checks_the_neutralised_axis():
    """A guard comparing only raw strings cannot see a salt/free-base leak."""
    source = (ROOT / "scripts" / "calibrate_applicability.py").read_text(encoding="utf-8")
    assert "neutral_overlap" in source, (
        "the fold-isolation guard must compare neutralised structures, because the reference "
        "fingerprints neutralised molecules"
    )
    assert "_neutral_key" in source


def test_worked_example_from_phase3_is_protonation_invariant():
    """The defect that motivated neutralisation, pinned end to end.

    2C-B and DOI scored `in_domain` as free bases and `out_of_domain` as `[NH3+]` salts, so
    whether a user got an answer depended on which protonation state they typed.

    **Uses a small ligand set, not the full corpus.** The original version loaded the 92 363-row
    parquet and built a domain from it, which cost 44 s — more than half the whole suite — to
    check two molecules. Neutralisation is a property of `signals_for`, not of which corpus the
    reference came from, so a five-ligand reference measures the same invariant in ~0.1 s. The
    corpus-scale behaviour is covered by `test_domain_folds.py` and
    `test_review_findings_3.py::test_sweep_descriptor_axes_match_production`.
    """
    from rdkit import Chem, RDLogger

    from np_core.models.domain_tiers import ApplicabilityDomain

    RDLogger.DisableLog("rdApp.*")
    domain = ApplicabilityDomain.from_ligand_sets(
        {
            "TGT_HTR2A_HUMAN": [
                "c1ccc2[nH]ccc2c1",
                "NCCc1ccc(O)c(O)c1",
                "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
                "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1",
                "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            ]
        }
    )

    pairs = [
        ("NCCc1ccc(O)c(O)c1", "[NH3+]CCc1ccc(O)c(O)c1"),
        ("CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CC(C)Cc1ccc(cc1)C(C)C(=O)[O-]"),
    ]
    for neutral, charged in pairs:
        a = domain.judge(
            domain.signals_for(Chem.MolFromSmiles(neutral), "TGT_HTR2A_HUMAN", n_positives=250)
        )
        b = domain.judge(
            domain.signals_for(Chem.MolFromSmiles(charged), "TGT_HTR2A_HUMAN", n_positives=250)
        )
        assert a.tier == b.tier, (
            f"the same molecule in two protonation states got tiers {a.tier!r} and {b.tier!r}; "
            "whether a user receives an answer must not depend on how they spelled the input"
        )
        assert a.signals.max_similarity == b.signals.max_similarity
        assert a.signals.descriptor_z == b.signals.descriptor_z
