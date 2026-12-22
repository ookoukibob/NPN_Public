"""Fold isolation for the applicability-domain calibration (Phase 3.1, agent A).

The defect these tests pin
--------------------------
`scripts/calibrate_applicability.py` refit the classifier per scaffold fold but built the
applicability reference **once from the full training frame**::

    reference = frame[frame["target_id"].isin(eval_targets)]
    domain = ApplicabilityDomain.from_training_frame(reference)

so "max Tanimoto to a training ligand" for a held-out compound was computed against a set
that contained that compound and its scaffold-mates. Measured on the real dataset, 44 % of
held-out (target, compound) pairs were stored in the reference they were scored against and
came back at `max_similarity == 1.0000`; under a fold-isolated reference the same pairs
average 0.64.

These tests cover two things:

1. the guard **raises** when a held-out identity is present in the reference — on
   `compound_key` identity, on canonical-SMILES identity, and when the leak is injected
   deliberately after a clean build;
2. each fold's reference is built from that fold's training compounds only, and the
   reference fingerprint actually changes between folds and actually moves when one compound
   is added.

The tests use a small synthetic frame so they run in seconds and do not depend on the
gitignored dataset. The real-data evidence is in `data/benchmarks/applicability_calibration.json`
and in the per-fold `FOLD ISOLATION: PASS` lines the script prints.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from np_core.chem.descriptors import compute_descriptors
from np_core.models.domain_tiers import TIER_IN, TIER_MARGINAL, TIER_OUT, ApplicabilityDomain

ROOT = Path(__file__).resolve().parents[3]


def _load_calibrator():
    """Import `scripts/calibrate_applicability.py` as a module.

    `scripts/` is not a package and is not on `sys.path`; importing by path keeps the test
    honest about what the script actually contains rather than duplicating its logic.
    """
    path = ROOT / "scripts" / "calibrate_applicability.py"
    if not path.exists():
        pytest.skip(f"calibrator not present at {path}")
    spec = importlib.util.spec_from_file_location("calibrate_applicability", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


cal = _load_calibrator()

#: Two targets, four compounds per target, two folds. Every compound is a real, parseable
#: molecule with a distinct Murcko scaffold so the fold split is meaningful.
_SMILES = {
    "A1": "c1ccccc1CCN",           # benzene scaffold
    "A2": "c1ccc2ccccc2c1CCN",     # naphthalene scaffold
    "A3": "c1ccncc1CCN",           # pyridine scaffold
    "A4": "c1ccc2[nH]ccc2c1CCN",   # indole scaffold
    "B1": "c1ccc(cc1)C(=O)N",      # benzene scaffold
    "B2": "c1ccc2ccccc2c1C(=O)N",  # naphthalene scaffold
    "B3": "c1ccncc1C(=O)N",        # pyridine scaffold
    "B4": "c1ccc2[nH]ccc2c1C(=O)N",# indole scaffold
}


def _frame(fold_of: dict[str, int] | None = None) -> pd.DataFrame:
    """A tiny activity frame with the columns the calibrator reads.

    Folds are assigned **by Murcko scaffold**, exactly as the calibrator assigns them, so the
    fixture reproduces the property that matters: a held-out compound shares no scaffold with
    any training compound. Two targets, four compounds each, so each fold still contains rows
    from both targets.
    """
    from rdkit import Chem

    from np_core.chem.scaffold import murcko_scaffold

    if fold_of is None:
        scaffold_of = {
            key: str(murcko_scaffold(Chem.MolFromSmiles(smiles)) or "")
            for key, smiles in _SMILES.items()
        }
        order = {sc: i for i, sc in enumerate(sorted(set(scaffold_of.values())))}
        fold_of = {key: order[sc] % 2 for key, sc in scaffold_of.items()}

    rows = []
    for key, smiles in _SMILES.items():
        desc = compute_descriptors(Chem.MolFromSmiles(smiles))
        target = "TGT_1" if key.startswith("A") else "TGT_2"
        rows.append(
            {
                "compound_key": f"IK:{key}",
                "target_id": target,
                "canonical_smiles": smiles,
                "fold": fold_of[key],
                "mol_weight": desc["mw"],
                "clogp": desc["clogp"],
                "tpsa": desc["tpsa"],
                **desc,
            }
        )
    return pd.DataFrame(rows)


def _train_test(frame: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return frame[frame["fold"] != fold], frame[frame["fold"] == fold]


# ---------------------------------------------------------------------------
# 1. The reference is built from training compounds only
# ---------------------------------------------------------------------------


def test_reference_excludes_the_held_out_fold():
    frame = _frame()
    train, held = _train_test(frame, fold=0)
    ref = cal.build_fold_reference(train, fold=0)

    held_keys = set(held["compound_key"].astype(str))
    held_smiles = set(held["canonical_smiles"].astype(str))

    assert held_keys.isdisjoint(ref.compound_keys)
    assert held_smiles.isdisjoint(ref.smiles)
    # And it is not empty: a reference that excludes everything would pass trivially.
    assert ref.compound_keys == set(train["compound_key"].astype(str))
    assert ref.smiles


def test_guard_passes_on_a_clean_fold():
    frame = _frame()
    train, held = _train_test(frame, fold=0)
    ref = cal.build_fold_reference(train, fold=0)
    report = cal.assert_fold_isolation(held, ref)
    assert report["status"] == "PASS"
    assert report["key_overlap"] == 0
    assert report["smiles_overlap"] == 0
    assert report["reference_fingerprint"] == ref.reference_fingerprint


# ---------------------------------------------------------------------------
# 2. The guard RAISES — the negative tests
# ---------------------------------------------------------------------------


def test_guard_raises_when_a_held_out_compound_key_is_in_the_reference():
    """The exact defect: the reference was built from the full frame, so held-out keys leak."""
    frame = _frame()
    _, held = _train_test(frame, fold=0)
    leaked = cal.build_fold_reference(frame, fold=0)  # full frame — the old behaviour

    with pytest.raises(cal.FoldIsolationError) as excinfo:
        cal.assert_fold_isolation(held, leaked)

    message = str(excinfo.value)
    assert "REFERENCE LEAK" in message
    assert "fold 0" in message
    assert "compound_key" in message
    # It must be an AssertionError so a bare `assert`-style caller also catches it.
    assert isinstance(excinfo.value, AssertionError)


def test_guard_raises_when_a_held_out_smiles_is_in_the_reference():
    """SMILES identity is checked independently of compound_key identity."""
    frame = _frame()
    _, held = _train_test(frame, fold=0)

    # Rename every key so the key check cannot fire, but keep the SMILES: a key-blind
    # reference that stores the same molecule must still be caught.
    disguised = frame.copy()
    disguised["compound_key"] = [f"IK:OTHER-{i}" for i in range(len(disguised))]
    leaked = cal.build_fold_reference(disguised, fold=0)

    held_disguised = held.copy()
    held_disguised["compound_key"] = [f"IK:HELD-{i}" for i in range(len(held_disguised))]

    with pytest.raises(cal.FoldIsolationError) as excinfo:
        cal.assert_fold_isolation(held_disguised, leaked)

    message = str(excinfo.value)
    assert "canonical SMILES" in message
    assert "compound_key" not in message.split("canonical SMILES")[0].split(";")[-1]


def test_guard_raises_on_a_deliberately_injected_held_out_compound():
    """Build clean, then inject one held-out compound and prove the guard fires.

    This is the requirement stated as an injection: take a reference that passes, add a
    single held-out molecule to its ligand set, rebuild the identity sets the same way the
    builder does, and confirm the guard rejects it.
    """
    frame = _frame()
    train, held = _train_test(frame, fold=0)

    clean = cal.build_fold_reference(train, fold=0)
    cal.assert_fold_isolation(held, clean)  # passes before injection

    victim = held.iloc[0]
    injected_frame = pd.concat(
        [
            train,
            pd.DataFrame(
                [
                    {
                        **{c: victim[c] for c in ("target_id", "compound_key", "canonical_smiles")},
                        "fold": 0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    contaminated = cal.build_fold_reference(injected_frame, fold=0)

    assert victim["compound_key"] in contaminated.compound_keys
    assert victim["canonical_smiles"] in contaminated.smiles
    assert contaminated.reference_fingerprint != clean.reference_fingerprint

    with pytest.raises(cal.FoldIsolationError) as excinfo:
        cal.assert_fold_isolation(held, contaminated)
    assert "REFERENCE LEAK" in str(excinfo.value)


def test_guard_raises_when_identity_columns_are_missing():
    """An unverifiable reference must be rejected, not silently accepted."""
    frame = _frame()
    train, held = _train_test(frame, fold=0)
    ref = cal.build_fold_reference(train, fold=0)

    with pytest.raises(cal.FoldIsolationError):
        cal.assert_fold_isolation(held.drop(columns=["compound_key"]), ref)

    with pytest.raises(cal.FoldIsolationError):
        cal.assert_fold_isolation(held.drop(columns=["canonical_smiles"]), ref)


def test_guard_accepts_an_empty_held_out_set():
    frame = _frame()
    train, _ = _train_test(frame, fold=0)
    ref = cal.build_fold_reference(train, fold=0)
    report = cal.assert_fold_isolation(frame.iloc[0:0], ref)
    assert report["n_held_out_pairs"] == 0


# ---------------------------------------------------------------------------
# 3. The fingerprint identifies the reference
# ---------------------------------------------------------------------------


def test_reference_fingerprint_differs_between_folds():
    """A reader must be able to prove which reference produced which signal."""
    frame = _frame()
    train0, _ = _train_test(frame, fold=0)
    train1, _ = _train_test(frame, fold=1)

    ref0 = cal.build_fold_reference(train0, fold=0)
    ref1 = cal.build_fold_reference(train1, fold=1)

    assert ref0.reference_fingerprint != ref1.reference_fingerprint
    assert ref0.fold == 0 and ref1.fold == 1


def test_reference_fingerprint_is_stable_across_rebuilds():
    frame = _frame()
    train, _ = _train_test(frame, fold=0)
    a = cal.build_fold_reference(train, fold=0)
    b = cal.build_fold_reference(train.sample(frac=1.0, random_state=7), fold=0)
    # Row order must not change the fingerprint: it hashes contents, not layout.
    assert a.reference_fingerprint == b.reference_fingerprint


def test_reference_fingerprint_changes_when_one_compound_is_added():
    frame = _frame()
    train, held = _train_test(frame, fold=0)
    base = cal.build_fold_reference(train, fold=0)

    extra = pd.concat([train, held.iloc[[0]]], ignore_index=True)
    grown = cal.build_fold_reference(extra, fold=0)
    assert grown.reference_fingerprint != base.reference_fingerprint


# ---------------------------------------------------------------------------
# 4. Signals are computed against the fold's own reference
# ---------------------------------------------------------------------------


def test_signals_use_the_fold_reference_not_the_full_frame():
    """The number that matters: a held-out compound must not score 1.0 against its reference.

    Under the old full-frame reference every held-out pair with a stored ligand scored exactly
    1.0. Against the fold-isolated reference it cannot, because the molecule is not there.
    """
    from rdkit import Chem

    frame = _frame()
    train, held = _train_test(frame, fold=0)

    isolated = cal.build_fold_reference(train, fold=0)
    leaked = cal.build_fold_reference(frame, fold=0)

    row = held.iloc[0]
    mol = Chem.MolFromSmiles(row["canonical_smiles"])
    target = row["target_id"]

    sig_leaked = leaked.domain.signals_for(mol, target)
    sig_isolated = isolated.domain.signals_for(mol, target)

    assert sig_leaked.max_similarity == pytest.approx(1.0)
    assert sig_isolated.max_similarity is None or sig_isolated.max_similarity < 1.0


def test_compute_signals_refuses_a_leaked_reference():
    """`compute_signals` is the gate: it must raise before scoring a contaminated fold."""
    frame = _frame()
    pairs = frame[["target_id", "compound_key", "canonical_smiles", "fold"]].copy()
    pairs["label"] = 1
    pairs["score"] = 0.5
    pairs["n_train_positives"] = 10

    leaked = {0: cal.build_fold_reference(frame, fold=0),
              1: cal.build_fold_reference(frame, fold=1)}
    with pytest.raises(cal.FoldIsolationError):
        cal.compute_signals(pairs, leaked)


def test_compute_signals_records_fold_and_fingerprint_per_row():
    frame = _frame()
    pairs = frame[["target_id", "compound_key", "canonical_smiles", "fold"]].copy()
    pairs["label"] = 1
    pairs["score"] = 0.5
    pairs["n_train_positives"] = 10

    refs = {
        fold: cal.build_fold_reference(_train_test(frame, fold)[0], fold=fold)
        for fold in (0, 1)
    }
    out = cal.compute_signals(pairs, refs)

    assert set(out["fold"].unique()) == {0, 1}
    for fold, ref in refs.items():
        got = set(out.loc[out["fold"] == fold, "reference_fingerprint"].unique())
        assert got == {ref.reference_fingerprint}


# ---------------------------------------------------------------------------
# 5. The output can never claim validation
# ---------------------------------------------------------------------------


def test_validation_status_constants_exclude_validated():
    """`validated` must not be reachable from this script."""
    assert cal.VALIDATION_STATUS_UNVALIDATED == "unvalidated"
    assert cal.VALIDATION_STATUS_PROVISIONAL == "provisional"
    assert "validated" not in {
        cal.VALIDATION_STATUS_UNVALIDATED,
        cal.VALIDATION_STATUS_PROVISIONAL,
    } - {"unvalidated", "provisional"}


def test_make_thresholds_never_marks_a_swept_threshold_validated():
    """Whatever shape `DomainThresholds` has, a swept threshold is never `validated`.

    Phase 3.1 §1 adds `validation_status` to the dataclass; this asserts the script sets it to
    `unvalidated` once the field exists, and stays constructible before it does.
    """
    import dataclasses

    th = cal.make_thresholds(max_similarity_low=0.3, max_similarity_high=0.55, source="probe")
    assert th.max_similarity_low == 0.3
    assert th.max_similarity_high == 0.55
    fields = {f.name for f in dataclasses.fields(th)}
    if "validation_status" in fields:
        assert th.validation_status == cal.VALIDATION_STATUS_UNVALIDATED
        assert th.validation_status != "validated"


def test_sweep_is_not_inert():
    """Both candidate cutoffs must move the strata, or the sweep calibrates nothing.

    `judge` uses `high` as the in-domain gate and `low` as the marginal/out gate, so each knob
    is exercised separately: raising `high` moves rows out of in-domain, raising `low` moves
    rows from marginal to out. A sweep that could not vary its parameter was the exact defect
    `ApplicabilityDomain.judge(thresholds=...)` was added to fix.
    """
    bands = [0.90] * 60 + [0.30] * 80 + [0.05] * 60
    n = len(bands)
    labels = [1, 0] * (n // 2)
    signals = pd.DataFrame(
        {
            "fold": 0,
            "target_id": "TGT_1",
            "compound_key": [f"IK:{i}" for i in range(n)],
            "canonical_smiles": "CCO",
            "label": labels,
            "score": [0.9 if lab else 0.1 for lab in labels],
            "reference_fingerprint": "fp",
            "max_similarity": bands,
            "mean_similarity_topk": bands,
            "scaffold_novel": False,
            "descriptor_z": 0.5,
            "descriptor_axis": "clogp",
            "n_ligands_compared": 100,
            "unparseable": False,
        }
    )

    # -- `high` gates in-domain: lower it and the 0.30 band joins the in-domain stratum.
    loose = cal.sweep(signals, low_grid=[0.10], high_grid=[0.20])[0]
    strict = cal.sweep(signals, low_grid=[0.10], high_grid=[0.60])[0]
    assert loose[TIER_IN]["n"] == 140   # 0.90 + 0.30 bands
    assert strict[TIER_IN]["n"] == 60   # 0.90 band only
    assert loose[TIER_IN]["n"] != strict[TIER_IN]["n"]

    # -- `low` gates marginal vs out: raise it and the 0.30 band leaves marginal.
    low_permissive = cal.sweep(signals, low_grid=[0.10], high_grid=[0.60])[0]
    low_strict = cal.sweep(signals, low_grid=[0.50], high_grid=[0.60])[0]
    assert low_permissive[TIER_MARGINAL]["n"] == 80
    assert low_permissive[TIER_OUT]["n"] == 60
    assert low_strict[TIER_MARGINAL]["n"] == 0
    assert low_strict[TIER_OUT]["n"] == 140
    assert low_permissive[TIER_OUT]["n"] != low_strict[TIER_OUT]["n"]


def test_sweep_never_produces_an_in_domain_stratum_without_scaffold_agreement():
    """`scaffold_novel=True` caps the tier at marginal no matter how similar the ligand is."""
    signals = pd.DataFrame(
        {
            "fold": 0,
            "target_id": "TGT_1",
            "compound_key": ["IK:1"],
            "canonical_smiles": "CCO",
            "label": 1,
            "score": 0.9,
            "reference_fingerprint": "fp",
            "max_similarity": 0.99,
            "mean_similarity_topk": 0.99,
            "scaffold_novel": True,
            "descriptor_z": 0.1,
            "descriptor_axis": "clogp",
            "n_ligands_compared": 100,
            "unparseable": False,
        }
    )
    results = cal.sweep(signals, low_grid=[0.1], high_grid=[0.5])
    assert results[0][TIER_IN]["n"] == 0
    assert results[0][TIER_MARGINAL]["n"] == 1


def test_scaffold_disjoint_folds_make_in_domain_unreachable():
    """Why the sweep cannot validate anything: `scaffold_novel` is true by construction.

    The fold split is by Murcko scaffold, so a held-out compound's scaffold is absent from
    every training compound's scaffold set. `scaffold_novel_is_out` then caps the tier at
    `marginal`, and no candidate threshold can produce an in-domain stratum.
    """
    from rdkit import Chem

    frame = _frame()
    train, held = _train_test(frame, fold=0)
    ref = cal.build_fold_reference(train, fold=0)

    signals = []
    for _, row in held.iterrows():
        mol = Chem.MolFromSmiles(row["canonical_smiles"])
        signals.append(ref.domain.signals_for(mol, row["target_id"], n_positives=100))

    assert signals
    assert all(s.scaffold_novel is True for s in signals)

    tiers = [
        ref.domain.judge(s, thresholds=cal.DomainThresholds(0.0, 0.01, 3.0, 2.0, 50)).tier
        for s in signals
    ]
    assert TIER_IN not in tiers
    assert all(t == TIER_MARGINAL for t in tiers)
