"""Structure-level leakage audit — the identities a scaffold check cannot see.

`np_core.bench.splits.audit_split` checks Bemis–Murcko scaffolds. That catches "same ring
system in train and test" but is blind to four cheap ways the *same molecule* appears on
both sides under a different string:

  1. **salt / fragment form** — `...c1ccccc1` vs `...[Cl-].c1ccccc1`
  2. **stereochemistry** — enantiomers share an InChIKey skeleton (first block)
  3. **tautomers** — the same compound written as two protonation states
  4. **exact duplicates** — the same InChIKey twice, which a scaffold split can split

This module computes, for any train/test partition, the number of distinct chemical
entities that appear on both sides under each of those identities, and reports them as
findings with severity. It is deliberately independent of the splitting code: it takes a
dataframe and index arrays, so it can audit *any* split, including one produced elsewhere.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

#: An identity that is stricter than a scaffold and weaker than an exact InChIKey.
IDENTITY_LEVELS = ("exact_inchikey", "skeleton_key", "desalted_smiles", "tautomer")


@dataclass
class IdentityLeak:
    """One chemical entity present on both sides of a split, under some identity."""

    identity: str
    n_train_rows: int
    n_test_rows: int
    examples: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity,
            "n_train_rows": self.n_train_rows,
            "n_test_rows": self.n_test_rows,
            "n_test_rows_affected": self.n_test_rows,
            "examples": self.examples[:10],
        }


@dataclass
class StructureAudit:
    split_kind: str
    n_train: int
    n_test: int
    leaks: dict[str, list[IdentityLeak]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def worst(self) -> str | None:
        """The most severe identity with any leak, or None."""
        for level in IDENTITY_LEVELS:
            if self.leaks.get(level):
                return level
        return None

    def total_test_rows_affected(self) -> int:
        """Test rows whose exact compound is present in train under any identity."""
        seen: set[int] = set()
        for rows in self.leaks.values():
            for leak in rows:
                seen.update(leak.__dict__.get("_test_row_ids", []))
        return len(seen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_kind": self.split_kind,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "worst_identity_leaked": self.worst,
            "leaks": {k: [x.to_dict() for x in v] for k, v in self.leaks.items()},
            "notes": self.notes,
        }


def _identity_maps(smiles: list[str]) -> dict[str, list[str]]:
    """Compute each identity string for every SMILES, in one pass.

    Every level is derived through RDKit rather than by string manipulation, so a
    "desalted" form really is the parent structure and a "tautomer" really is the
    canonical tautomer — not a lookup trick that happens to match the same string.

    **The desalted level also neutralises.** Stripping the counterion alone leaves
    ``CC(=O)[O-]`` for sodium acetate and ``CC(=O)O`` for acetic acid, so a salt and its
    free acid — the exact pair this level exists to catch — do not match. Measured on the
    PDSP external set, the level removed **0** rows for that reason. Uncharging after
    fragment selection makes both sides converge on the same parent.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")

    chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    uncharger = rdMolStandardize.Uncharger()
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetMaxTautomers(32)
    enumerator.SetMaxTransforms(128)

    cache: dict[str, dict[str, str]] = {}
    out: dict[str, list[str]] = {level: [] for level in IDENTITY_LEVELS}

    for smi in smiles:
        cached = cache.get(smi)
        if cached is None:
            cached = {"exact_inchikey": smi, "skeleton_key": smi,
                      "desalted_smiles": smi, "tautomer": smi}
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                try:
                    key = Chem.MolToInchiKey(mol)
                except Exception:
                    key = ""
                if key:
                    cached["exact_inchikey"] = key
                    cached["skeleton_key"] = key.split("-")[0]
                try:
                    parent = chooser.choose(mol)
                    neutral = uncharger.uncharge(parent)
                    cached["desalted_smiles"] = Chem.MolToSmiles(neutral, canonical=True)
                except Exception:
                    pass
                try:
                    taut = enumerator.Canonicalize(mol)
                    cached["tautomer"] = Chem.MolToSmiles(taut, canonical=True)
                except Exception:
                    pass
            cache[smi] = cached
        for level in IDENTITY_LEVELS:
            out[level].append(cached[level])
    return out


def audit_structures(
    df: pd.DataFrame,
    *,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    split_kind: str,
    smiles_column: str = "canonical_smiles",
    max_examples: int = 10,
) -> StructureAudit:
    """Count chemical entities present on both sides, per identity level."""
    smiles = df[smiles_column].astype(str).tolist()
    maps = _identity_maps(smiles)

    audit = StructureAudit(
        split_kind=split_kind,
        n_train=int(len(train_idx)),
        n_test=int(len(test_idx)),
    )

    for level in IDENTITY_LEVELS:
        values = maps[level]
        train_counts: dict[str, int] = defaultdict(int)
        train_rows: dict[str, list[int]] = defaultdict(list)
        for i in train_idx:
            train_counts[values[i]] += 1
            train_rows[values[i]].append(int(i))

        test_counts: dict[str, int] = defaultdict(int)
        test_rows: dict[str, list[int]] = defaultdict(list)
        for i in test_idx:
            test_counts[values[i]] += 1
            test_rows[values[i]].append(int(i))

        shared = set(train_counts) & set(test_counts)
        leaks: list[IdentityLeak] = []
        for identity in sorted(shared, key=lambda k: -test_counts[k]):
            leak = IdentityLeak(
                identity=identity,
                n_train_rows=train_counts[identity],
                n_test_rows=test_counts[identity],
                examples=[str(identity)],
            )
            # kept off the serialised payload; used for the affected-row count
            leak.__dict__["_test_row_ids"] = test_rows[identity]
            leaks.append(leak)
        if leaks:
            audit.leaks[level] = leaks[:max_examples]

    if audit.leaks.get("exact_inchikey"):
        audit.notes.append(
            f"{sum(x.n_test_rows for x in audit.leaks['exact_inchikey'])} test row(s) share an "
            "exact InChIKey with a training row: the same molecule is on both sides. These "
            "are not a generalisation test."
        )
    if audit.leaks.get("skeleton_key") and not audit.leaks.get("exact_inchikey"):
        audit.notes.append(
            "stereoisomers (shared InChIKey skeleton, different full key) appear on both "
            "sides: enantiomer-specific claims cannot be supported by this split"
        )
    if audit.leaks.get("desalted_smiles"):
        audit.notes.append("salt/fragment variants of one parent appear on both sides")
    if audit.leaks.get("tautomer"):
        audit.notes.append("tautomeric forms of one compound appear on both sides")
    return audit


# ---------------------------------------------------------------------------
# Publication-level and target-level leakage
# ---------------------------------------------------------------------------


@dataclass
class PublicationLeak:
    replication_group: str
    n_train_rows: int
    n_test_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "replication_group": self.replication_group,
            "n_train_rows": self.n_train_rows,
            "n_test_rows": self.n_test_rows,
        }


@dataclass
class TargetLeak:
    target_id: str
    family: str
    n_train_rows: int
    n_test_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "family": self.family,
            "n_train_rows": self.n_train_rows,
            "n_test_rows": self.n_test_rows,
        }


def audit_publications(
    df: pd.DataFrame, *, train_idx: np.ndarray, test_idx: np.ndarray
) -> list[PublicationLeak]:
    """Publications contributing measurements to both sides.

    These rows are genuinely separate measurements, but they are not independent evidence:
    a model that has seen a paper's SAR series can score its siblings. Reported as a
    warning, not a fatal — the values are real.
    """
    if "replication_group" not in df.columns:
        return []
    groups = df["replication_group"].astype(object)
    train_counts: dict[str, int] = defaultdict(int)
    for i in train_idx:
        g = groups.iloc[i]
        if isinstance(g, str) and g:
            train_counts[g] += 1
    out: list[PublicationLeak] = []
    test_counts: dict[str, int] = defaultdict(int)
    for i in test_idx:
        g = groups.iloc[i]
        if isinstance(g, str) and g:
            test_counts[g] += 1
    for g, n_test in test_counts.items():
        if g in train_counts:
            out.append(PublicationLeak(g, train_counts[g], n_test))
    out.sort(key=lambda x: -x.n_test_rows)
    return out


def audit_target_families(
    df: pd.DataFrame, *, train_idx: np.ndarray, test_idx: np.ndarray
) -> list[TargetLeak]:
    """Targets (and their families) appearing on both sides.

    For a *target-cold* claim this is fatal: the whole point is that the target is unseen.
    For a random or scaffold split it is expected and must not be reported as leakage.
    The caller decides severity; this function only measures.
    """
    if "target_id" not in df.columns:
        return []
    tids = df["target_id"].astype(str)
    fams = (
        df["target_family"].astype(str)
        if "target_family" in df.columns
        else pd.Series(["unknown"] * len(df))
    )
    train_counts: dict[str, int] = defaultdict(int)
    for i in train_idx:
        train_counts[tids.iloc[i]] += 1
    out: list[TargetLeak] = []
    test_counts: dict[str, int] = defaultdict(int)
    for i in test_idx:
        test_counts[tids.iloc[i]] += 1
    for tid, n_test in test_counts.items():
        if tid in train_counts:
            idx = next(i for i in test_idx if tids.iloc[i] == tid)
            out.append(TargetLeak(tid, str(fams.iloc[idx]), train_counts[tid], n_test))
    out.sort(key=lambda x: -x.n_test_rows)
    return out


def audit_homologous_targets(
    df: pd.DataFrame,
    *,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    family_column: str = "target_family",
    subfamily_column: str = "target_subfamily",
) -> dict[str, Any]:
    """Do unseen test targets share a *subfamily* with a training target?

    This is the homology control the brief requires for target-cold evaluation. A model
    that has never seen 5-HT2C but has seen 5-HT2A is not extrapolating to an unseen
    protein family; it is interpolating within one. Reporting a target-cold number without
    this control overstates generalisation.
    """
    if family_column not in df.columns:
        return {"available": False, "reason": f"no {family_column} column"}
    fams = df[family_column].astype(str)
    subs = (
        df[subfamily_column].astype(str)
        if subfamily_column in df.columns
        else pd.Series(["unknown"] * len(df))
    )
    train_fams = {fams.iloc[i] for i in train_idx}
    test_fams = {fams.iloc[i] for i in test_idx}
    train_subs = {subs.iloc[i] for i in train_idx}
    test_targets = {str(df["target_id"].iloc[i]) for i in test_idx}
    train_targets = {str(df["target_id"].iloc[i]) for i in train_idx}

    unseen_targets = test_targets - train_targets
    homologous = {
        t
        for t in unseen_targets
        if str(subs[df["target_id"].astype(str) == t].iloc[0] if (df["target_id"].astype(str) == t).any() else "unknown")
        in train_subs
    }
    return {
        "available": True,
        "n_unseen_test_targets": len(unseen_targets),
        "n_unseen_sharing_a_subfamily_with_train": len(homologous),
        "families_in_both": sorted(train_fams & test_fams),
        "subfamilies_in_both": sorted(train_subs & {subs.iloc[i] for i in test_idx}),
        "note": (
            "an unseen target that shares a subfamily with a training target is an "
            "interpolation within a protein family, not cross-family generalisation"
        ),
    }
