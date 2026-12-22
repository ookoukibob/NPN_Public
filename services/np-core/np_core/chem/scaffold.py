"""Scaffold extraction — the split axis that decides whether a benchmark is honest.

A random split flatters every model; a Bemis–Murcko scaffold split is the
minimum defensible test of scaffold hopping. The generic (functionalised)
scaffold is also provided because halogenation/dealkylation variants otherwise
leak across a plain Murcko split.
"""

from __future__ import annotations

from collections import Counter

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold(mol: Chem.Mol, *, include_chirality: bool = False) -> str:
    """Bemis–Murcko scaffold SMILES (empty string for acyclic molecules)."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=include_chirality
        )
    except Exception:
        return ""


def generic_murcko_scaffold(mol: Chem.Mol) -> str:
    """Generic scaffold: Murcko skeleton with heteroatoms collapsed to carbon."""
    try:
        skeleton = MurckoScaffold.GetScaffoldForMol(mol)
        generic = MurckoScaffold.MakeScaffoldGeneric(skeleton)
        if generic.GetNumAtoms() == 0:
            return ""
        return Chem.MolToSmiles(generic)
    except Exception:
        return ""


def scaffold_groups(mols: list[Chem.Mol], *, generic: bool = False) -> list[str]:
    """Per-molecule scaffold key used by scaffold-aware split code."""
    fn = generic_murcko_scaffold if generic else murcko_scaffold
    return [fn(m) for m in mols]


def scaffold_summary(mols: list[Chem.Mol]) -> dict[str, int]:
    """Scaffold frequency table — the input to a leakage audit."""
    keys = scaffold_groups(mols)
    return dict(Counter(keys).most_common())
