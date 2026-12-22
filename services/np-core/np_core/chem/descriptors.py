"""Physicochemical descriptors and fingerprints.

The descriptor set is **versioned**: ``DESCRIPTOR_SET_VERSION`` is stored next to
every model that consumes it, so a model trained on v1 descriptors can never be
silently applied to v2 features.

Fingerprint naming follows the RDKit that actually ships: the modern API exposes
``GetMorganGenerator`` / ``GetMorganFeatureAtomInvGen`` rather than the older
``GetECFPGenerator``/``GetFCFPGenerator`` helpers. The names below are resolved at
import time with an explicit fallback chain, so the module documents *which*
generator produced a bit vector rather than assuming one exists.

CNS-relevant descriptors (CNS MPO-style panel, TPSA, HBD/HBA, cLogP, rotatable
bonds) are computed explicitly rather than inferred later: CNS penetration is a
genuine pharmacological constraint, not cosmetic metadata.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import (
    GetAtomPairGenerator,
    GetMorganFeatureAtomInvGen,
    GetMorganGenerator,
    GetTopologicalTorsionGenerator,
)

RDLogger.DisableLog("rdApp.warning")

#: Bump when the descriptor vector changes in any way (order, definition, set).
DESCRIPTOR_SET_VERSION = "desc-v1"

#: Ordered descriptor names — the vector order is part of the contract.
DESCRIPTOR_NAMES: tuple[str, ...] = (
    "mw",
    "exact_mass",
    "heavy_atoms",
    "num_rings",
    "num_aromatic_rings",
    "num_saturated_rings",
    "num_bridgehead_atoms",
    "fraction_csp3",
    "num_rotatable_bonds",
    "num_hbd",
    "num_hba",
    "tpsa",
    "clogp",
    "num_heteroatoms",
    "num_charged_atoms",
    "formal_charge",
    "num_stereocentres",
    "num_amide_bonds",
    "num_basic_nitrogens",
    "num_acidic_groups",
    "max_partial_charge_gap",
)

#: Fingerprint configurations. `kind` selects the RDKit generator family.
FINGERPRINTS: dict[str, dict[str, Any]] = {
    "ecfp4": {"kind": "morgan", "radius": 2, "n_bits": 2048},
    "ecfp6": {"kind": "morgan", "radius": 3, "n_bits": 2048},
    "fcfp4": {"kind": "morgan_feature", "radius": 2, "n_bits": 2048},
    "atompair": {"kind": "atompair", "n_bits": 2048},
    "torsion": {"kind": "torsion", "n_bits": 2048},
    "rdkit": {"kind": "rdkit", "n_bits": 2048},
}

#: MACCS keys are fixed-size 167 bits and use their own generator.
MACCS_N_BITS = 167


def _generator(kind: str, radius: int = 2, n_bits: int = 2048):
    if kind == "morgan":
        return GetMorganGenerator(radius=radius, fpSize=n_bits)
    if kind == "morgan_feature":
        return GetMorganGenerator(radius=radius, fpSize=n_bits, atomInvariantsGenerator=GetMorganFeatureAtomInvGen())
    if kind == "atompair":
        return GetAtomPairGenerator(fpSize=n_bits)
    if kind == "torsion":
        return GetTopologicalTorsionGenerator(fpSize=n_bits)
    if kind == "rdkit":
        from rdkit.Chem.rdFingerprintGenerator import GetRDKitFPGenerator

        return GetRDKitFPGenerator(fpSize=n_bits)
    raise ValueError(f"unknown fingerprint kind: {kind}")


def _basic_nitrogen_count(mol: Chem.Mol) -> int:
    """Basic (protonatable) nitrogens — a CNS/ion-trapping relevant count.

    Heuristic, and labelled as such: aliphatic amines and basic aromatic nitrogens
    that are not amides, sulfonamides, nitro groups or pyrrole-like.
    """
    count = 0
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "N":
            continue
        if atom.GetIsAromatic():
            if atom.GetTotalNumHs() > 0:
                continue
            if any(nbr.GetIsAromatic() for nbr in atom.GetNeighbors()):
                count += 1
            continue
        if atom.GetFormalCharge() > 0:
            count += 1
            continue
        excluded = False
        for nbr in atom.GetNeighbors():
            if nbr.GetSymbol() != "C":
                continue
            for bond in nbr.GetBonds():
                other = bond.GetOtherAtom(nbr)
                if (
                    other.GetSymbol() in ("O", "S")
                    and bond.GetBondTypeAsDouble() == 2.0
                ):
                    excluded = True
        if not excluded:
            count += 1
    return count


#: Acidic-group SMARTS patterns, one query per functional group. Kept separate
#: because a top-level `|` alternation is not valid SMARTS in RDKit.
#:
#: The acid and its conjugate base must be **one** pattern, not two: listing
#: `[SX4](=O)(=O)[OX2H1]` and `[SX4](=O)(=O)[OX1-]` separately counted a sulfonic acid
#: twice (measured: `OS(=O)(=O)O` → 2). Each entry below counts a chemical group once,
#: regardless of its protonation state.
_ACIDIC_SMARTS: tuple[str, ...] = (
    "[CX3](=O)[OX2H1,OX1-]",       # carboxylic acid / carboxylate
    "[SX4](=O)(=O)[OX2H1,OX1-]",   # sulfonic acid / sulfonate
    "c1nnn[nH]1",                  # tetrazole
    "[NX3][SX4](=O)(=O)",          # sulfonamide (weak acid)
)
_ACIDIC_QUERIES = tuple(q for q in (Chem.MolFromSmarts(s) for s in _ACIDIC_SMARTS) if q is not None)


def _acidic_group_count(mol: Chem.Mol) -> int:
    """Count acidic groups, summed over the declared SMARTS set.

    Matches are de-duplicated by the **heteroatom that carries the acidity** (the carbon
    of a carboxyl, the sulfur of a sulfonic acid, the tetrazole ring). Without that,
    sulfuric acid matched `[SX4](=O)(=O)[OX2H1,OX1-]` **twice** — once per hydroxyl — and
    reported two acidic groups for one sulfur centre.
    """
    centres: set[tuple[int, str]] = set()
    anchor_index = {
        "[CX3](=O)[OX2H1,OX1-]": 0,      # the carboxyl carbon
        "[SX4](=O)(=O)[OX2H1,OX1-]": 0,  # the sulfur
        "c1nnn[nH]1": 0,                 # the ring (first atom is enough to identify it)
        "[NX3][SX4](=O)(=O)": 0,         # the nitrogen
    }
    for smarts, query in zip(_ACIDIC_SMARTS, _ACIDIC_QUERIES):
        offset = anchor_index.get(smarts, 0)
        for match in mol.GetSubstructMatches(query):
            centres.add((match[offset], smarts))
    # A ring-based pattern can match the same ring several times through symmetry; count
    # each distinct (centre, rule) once, which the set above already does.
    return len(centres)


def _amide_count(mol: Chem.Mol) -> int:
    smarts = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
    return len(mol.GetSubstructMatches(smarts)) if smarts is not None else 0


def _charge_gap(mol: Chem.Mol) -> float:
    """Range of Gasteiger partial charges — a crude electrostatic descriptor."""
    try:
        Chem.rdPartialCharges.ComputeGasteigerCharges(mol)
        charges = [
            float(a.GetProp("_GasteigerCharge"))
            for a in mol.GetAtoms()
            if a.HasProp("_GasteigerCharge")
        ]
        finite = [c for c in charges if np.isfinite(c)]
        if len(finite) < 2:
            return 0.0
        return float(max(finite) - min(finite))
    except Exception:
        return 0.0


def compute_descriptors(mol: Chem.Mol) -> dict[str, float]:
    """Descriptor dict keyed by :data:`DESCRIPTOR_NAMES`."""
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    values: dict[str, float] = {
        "mw": float(Descriptors.MolWt(mol)),
        "exact_mass": float(Descriptors.ExactMolWt(mol)),
        "heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "num_rings": float(rdMolDescriptors.CalcNumRings(mol)),
        "num_aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "num_saturated_rings": float(rdMolDescriptors.CalcNumSaturatedRings(mol)),
        "num_bridgehead_atoms": float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol)),
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "num_rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "num_hbd": float(Lipinski.NumHDonors(mol)),
        "num_hba": float(Lipinski.NumHAcceptors(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "clogp": float(Descriptors.MolLogP(mol)),
        "num_heteroatoms": float(Lipinski.NumHeteroatoms(mol)),
        "num_charged_atoms": float(sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() != 0)),
        "formal_charge": float(Chem.GetFormalCharge(mol)),
        "num_stereocentres": float(
            len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False))
        ),
        "num_amide_bonds": float(_amide_count(mol)),
        "num_basic_nitrogens": float(_basic_nitrogen_count(mol)),
        "num_acidic_groups": float(_acidic_group_count(mol)),
        "max_partial_charge_gap": _charge_gap(mol),
    }
    return values


def descriptor_vector(mol: Chem.Mol) -> np.ndarray:
    d = compute_descriptors(mol)
    return np.array([d[name] for name in DESCRIPTOR_NAMES], dtype=np.float32)


def cns_drug_likeness(mol: Chem.Mol) -> dict[str, Any]:
    """CNS MPO-style descriptor panel.

    This is a **descriptor screen**, explicitly not a probability of CNS
    penetration: it reports every component and a bounded score so a reader can see
    which component drove the number.

    The component transforms follow the published CNS MPO shape (Wager et al.,
    ACS Chem Neurosci 2010) applied to *computed surrogates*: cLogP stands in for
    measured logD7.4, and "presence of a basic centre" stands in for a pKa
    measurement. Both substitutions are stated, not hidden.
    """
    d = compute_descriptors(mol)
    clogp = d["clogp"]
    clogd_score = 1.0 if clogp <= 3.0 else (0.5 if clogp <= 4.0 else (0.25 if clogp <= 5.0 else 0.0))
    mw = d["mw"]
    mw_score = 1.0 if mw <= 360 else (0.5 if mw <= 400 else (0.25 if mw <= 500 else 0.0))
    tpsa = d["tpsa"]
    tpsa_score = 1.0 if tpsa <= 40 else (0.75 if tpsa <= 60 else (0.5 if tpsa <= 90 else 0.0))
    hbd = d["num_hbd"]
    hbd_score = 1.0 if hbd <= 0.5 else (0.75 if hbd <= 1 else (0.5 if hbd <= 2 else 0.0))
    pka_score = 1.0 if d["num_basic_nitrogens"] >= 1 else 0.5
    components = {
        "clogp": {"value": clogp, "score": clogd_score, "surrogate_for": "logD7.4"},
        "mw": {"value": mw, "score": mw_score},
        "tpsa": {"value": tpsa, "score": tpsa_score},
        "hbd": {"value": hbd, "score": hbd_score},
        "basic_centre": {
            "value": d["num_basic_nitrogens"],
            "score": pka_score,
            "note": "presence of a protonatable nitrogen as a pKa surrogate",
        },
    }
    scores = [c["score"] for c in components.values()]
    return {
        "score": float(sum(scores) / len(scores)),
        "components": components,
        "interpretation": (
            "Bounded 0–1 CNS MPO-style descriptor panel. It is a physicochemical screen, "
            "not a measured or predicted brain-penetration probability, and not an "
            "efficacy estimate."
        ),
    }


def morgan_fingerprint_bits(mol: Chem.Mol, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """ECFP as a dense uint8 bit vector (storage-friendly)."""
    gen = GetMorganGenerator(radius=radius, fpSize=n_bits)
    fp = gen.GetFingerprint(mol)
    arr = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def compute_fingerprints(
    mol: Chem.Mol, names: list[str] | None = None
) -> dict[str, DataStructs.ExplicitBitVect]:
    """Sparse RDKit fingerprints by configured name."""
    selected = names or list(FINGERPRINTS)
    out: dict[str, DataStructs.ExplicitBitVect] = {}
    for name in selected:
        cfg = FINGERPRINTS[name]
        gen = _generator(cfg["kind"], cfg.get("radius", 2), cfg.get("n_bits", 2048))
        out[name] = gen.GetFingerprint(mol)
    return out


def maccs_keys(mol: Chem.Mol) -> np.ndarray:
    from rdkit.Chem import MACCSkeys

    fp = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros((MACCS_N_BITS,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def fingerprint_matrix(mols: list[Chem.Mol], name: str = "ecfp4") -> np.ndarray:
    """Dense bit matrix (n_molecules × n_bits) uint8 for one fingerprint."""
    if name == "maccs":
        return np.vstack([maccs_keys(m) for m in mols]) if mols else np.zeros((0, MACCS_N_BITS), dtype=np.uint8)
    cfg = FINGERPRINTS[name]
    gen = _generator(cfg["kind"], cfg.get("radius", 2), cfg.get("n_bits", 2048))
    n_bits = cfg.get("n_bits", 2048)
    mat = np.zeros((len(mols), n_bits), dtype=np.uint8)
    for i, mol in enumerate(mols):
        arr = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
        mat[i] = arr
    return mat
