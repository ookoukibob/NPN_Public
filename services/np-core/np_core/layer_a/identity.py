"""Identity-resolution data model and comparison primitives for the offline Layer A proof.

The resolver separates three things that must never be conflated:

* **observations** — atomic facts about a (query, candidate) pair, which can coexist;
* **resolution states** — mutually exclusive outcomes for a pair (or the query as a whole);
* **abstention** — an explicit statement that the evidence does not determine one answer.

The default policy is conservative: an exact match requires graph isomorphism *with*
compatible specified stereochemistry and no fragment subtraction. A full InChIKey match is
only one observation and never sufficient on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize


# ---------------------------------------------------------------------------
# Observations (atomic, can coexist)
# ---------------------------------------------------------------------------


class Observation(str, Enum):
    FULL_INCHIKEY_MATCH = "FULL_INCHIKEY_MATCH"
    GRAPH_ISOMORPHIC = "GRAPH_ISOMORPHIC"
    STEREOCHEMISTRY_MATCH = "STEREOCHEMISTRY_MATCH"
    STEREOCHEMISTRY_UNSPECIFIED = "STEREOCHEMISTRY_UNSPECIFIED"
    FORMAL_CHARGE_DIFFERENCE = "FORMAL_CHARGE_DIFFERENCE"
    PROTONATION_DIFFERENCE = "PROTONATION_DIFFERENCE"
    FRAGMENT_DIFFERENCE = "FRAGMENT_DIFFERENCE"
    SOURCE_PARENT_RELATION = "SOURCE_PARENT_RELATION"
    TAUTOMER_CANDIDATE = "TAUTOMER_CANDIDATE"
    CONNECTIVITY_ONLY_MATCH = "CONNECTIVITY_ONLY_MATCH"
    PARENT_INCHIKEY_MATCH = "PARENT_INCHIKEY_MATCH"
    TAUTOMER_STEREO_UNSAFE = "TAUTOMER_STEREO_UNSAFE"


# ---------------------------------------------------------------------------
# Final resolution states (mutually exclusive for one query+candidate pair)
# ---------------------------------------------------------------------------


class ResolutionState(str, Enum):
    EXACT_IDENTITY = "EXACT_IDENTITY"
    PARENT_OR_SALT_RELATION = "PARENT_OR_SALT_RELATION"
    PROTONATION_DIFFERENCE = "PROTONATION_DIFFERENCE"
    TAUTOMER_DIFFERENCE = "TAUTOMER_DIFFERENCE"
    STEREOISOMER_DIFFERENCE = "STEREOISOMER_DIFFERENCE"
    STEREO_UNSPECIFIED_MATCH = "STEREO_UNSPECIFIED_MATCH"
    CONSTITUTION_ONLY_MATCH = "CONSTITUTION_ONLY_MATCH"
    NO_MATCH = "NO_MATCH"
    AMBIGUOUS_IDENTITY = "AMBIGUOUS_IDENTITY"
    SOURCE_STRUCTURE_CONFLICT = "SOURCE_STRUCTURE_CONFLICT"
    SOURCE_PARENT_CONFLICT = "SOURCE_PARENT_CONFLICT"
    SOURCE_STRUCTURE_UNAVAILABLE = "SOURCE_STRUCTURE_UNAVAILABLE"
    NOT_FOUND = "NOT_FOUND"
    PARSE_FAILED = "PARSE_FAILED"


#: States that mean the query has no confirmed exact identity. They may still be returned as
#: separately labelled related candidates.
RELATED_STATES: frozenset[ResolutionState] = frozenset(
    {
        ResolutionState.PARENT_OR_SALT_RELATION,
        ResolutionState.PROTONATION_DIFFERENCE,
        ResolutionState.TAUTOMER_DIFFERENCE,
        ResolutionState.STEREOISOMER_DIFFERENCE,
        ResolutionState.STEREO_UNSPECIFIED_MATCH,
        ResolutionState.CONSTITUTION_ONLY_MATCH,
        ResolutionState.SOURCE_STRUCTURE_UNAVAILABLE,
    }
)


@dataclass(frozen=True)
class CandidateVerdict:
    """One candidate structure compared against the query."""

    candidate_id: str
    resolution_state: ResolutionState
    observations: tuple[Observation, ...] = ()
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "resolution_state": self.resolution_state.value,
            "observations": [o.value for o in self.observations],
            "reason": self.reason,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class ResolutionResult:
    """Resolution outcome for a single query against an indexed candidate population."""

    query: dict[str, Any]
    exact_matches: tuple[CandidateVerdict, ...] = ()
    related_candidates: tuple[CandidateVerdict, ...] = ()
    state: str = "NO_MATCH"
    abstained: bool = False
    abstention_reason: str | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "state": self.state,
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "exact_matches": [v.to_dict() for v in self.exact_matches],
            "related_candidates": [v.to_dict() for v in self.related_candidates],
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# RDKit comparison helpers (explicit structure checks; never InChIKey-only)
# ---------------------------------------------------------------------------


def _mol_from_smiles(smiles: str) -> Chem.Mol | None:
    return Chem.MolFromSmiles(smiles)


def stereo_signature(smiles: str) -> dict[str, Any]:
    """Potential-stereo inventory: element-level specification status.

    ``specified_count`` and ``unspecified_count`` count stereo elements (tetrahedral atoms and
    double bonds) reported by RDKit's potential-stereo perception. An unspecified element is
    reported rather than assigned.
    """
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return {"parse_error": True}
    centre = Chem.FindPotentialStereo(mol)
    specified = sum(1 for c in centre if str(c.specified) == "Specified")
    unspecified = sum(1 for c in centre if str(c.specified) != "Specified")
    return {
        "parse_error": False,
        "specified_count": specified,
        "unspecified_count": unspecified,
        "unspecified": unspecified > 0,
    }


def graph_comparison(query_smiles: str, candidate_smiles: str) -> dict[str, Any]:
    """Compare two structures by explicit graph operations.

    Returns atom/bond counts, graph isomorphism (ignoring chirality), chirality-preserving
    isomorphism, canonical SMILES equality, and formal charges. No inference about *why* two
    different structures differ is made here.
    """
    q = _mol_from_smiles(query_smiles)
    c = _mol_from_smiles(candidate_smiles)
    if q is None or c is None:
        return {"error": "unparseable structure"}
    Chem.AssignStereochemistry(q, cleanIt=True, force=True)
    Chem.AssignStereochemistry(c, cleanIt=True, force=True)
    same_size = q.GetNumAtoms() == c.GetNumAtoms() and q.GetNumBonds() == c.GetNumBonds()
    iso = bool(q.GetSubstructMatch(c, useChirality=False)) if same_size else False
    iso_chiral = bool(q.GetSubstructMatch(c, useChirality=True)) if same_size else False
    return {
        "query_atoms": q.GetNumAtoms(),
        "candidate_atoms": c.GetNumAtoms(),
        "same_size": same_size,
        "graph_isomorphic": iso,
        "graph_isomorphic_with_chirality": iso_chiral,
        "canonical_smiles_equal": Chem.MolToSmiles(q, True) == Chem.MolToSmiles(c, True),
        "query_formal_charge": Chem.GetFormalCharge(q),
        "candidate_formal_charge": Chem.GetFormalCharge(c),
    }


def charge_parent_smiles(smiles: str) -> str | None:
    """RDKit's *derived* charge-parent representation (for protonation comparison only).

    Never used as an identity representation on its own: it is a derived analytical view and
    will neutralise protonation differences. Returned separately so comparisons are labelled.
    """
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return None
    try:
        parent = rdMolStandardize.ChargeParent(mol)
    except Exception:
        return None
    return Chem.MolToSmiles(parent, True)


def _specified_stereo_inventory(mol) -> list[tuple[str, int, str]]:
    """Specified stereo elements as (type, centeredOn atom index, descriptor).

    Atom indices refer to the molecule passed in. Uses RDKit's potential-stereo perception.
    """
    out: list[tuple[str, int, str]] = []
    for element in Chem.FindPotentialStereo(mol):
        if str(element.specified) == "Specified":
            out.append((str(element.type), int(element.centeredOn), str(element.descriptor)))
    return sorted(out)


def tautomer_candidate_info(smiles: str) -> dict[str, Any] | None:
    """RDKit canonical tautomer candidate plus an explicit stereochemical preservation audit.

    RDKit's TautomerEnumerator is a *candidate-discovery* tool. Its canonicalization can alter or
    drop specified stereochemical information (observed in this environment: e.g. alpha-chiral
    ketones/enols and oximes lose specified configuration; some oxime E/Z is flattened). This
    function records what happened to the specified-stereo inventory so callers can refuse to
    interpret equal candidates as a tautomer relationship when stereochemistry was lost, altered,
    or gains/loses potential stereogenic elements.

    Returns a dict with ``candidate_smiles``, ``stereo_preserved`` (bool), ``stereo_unsafe``
    (bool), and the before/after inventories. ``stereo_preserved`` is only true when:
      * the input had no specified stereo elements (nothing can be lost),
      * the canonicalized molecule has the same number of potential stereo elements,
      * every specified element in the input is still specified at the same (type, centeredOn)
        position and with the same descriptor.
    This is a deliberately strict structural invariant, not a chemical equivalence proof.
    """
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return None
    try:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        before = _specified_stereo_inventory(mol)
        before_potential = len(Chem.FindPotentialStereo(mol))
        enumerator = rdMolStandardize.TautomerEnumerator()
        enumerator.SetMaxTautomers(64)
        enumerator.SetMaxTransforms(256)
        canon = enumerator.Canonicalize(mol)
        Chem.AssignStereochemistry(canon, cleanIt=True, force=True)
        after = _specified_stereo_inventory(canon)
        after_potential = len(Chem.FindPotentialStereo(canon))
        # Atom indices are preserved by Canonicalize (same molecule object graph, bond orders
        # rewritten); compare specified elements by (type, centeredOn, descriptor).
        preserved = before == after and before_potential == after_potential
        return {
            "candidate_smiles": Chem.MolToSmiles(canon, True),
            "stereo_preserved": bool(preserved),
            "stereo_unsafe": not preserved,
            "specified_before": [list(x) for x in before],
            "specified_after": [list(x) for x in after],
            "potential_count_before": before_potential,
            "potential_count_after": after_potential,
            "had_specified_stereo": bool(before),
        }
    except Exception:  # noqa: BLE001 - unparseable/failed canonicalization is unsafe
        return {
            "candidate_smiles": None,
            "stereo_preserved": False,
            "stereo_unsafe": True,
            "error": "tautomer canonicalization failed",
        }


def tautomer_candidate_smiles(smiles: str) -> str | None:
    """RDKit's derived canonical tautomer candidate (for candidate discovery only).

    Not identity evidence. May alter stereochemistry; callers must keep it separate and must
    consult ``tautomer_candidate_info`` for the stereochemical preservation audit.
    """
    info = tautomer_candidate_info(smiles)
    return info.get("candidate_smiles") if info else None


def connectivity_key(inchikey: str | None) -> str | None:
    """First InChIKey block = connectivity only. An index, not identity evidence."""
    if not inchikey:
        return None
    return inchikey.split("-")[0]


# ---------------------------------------------------------------------------
# Graph-level comparisons (networkx): element/bond-order skeleton, ignoring
# charges, hydrogens and stereochemistry. Used only to decide which explicit
# difference category applies; never to declare equivalence alone.
# ---------------------------------------------------------------------------


def _element_graph(smiles: str):
    import networkx as nx
    from networkx.algorithms import isomorphism as iso

    mol = _mol_from_smiles(smiles)
    if mol is None:
        return None, None, iso
    g = nx.Graph()
    for atom in mol.GetAtoms():
        g.add_node(atom.GetIdx(), element=atom.GetSymbol())
    for bond in mol.GetBonds():
        btype = bond.GetBondType()
        label = "aromatic" if btype == Chem.BondType.AROMATIC else str(btype)
        g.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond=label)
    return g, mol, iso


def skeleton_isomorphic(query_smiles: str, candidate_smiles: str) -> bool:
    """Heavy-atom element + bond-order graph isomorphism ignoring charges and stereo.

    This says the two molecules share a heavy-atom skeleton; it does NOT say they are the same
    molecule. Formal charge, protonation, stereochemistry and tautomerism are compared separately.
    """
    gq, q, iso = _element_graph(query_smiles)
    gc, c, _ = _element_graph(candidate_smiles)
    if gq is None or gc is None or gq.number_of_nodes() != gc.number_of_nodes() or gq.number_of_edges() != gc.number_of_edges():
        return False
    gm = iso.GraphMatcher(
        gq,
        gc,
        node_match=lambda a, b: a["element"] == b["element"],
        edge_match=lambda a, b: a["bond"] == b["bond"],
    )
    return gm.is_isomorphic()


def element_skeleton_isomorphic(query_smiles: str, candidate_smiles: str) -> bool:
    """Element-adjacency isomorphism ignoring bond order, charge and stereochemistry.

    Used ONLY for tautomer candidate discovery (candidate tautomerization changes bond orders).
    This is not equivalence and not identity evidence.
    """
    import networkx as nx
    from networkx.algorithms import isomorphism as iso

    q = _mol_from_smiles(query_smiles)
    c = _mol_from_smiles(candidate_smiles)
    if q is None or c is None:
        return False
    gq = nx.Graph()
    gc = nx.Graph()
    for mol, g in ((q, gq), (c, gc)):
        for atom in mol.GetAtoms():
            g.add_node(atom.GetIdx(), element=atom.GetSymbol())
        for bond in mol.GetBonds():
            g.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    if gq.number_of_nodes() != gc.number_of_nodes() or gq.number_of_edges() != gc.number_of_edges():
        return False
    gm = iso.GraphMatcher(
        gq,
        gc,
        node_match=lambda a, b: a["element"] == b["element"],
    )
    return gm.is_isomorphic()


def heavy_atom_counts(smiles: str) -> tuple[int, int] | None:
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return None
    return mol.GetNumHeavyAtoms(), mol.GetNumBonds()


def skeleton_key(smiles: str) -> str | None:
    """Element-adjacency skeleton hash (ignores bond order, charge, hydrogens, stereo).

    A *lookup* key only: candidates retrieved by skeleton still require explicit structure
    comparison and are never considered equivalent by this key. Tautomers share a skeleton while
    their bond orders differ, which is why this bucket exists.
    """
    import networkx as nx

    mol = _mol_from_smiles(smiles)
    if mol is None:
        return None
    g = nx.Graph()
    for atom in mol.GetAtoms():
        g.add_node(atom.GetIdx(), element=atom.GetSymbol())
    for bond in mol.GetBonds():
        g.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    h = nx.weisfeiler_lehman_graph_hash(g, node_attr="element", iterations=3)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    return f"{formula}:{len(g)}:{h}"

