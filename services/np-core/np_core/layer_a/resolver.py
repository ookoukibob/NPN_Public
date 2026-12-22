"""Conservative, auditable molecular identity resolver for Layer A.

The resolver returns observations and states separately. Exact identity requires explicit graph
comparison with stereochemistry and equal standardized structures; a matching InChIKey alone is
never enough. Related structures are returned as separately labelled candidates, never merged
into the exact result. Every ambiguous outcome carries an abstention reason.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from ..chem.errors import ChemError
from ..chem.standardize import standardize
from . import IDENTITY_POLICY_VERSION
from .identity import (
    Observation,
    ResolutionState,
    CandidateVerdict,
    ResolutionResult,
    charge_parent_smiles,
    connectivity_key,
    graph_comparison,
    skeleton_isomorphic,
    element_skeleton_isomorphic,
    skeleton_key,
    stereo_signature,
    tautomer_candidate_info,
    tautomer_candidate_smiles,
)
from .index import IdentityIndex, IndexedMolecule


def _obs(*items: Observation) -> tuple[Observation, ...]:
    seen: list[Observation] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return tuple(seen)


def _smiles_equal(a: str | None, b: str | None) -> bool:
    return bool(a and b and a == b)


def _charge_parents_equal(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return charge_parent_smiles(a) == charge_parent_smiles(b)


def _parent_equivalent(query: dict[str, Any], candidate: IndexedMolecule) -> bool:
    if not query.get("parent_smiles") or not candidate.parent_smiles:
        return False
    if query.get("parent_inchikey") != candidate.parent_inchikey:
        return False
    if query.get("parent_formal_charge") != candidate.parent_formal_charge:
        return False
    comp = graph_comparison(query["parent_smiles"], candidate.parent_smiles)
    return bool(comp.get("graph_isomorphic_with_chirality"))


def _fragment_difference(query: dict[str, Any], candidate: IndexedMolecule) -> bool:
    """True when the two full structures differ in their disconnected-fragment inventory.

    Also true when one side is a single covalent structure and the other is a multi-fragment
    (salt/mixture) structure whose parent selection removed fragments. A protonation difference
    on single-fragment molecules has identical (empty) removed-fragment lists and is NOT a
    fragment difference.
    """
    q_removed = sorted(str(x) for x in (query.get("removed_fragments") or ()))
    c_removed = sorted(str(x) for x in (candidate.removed_fragments or ()))
    if q_removed != c_removed:
        return True
    # Normalize 'no fragments' cases: one side may have a salt fragment whose selection removed
    # something but the lists coincide only if both truly multi-fragment.
    q_frags = list(query.get("full_fragments") or ())
    c_frags = list(candidate.full_fragments or ())
    if len(q_frags) != len(c_frags):
        return True
    if len(q_frags) > 1 or len(c_frags) > 1:
        # compare parent fragment composition (multiset of all fragments minus removed is the
        # parent; safest explicit check is the sorted full fragment lists when both multi)
        if sorted(q_frags) != sorted(c_frags):
            # e.g. chloride vs iodide salts have different counterions but the same parent.
            return True
    return False


def _classify_pair(query: dict[str, Any], candidate: IndexedMolecule) -> CandidateVerdict:
    """Compare query full/parent views to one indexed candidate. Returns a verdict.

    ``observations`` are independent facts; the ``resolution_state`` is the single conservative
    outcome for this candidate. Any difference is derived from explicit structure comparison —
    never from an InChIKey block mismatch alone.
    """
    cid = candidate.molecule_id
    q_full = query["full_smiles"]
    c_full = candidate.full_smiles
    q_full_chg = query["full_formal_charge"]
    c_full_chg = candidate.full_formal_charge
    q_full_unspec = query["full_unspecified_stereo"]
    c_full_unspec = candidate.full_unspecified_stereo
    q_parent = query["parent_smiles"]
    c_parent = candidate.parent_smiles
    q_parent_chg = query["parent_formal_charge"]
    c_parent_chg = candidate.parent_formal_charge
    q_parent_unspec = query["parent_unspecified_stereo"]
    c_parent_unspec = candidate.parent_unspecified_stereo
    q_parent_spec = query["parent_specified_stereo"]
    c_parent_spec = candidate.parent_specified_stereo
    same_full_ik = bool(query.get("full_inchikey") and query["full_inchikey"] == candidate.full_inchikey)
    same_parent_ik = bool(query.get("parent_inchikey") and query["parent_inchikey"] == candidate.parent_inchikey)
    same_conn = bool(query.get("parent_connectivity") and query["parent_connectivity"] == candidate.parent_connectivity)
    frag_diff = _fragment_difference(query, candidate)
    source_parent_obs = (
        [Observation.SOURCE_PARENT_RELATION]
        if candidate.parent_molecule_id and candidate.parent_molecule_id != candidate.molecule_id
        else []
    )
    base_obs = [
        *( [Observation.FULL_INCHIKEY_MATCH] if same_full_ik else [] ),
        *( [Observation.PARENT_INCHIKEY_MATCH] if same_parent_ik else [] ),
        *( [Observation.FRAGMENT_DIFFERENCE] if frag_diff else [] ),
        *source_parent_obs,
    ]

    def verdict(state: ResolutionState, obs: list[Observation], reason: str, details: dict[str, Any] | None = None) -> CandidateVerdict:
        return CandidateVerdict(
            candidate_id=cid,
            resolution_state=state,
            observations=_obs(*obs),
            reason=reason,
            details=details or {},
        )

    parent_comp = (
        graph_comparison(q_parent, c_parent)
        if (q_parent and c_parent)
        else {"error": "missing structure"}
    )
    parent_graph_iso = bool(parent_comp.get("graph_isomorphic"))
    parent_chiral_iso = bool(parent_comp.get("graph_isomorphic_with_chirality"))
    parent_charges_equal = q_parent_chg == c_parent_chg
    full_charges_equal = q_full_chg == c_full_chg
    q_taut = None
    c_taut = None
    q_taut_info = None
    c_taut_info = None
    q_taut_safe = False
    c_taut_safe = False
    # Tautomer candidate discovery is computed for every structurally comparable parent pair.
    # It is only legally interpretable as TAUTOMER_DIFFERENCE when the RDKit canonicalization
    # demonstrably preserved stereochemical information (see tautomer_candidate_info); otherwise
    # it remains candidate discovery (TAUTOMER_CANDIDATE / TAUTOMER_STEREO_UNSAFE observation)
    # and the state falls back to a conservative constitutional/ambiguous category.
    if parent_charges_equal and q_parent_unspec == 0 and c_parent_unspec == 0 and q_parent and c_parent:
        q_taut_info = tautomer_candidate_info(q_parent)
        c_taut_info = tautomer_candidate_info(c_parent)
        q_taut = q_taut_info.get("candidate_smiles") if q_taut_info else None
        c_taut = c_taut_info.get("candidate_smiles") if c_taut_info else None
        q_taut_safe = bool(q_taut_info and q_taut_info.get("stereo_preserved"))
        c_taut_safe = bool(c_taut_info and c_taut_info.get("stereo_preserved"))

    def tautomer_obs() -> list[Observation]:
        """Observation-only tautomer evidence; never used to assert exact identity."""
        if q_taut and c_taut and q_taut == c_taut:
            return [Observation.TAUTOMER_CANDIDATE]
        if (q_taut_info and q_taut_info.get("stereo_unsafe")) or (
            c_taut_info and c_taut_info.get("stereo_unsafe")
        ):
            return [Observation.TAUTOMER_STEREO_UNSAFE]
        return []

    def tautomer_relation_safe() -> bool:
        """True only when canonical candidates coincide AND both sides preserved stereo."""
        return bool(q_taut and c_taut and q_taut == c_taut and q_taut_safe and c_taut_safe)

    def tautomer_details() -> dict[str, Any]:
        return {
            "query_tautomer_candidate": q_taut,
            "candidate_tautomer_candidate": c_taut,
            "query_tautomer_stereo_preserved": q_taut_safe,
            "candidate_tautomer_stereo_preserved": c_taut_safe,
            "query_tautomer_specified_before": (q_taut_info or {}).get("specified_before"),
            "query_tautomer_specified_after": (q_taut_info or {}).get("specified_after"),
            "candidate_tautomer_specified_before": (c_taut_info or {}).get("specified_before"),
            "candidate_tautomer_specified_after": (c_taut_info or {}).get("specified_after"),
            "query_tautomer_potential_before": (q_taut_info or {}).get("potential_count_before"),
            "query_tautomer_potential_after": (q_taut_info or {}).get("potential_count_after"),
            "candidate_tautomer_potential_before": (c_taut_info or {}).get("potential_count_before"),
            "candidate_tautomer_potential_after": (c_taut_info or {}).get("potential_count_after"),
        }

    # --- 1. exact identity -------------------------------------------------
    # Requires identical standardized full structure, full InChIKey match, chiral graph match,
    # equal formal charge, no unspecified stereochemistry, and identical fragment selection.
    if (
        q_full == c_full
        and same_full_ik
        and full_charges_equal
        and q_full_unspec == 0
        and c_full_unspec == 0
        and not frag_diff
    ):
        comp = graph_comparison(q_full, c_full)
        if comp.get("graph_isomorphic_with_chirality"):
            return verdict(
                ResolutionState.EXACT_IDENTITY,
                base_obs + [
                    Observation.GRAPH_ISOMORPHIC,
                    Observation.STEREOCHEMISTRY_MATCH,
                ],
                "standardized full structure, chiral graph and full InChIKey all match; no unspecified stereochemistry",
                {"formal_charge": q_full_chg, "fragments": list(query.get("full_fragments") or ())},
            )

    # --- 2. identical full structure but unspecified stereochemistry ------
    if q_full == c_full and full_charges_equal and (q_full_unspec > 0 or c_full_unspec > 0):
        return verdict(
            ResolutionState.STEREO_UNSPECIFIED_MATCH,
            base_obs + [
                Observation.GRAPH_ISOMORPHIC,
                Observation.STEREOCHEMISTRY_UNSPECIFIED,
            ],
            "same standardized full structure, but unspecified stereochemistry prevents exact identity",
            {"query_unspecified": q_full_unspec, "candidate_unspecified": c_full_unspec},
        )

    # --- 3. related parent-level structures -------------------------------
    if same_conn:
        # 3a. unspecified stereochemistry *on the parent structure* (same connectivity and
        # charge): the stereoisomer cannot be determined. This is checked before salt/parent
        # so that a shared unspecified centre is stated explicitly rather than hidden.
        if parent_charges_equal and (q_parent_unspec > 0 or c_parent_unspec > 0):
            return verdict(
                ResolutionState.STEREO_UNSPECIFIED_MATCH,
                base_obs + [
                    Observation.CONNECTIVITY_ONLY_MATCH,
                    Observation.STEREOCHEMISTRY_UNSPECIFIED,
                    *( [Observation.GRAPH_ISOMORPHIC] if parent_graph_iso else [] ),
                ],
                "same connectivity and charge, but unspecified stereochemistry prevents exact identity",
                {
                    "query_unspecified": q_parent_unspec,
                    "candidate_unspecified": c_parent_unspec,
                    "query_specified": q_parent_spec,
                    "candidate_specified": c_parent_spec,
                },
            )
        # 3b. both parent structures fully specified (or no stereo). Compare explicitly.
        if parent_charges_equal and q_parent_unspec == 0 and c_parent_unspec == 0:
            # NOTE: Fragment removal changes formal charge when a counter-ion is removed (a
            # fragment difference is itself the salt relationship). A salt/parent relation is
            # checked BEFORE graph isomorphism, because a salt has a charged full structure but
            # a neutral (or different-charge) parent.
            if frag_diff:
                # Same parent skeleton and stereochemistry: parent/salt relation.
                if parent_graph_iso and parent_chiral_iso:
                    return verdict(
                        ResolutionState.PARENT_OR_SALT_RELATION,
                        base_obs + [Observation.STEREOCHEMISTRY_MATCH],
                        "full structures differ by fragments; parent structures are equivalent; not exact identity",
                        {
                            "query_removed_fragments": list(query.get("removed_fragments") or ()),
                            "candidate_removed_fragments": list(candidate.removed_fragments),
                            "candidate_parent_molecule_id": candidate.parent_molecule_id,
                        },
                    )
                if parent_graph_iso and not parent_chiral_iso:
                    return verdict(
                        ResolutionState.STEREOISOMER_DIFFERENCE,
                        base_obs + [Observation.GRAPH_ISOMORPHIC, Observation.CONNECTIVITY_ONLY_MATCH],
                        "full structures differ by fragments; parent connectivity matches but specified stereochemistry differs",
                        {"query_specified": q_parent_spec, "candidate_specified": c_parent_spec},
                    )
                if (not parent_graph_iso) and same_parent_ik:
                    # A shared InChIKey is NOT evidence of parent/salt equivalence when explicit
                    # graph comparison failed. Keep the observation, abstain from relationship.
                    return verdict(
                        ResolutionState.CONSTITUTION_ONLY_MATCH,
                        base_obs + [Observation.CONNECTIVITY_ONLY_MATCH],
                        "same parent InChIKey observation, but parent structures are not graph-isomorphic; no parent/salt relation is asserted",
                        {"candidate_parent_molecule_id": candidate.parent_molecule_id},
                    )
                if (not parent_graph_iso) and _charge_parents_equal(q_parent, c_parent):
                    return verdict(
                        ResolutionState.PROTONATION_DIFFERENCE,
                        base_obs + [
                            Observation.FORMAL_CHARGE_DIFFERENCE,
                            Observation.PROTONATION_DIFFERENCE,
                            Observation.CONNECTIVITY_ONLY_MATCH,
                        ],
                        "full structures differ by fragments and the parent forms differ by formal charge/protonation",
                        {"query_query_formal_charge": q_parent_chg, "candidate_parent_formal_charge": c_parent_chg},
                    )
                return verdict(
                    ResolutionState.CONSTITUTION_ONLY_MATCH,
                    base_obs + [Observation.CONNECTIVITY_ONLY_MATCH],
                    "same connectivity block; fragment and parent structure differ",
                    {"query_smiles": q_parent, "candidate_smiles": c_parent},
                )
            if not parent_graph_iso:
                # Same connectivity string, no fragment difference, but element/bond graphs differ.
                if q_taut and c_taut and q_taut == c_taut:
                    if tautomer_relation_safe():
                        return verdict(
                            ResolutionState.TAUTOMER_DIFFERENCE,
                            base_obs + [
                                Observation.TAUTOMER_CANDIDATE,
                                Observation.CONNECTIVITY_ONLY_MATCH,
                            ],
                            "RDKit tautomer-candidate representations coincide and stereochemical information was preserved on both sides; tautomer equivalence is still not enabled as identity evidence",
                            tautomer_details(),
                        )
                    return verdict(
                        ResolutionState.AMBIGUOUS_IDENTITY,
                        base_obs + [
                            Observation.TAUTOMER_CANDIDATE,
                            Observation.CONNECTIVITY_ONLY_MATCH,
                            Observation.TAUTOMER_STEREO_UNSAFE,
                        ],
                        "tautomer candidates coincide, but RDKit tautomer canonicalization lost or altered specified stereochemical information; no tautomer relationship is asserted",
                        tautomer_details(),
                    )
                return verdict(
                    ResolutionState.CONSTITUTION_ONLY_MATCH,
                    base_obs + [Observation.CONNECTIVITY_ONLY_MATCH] + tautomer_obs(),
                    "same connectivity block but the parent structures are not graph-isomorphic; only a constitutional candidate",
                    {"query_smiles": q_parent, "candidate_smiles": c_parent},
                )
            if not parent_chiral_iso:
                return verdict(
                    ResolutionState.STEREOISOMER_DIFFERENCE,
                    base_obs + [Observation.GRAPH_ISOMORPHIC, Observation.CONNECTIVITY_ONLY_MATCH],
                    "same connectivity and charge; specified stereochemistry differs",
                    {"query_specified": q_parent_spec, "candidate_specified": c_parent_spec},
                )
            # parent graph + chirality equal, same fragments, same charge, but full structures differ
            if q_taut and c_taut and q_taut == c_taut:
                if tautomer_relation_safe():
                    return verdict(
                        ResolutionState.TAUTOMER_DIFFERENCE,
                        base_obs + [
                            Observation.TAUTOMER_CANDIDATE,
                            Observation.CONNECTIVITY_ONLY_MATCH,
                        ],
                        "RDKit tautomer-candidate representations coincide and stereochemical information was preserved on both sides; tautomer equivalence is still not enabled as identity evidence",
                        tautomer_details(),
                    )
                return verdict(
                    ResolutionState.AMBIGUOUS_IDENTITY,
                    base_obs + [
                        Observation.TAUTOMER_CANDIDATE,
                        Observation.CONNECTIVITY_ONLY_MATCH,
                        Observation.TAUTOMER_STEREO_UNSAFE,
                    ],
                    "tautomer candidates coincide, but RDKit tautomer canonicalization lost or altered specified stereochemical information; no tautomer relationship is asserted",
                    tautomer_details(),
                )
            if same_full_ik:
                return verdict(
                    ResolutionState.AMBIGUOUS_IDENTITY,
                    base_obs + [Observation.CONNECTIVITY_ONLY_MATCH, Observation.GRAPH_ISOMORPHIC],
                    "same full InChIKey but different standardized structures; not treated as exact identity",
                    {"query_smiles": q_full, "candidate_smiles": c_full},
                )
            return verdict(
                ResolutionState.CONSTITUTION_ONLY_MATCH,
                base_obs + [Observation.GRAPH_ISOMORPHIC, Observation.CONNECTIVITY_ONLY_MATCH],
                "same connectivity and charge, but full structures differ; only a constitutional candidate",
                {"query_smiles": q_parent, "candidate_smiles": c_parent},
            )
        # 3c. charge differs, charge-parent forms equal -> protonation difference
        if (not parent_charges_equal) and _charge_parents_equal(q_parent, c_parent):
            return verdict(
                ResolutionState.PROTONATION_DIFFERENCE,
                base_obs + [
                    Observation.FORMAL_CHARGE_DIFFERENCE,
                    Observation.PROTONATION_DIFFERENCE,
                    Observation.CONNECTIVITY_ONLY_MATCH,
                ],
                "same charge-parent skeleton and connectivity, but formal charge/protonation differs",
                {
                    "query_parent_formal_charge": q_parent_chg,
                    "candidate_parent_formal_charge": c_parent_chg,
                    "query_charge_parent": charge_parent_smiles(q_parent),
                    "candidate_charge_parent": charge_parent_smiles(c_parent),
                },
            )
        # 3d. charge differs and charge-parent forms differ: only connectivity block matches.
        if not parent_charges_equal:
            return verdict(
                ResolutionState.CONSTITUTION_ONLY_MATCH,
                base_obs + [
                    Observation.FORMAL_CHARGE_DIFFERENCE,
                    Observation.CONNECTIVITY_ONLY_MATCH,
                ],
                "same connectivity block; charge and parent skeleton differ",
                {
                    "query_formal_charge": q_parent_chg,
                    "candidate_formal_charge": c_parent_chg,
                },
            )

    # --- 4. full InChIKey match with different structure (no other relation) ----
    if same_full_ik and full_charges_equal:
        return verdict(
            ResolutionState.AMBIGUOUS_IDENTITY,
            base_obs + ([Observation.CONNECTIVITY_ONLY_MATCH] if query.get("full_connectivity") == candidate.full_connectivity else []),
            "same full InChIKey but different standardized structures; not treated as exact identity",
            {"query_smiles": q_full, "candidate_smiles": c_full},
        )

    # --- 5. skeleton match (tautomer candidates share the heavy-atom skeleton, not the
    # InChIKey connectivity block). This is candidate discovery, never equivalence. ------------
    full_skel = bool(query.get("full_skeleton_key") and query.get("full_skeleton_key") == candidate.skeleton_key)
    parent_skel = bool(query.get("parent_skeleton_key") and query.get("parent_skeleton_key") == candidate.parent_skeleton_key)
    if (parent_skel or full_skel) and full_charges_equal and q_full_unspec == 0 and c_full_unspec == 0:
        if q_parent and c_parent and element_skeleton_isomorphic(q_parent, c_parent):
            if q_taut and c_taut and q_taut == c_taut:
                if tautomer_relation_safe():
                    return verdict(
                        ResolutionState.TAUTOMER_DIFFERENCE,
                        base_obs + [
                            Observation.TAUTOMER_CANDIDATE,
                            Observation.CONNECTIVITY_ONLY_MATCH,
                        ],
                        "RDKit tautomer-candidate representations coincide and stereochemical information was preserved on both sides; tautomer equivalence is still not enabled as identity evidence",
                        tautomer_details(),
                    )
                return verdict(
                    ResolutionState.AMBIGUOUS_IDENTITY,
                    base_obs + [
                        Observation.TAUTOMER_CANDIDATE,
                        Observation.CONNECTIVITY_ONLY_MATCH,
                        Observation.TAUTOMER_STEREO_UNSAFE,
                    ],
                    "tautomer candidates coincide, but RDKit tautomer canonicalization lost or altered specified stereochemical information; no tautomer relationship is asserted",
                    tautomer_details(),
                )
            return verdict(
                ResolutionState.CONSTITUTION_ONLY_MATCH,
                base_obs + ([Observation.GRAPH_ISOMORPHIC] if parent_graph_iso else []) + tautomer_obs(),
                "same heavy-atom skeleton but connectivity block/inchi differs; only a constitutional candidate",
                {"query_smiles": q_full, "candidate_smiles": c_full},
            )

    # --- 6. connectivity block match only ---------------------------------
    same_full_conn = bool(query.get("full_connectivity") and query.get("full_connectivity") == candidate.full_connectivity)
    if same_full_conn or same_conn:
        return verdict(
            ResolutionState.CONSTITUTION_ONLY_MATCH,
            base_obs + [
                Observation.CONNECTIVITY_ONLY_MATCH,
                *( [Observation.FORMAL_CHARGE_DIFFERENCE] if q_full_chg != c_full_chg else [] ),
            ],
            "only the InChIKey connectivity block matches; structures differ",
            {
                "query_formal_charge": q_full_chg,
                "candidate_formal_charge": c_full_chg,
                "query_smiles": q_full,
                "candidate_smiles": c_full,
            },
        )

    return verdict(
        ResolutionState.NO_MATCH,
        [],
        "candidate retrieved by index bucket but no structural relation established",
    )


def _standardize_query(text: str, fmt: str = "auto") -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Parse and standardize query input, returning query dict or parse-failure dict."""
    raw_block = {"raw": text, "declared_format": fmt}
    try:
        full = standardize(text, fmt, keep_all_fragments=True, compute_tautomer=False)
    except ChemError as exc:
        return None, {**raw_block, "parse_error": exc.to_dict()}
    try:
        parent = (
            standardize(text, fmt, keep_all_fragments=False, compute_tautomer=False)
            if len(full.fragments) > 1
            else full
        )
    except ChemError as exc:
        return None, {**raw_block, "parse_error": exc.to_dict()}
    full_stereo = stereo_signature(full.canonical_smiles)
    parent_stereo = stereo_signature(parent.canonical_smiles)
    query = {
        **raw_block,
        "input_format": full.input_format,
        "parse_error": None,
        "full_smiles": full.canonical_smiles,
        "full_inchikey": full.inchikey,
        "full_connectivity": full.inchikey_skeleton,
        "full_formal_charge": int(full.formal_charge),
        "full_specified_stereo": int(full_stereo.get("specified_count", 0)),
        "full_unspecified_stereo": int(full_stereo.get("unspecified_count", 0)),
        "full_fragments": list(full.fragments),
        "full_skeleton_key": skeleton_key(full.canonical_smiles),
        "parent_skeleton_key": skeleton_key(parent.canonical_smiles),
        "removed_fragments": list(parent.removed_fragments),
        "parent_smiles": parent.canonical_smiles,
        "parent_inchikey": parent.inchikey,
        "parent_connectivity": parent.inchikey_skeleton,
        "parent_formal_charge": int(parent.formal_charge),
        "parent_specified_stereo": int(parent_stereo.get("specified_count", 0)),
        "parent_unspecified_stereo": int(parent_stereo.get("unspecified_count", 0)),
        "standardization_history": [t.to_dict() for t in full.transforms],
        "warnings": list(full.warnings),
        "parent_standardization_history": [t.to_dict() for t in parent.transforms] if parent is not full else [t.to_dict() for t in full.transforms],
    }
    return query, {"raw": text, "declared_format": fmt}


def _bucket_candidates(index: IdentityIndex, query: dict[str, Any]) -> list[str]:
    ids: set[str] = set()
    keys = {
        "parent_inchikey": query.get("parent_inchikey"),
        "parent_connectivity": query.get("parent_connectivity"),
        "full_inchikey": query.get("full_inchikey"),
        "full_connectivity": query.get("full_connectivity"),
        "parent_smiles": query.get("parent_smiles"),
        "full_smiles": query.get("full_smiles"),
        "parent_skeleton_key": query.get("parent_skeleton_key"),
        "full_skeleton_key": query.get("full_skeleton_key"),
    }
    ids.update(index.candidate_ids(keys))
    return sorted(ids)


def resolve_structure(
    text: str,
    index: IdentityIndex,
    *,
    fmt: str = "auto",
    include_related: bool = True,
) -> ResolutionResult:
    """Resolve a structure input against the indexed candidate population."""
    query, raw_block = _standardize_query(text, fmt)
    if query is None:
        return ResolutionResult(
            query=raw_block,
            state=ResolutionState.PARSE_FAILED.value,
            abstained=True,
            abstention_reason="input structure could not be parsed or standardized; no lookup attempted",
            notes=("parse failures are explicit; no external lookup or InChIKey-only resolution is attempted",),
        )

    candidates = _bucket_candidates(index, query)
    exact: list[CandidateVerdict] = []
    related: list[CandidateVerdict] = []
    conflict_verdicts: list[CandidateVerdict] = []
    for cid in candidates:
        entry = index.get(cid)
        if entry is None:
            continue
        if entry.status in ("SOURCE_STRUCTURE_CONFLICT", "SOURCE_PARENT_CONFLICT"):
            state = (
                ResolutionState.SOURCE_STRUCTURE_CONFLICT
                if entry.status == "SOURCE_STRUCTURE_CONFLICT"
                else ResolutionState.SOURCE_PARENT_CONFLICT
            )
            conflict_verdicts.append(
                CandidateVerdict(
                    candidate_id=cid,
                    resolution_state=state,
                    observations=(Observation.CONNECTIVITY_ONLY_MATCH,),
                    reason=(
                        "source molecule has conflicting observed source variants; indexed identity "
                        "cannot be established safely and the molecule is never treated as exact"
                    ),
                    details={
                        "status": entry.status,
                        "structure_variants": list(entry.structure_variants),
                        "parent_variants": list(entry.parent_variants),
                    },
                )
            )
            continue
        if entry.status != "OK":
            continue
        verdict = _classify_pair(query, entry)
        if verdict.resolution_state is ResolutionState.EXACT_IDENTITY:
            exact.append(verdict)
        elif verdict.resolution_state is not ResolutionState.NO_MATCH:
            # Collect every related candidate BEFORE deciding what to display.
            # ``include_related`` is a presentation flag; it must never alter the
            # resolution state or abstention derived from these verdicts (G-01).
            related.append(verdict)

    query_out = dict(query)
    query_out["candidate_ids_considered"] = candidates

    # Source-conflict candidates are never exact. If any candidate molecule ID has conflicting
    # source variants, the resolver abstains at top level (no exact identity is asserted), even
    # if some other candidate ID has an exact match; the latter is still listed for transparency.
    related = list(conflict_verdicts) + list(related)

    def _present(result: ResolutionResult) -> ResolutionResult:
        """Apply the display-only related filter after state/abstention are computed."""
        if include_related or not result.related_candidates:
            return result
        omitted = len(result.related_candidates)
        return replace(
            result,
            related_candidates=(),
            notes=tuple(result.notes) + (
                f"{omitted} related candidate(s) were considered but hidden by include_related=False; "
                "resolution state and abstention are unchanged",
            ),
        )

    if conflict_verdicts:
        combined = related
        states = sorted({v.resolution_state.value for v in combined})
        if len(combined) == 1 and not exact:
            single = combined[0]
            return _present(ResolutionResult(
                query=query_out,
                exact_matches=(),
                related_candidates=(single,),
                state=single.resolution_state.value,
                abstained=True,
                abstention_reason=single.reason,
                notes=("source conflict entries are never exact; all variants are preserved in the index",),
            ))
        return _present(ResolutionResult(
            query=query_out,
            exact_matches=tuple(exact),
            related_candidates=tuple(combined),
            state=ResolutionState.AMBIGUOUS_IDENTITY.value,
            abstained=True,
            abstention_reason=(
                f"{len(combined)} related candidates including source-conflict entries with states "
                f"{states}; no single identity is asserted"
            ),
            notes=(
                "source conflict entries are never exact; all variants are preserved in the index",
                "exact matches for other molecule IDs are listed but not asserted as the sole identity while a source conflict is present",
            ),
        ))
    if exact:
        # Multiple exact candidates are all retained (never collapsed to one).
        state = ResolutionState.EXACT_IDENTITY.value
        abstained = False
        reason = None
        notes = []
        if len(exact) > 1:
            notes.append("multiple source molecule IDs have the same exact standardized structure; all are listed separately")
        if conflict_verdicts:
            notes.append("source-conflict candidates are listed separately and are never merged into exact identity")
        notes = tuple(notes)
        return _present(ResolutionResult(
            query=query_out,
            exact_matches=tuple(exact),
            related_candidates=tuple(related),
            state=state,
            abstained=abstained,
            abstention_reason=reason,
            notes=notes,
        ))

    if related:
        # Multiple candidates or a single non-exact state are listed separately. The top-level
        # state is the single candidate's state when there is exactly one; otherwise ambiguity is
        # explicit and no single identity is asserted.
        abstain_states = {
            ResolutionState.STEREO_UNSPECIFIED_MATCH,
            ResolutionState.TAUTOMER_DIFFERENCE,
            ResolutionState.AMBIGUOUS_IDENTITY,
            ResolutionState.CONSTITUTION_ONLY_MATCH,
            ResolutionState.SOURCE_STRUCTURE_CONFLICT,
            ResolutionState.SOURCE_PARENT_CONFLICT,
        }
        if len(related) == 1:
            single = related[0]
            abstained = single.resolution_state in abstain_states
            return _present(ResolutionResult(
                query=query_out,
                exact_matches=(),
                related_candidates=(single,),
                state=single.resolution_state.value,
                abstained=abstained,
                abstention_reason=single.reason if abstained else None,
                notes=(),
            ))
        states = sorted({v.resolution_state.value for v in related})
        abstained = True
        return _present(ResolutionResult(
            query=query_out,
            exact_matches=(),
            related_candidates=tuple(related),
            state=ResolutionState.AMBIGUOUS_IDENTITY.value,
            abstained=abstained,
            abstention_reason=(
                f"{len(related)} related candidates with states {states}; no single identity is asserted"
            ),
            notes=("all related candidates are listed separately; none is merged into an exact identity",),
        ))

    return ResolutionResult(
        query=query_out,
        state=ResolutionState.NO_MATCH.value,
        abstained=False,
        abstention_reason=None,
        notes=("no match was found within this indexed extraction population; this is not evidence of inactivity",),
    )


def resolve_source_molecule_id(molecule_id: str, index: IdentityIndex) -> dict[str, Any]:
    """Resolve by explicit source molecule ID, including missing-structure records.

    Used for ``SOURCE_STRUCTURE_UNAVAILABLE``: the record exists, but no structure is available,
    so structure-based identity matching is impossible and must abstain.
    """
    entry = index.get(molecule_id)
    if entry is None:
        return {
            "molecule_id": molecule_id,
            "state": ResolutionState.NOT_FOUND.value,
            "abstained": True,
            "abstention_reason": "molecule ID is not present in the frozen extraction population",
            "molecule": None,
        }
    if entry.status == "SOURCE_STRUCTURE_CONFLICT":
        return {
            "molecule_id": molecule_id,
            "state": ResolutionState.SOURCE_STRUCTURE_CONFLICT.value,
            "abstained": True,
            "abstention_reason": "source molecule has conflicting canonical_smiles variants in the frozen cache",
            "resolution_state": entry.status,
            "molecule": entry.to_dict(),
        }
    if entry.status == "SOURCE_PARENT_CONFLICT":
        return {
            "molecule_id": molecule_id,
            "state": ResolutionState.SOURCE_PARENT_CONFLICT.value,
            "abstained": True,
            "abstention_reason": "source molecule has conflicting parent_molecule_chembl_id variants in the frozen cache",
            "resolution_state": entry.status,
            "molecule": entry.to_dict(),
        }
    if entry.status == "SOURCE_STRUCTURE_UNAVAILABLE":
        return {
            "molecule_id": molecule_id,
            "state": ResolutionState.SOURCE_STRUCTURE_UNAVAILABLE.value,
            "abstained": True,
            "abstention_reason": "source molecule ID exists but has no canonical structure in the frozen cache",
            "resolution_state": entry.status,
            "molecule": entry.to_dict(),
        }
    if entry.status == "PARSE_OR_STANDARDIZE_FAILED":
        return {
            "molecule_id": molecule_id,
            "state": ResolutionState.PARSE_FAILED.value,
            "abstained": True,
            "abstention_reason": f"source structure failed standardization: {entry.error_code}",
            "resolution_state": entry.status,
            "molecule": entry.to_dict(),
        }
    return {
        "molecule_id": molecule_id,
        "state": "SOURCE_MOLECULE_RECORD",
        "abstained": False,
        "abstention_reason": None,
        "molecule": entry.to_dict(),
    }
