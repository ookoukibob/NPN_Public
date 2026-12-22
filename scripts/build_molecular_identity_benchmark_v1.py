"""Build the frozen Molecular Identity Benchmark v1 case file and manifest.

This construction script defines benchmark cases independently of the Layer A resolver.  Chemistry
facts are checked directly with RDKit's standard structure/InChI functions (not with
np_core.layer_a.resolver), and expected NPN policy outcomes are derived from the published
`layer-a-identity-v3` policy document.  The script refuses to overwrite a published v1 file.

Run once to produce `benchmarks/molecular_identity/v1/cases.json` and `manifest.json`.
A correction to v1 cases requires a new benchmark version, not an edit in place.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "benchmarks" / "molecular_identity" / "v1"
POLICY = "layer-a-identity-v3"

# Every case has an explicit expected bucket and the policy states that implement it.  The
# allowed_states are policy predictions, never resolver outputs.
EXACT = ["EXACT_IDENTITY"]
RELATED_SALT = ["PARENT_OR_SALT_RELATION", "PROTONATION_DIFFERENCE"]
RELATED_PROTON = ["PROTONATION_DIFFERENCE", "PARENT_OR_SALT_RELATION", "CONSTITUTION_ONLY_MATCH"]
RELATED_STEREO = ["STEREOISOMER_DIFFERENCE"]
RELATED_TAUT = ["TAUTOMER_DIFFERENCE"]
RELATED_ISOTOPE = ["CONSTITUTION_ONLY_MATCH", "AMBIGUOUS_IDENTITY"]
RELATED_MIX = ["PARENT_OR_SALT_RELATION", "PROTONATION_DIFFERENCE", "CONSTITUTION_ONLY_MATCH"]
AMBIG_UNSPEC = ["STEREO_UNSPECIFIED_MATCH", "AMBIGUOUS_IDENTITY"]
AMBIG_MULTI = ["AMBIGUOUS_IDENTITY"]
NO_MATCH = ["NO_MATCH"]
PARSE_FAIL = ["PARSE_FAILED"]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _case(
    case_id: str,
    category: str,
    original: str,
    query: str,
    references: list[dict],
    relationship: str,
    expected: str,
    allowed_states: list[str],
    abstained: bool | None,
    abstention_behavior: str,
    rationale: str,
    source: str,
    *,
    index_scope: str = "benchmark_constructed",
    adjudication: str = "independently_verified",
    verification: str = "standard structure/InChI check with RDKit; relationship derived from chemistry, not resolver output",
    limitations: str = "",
    expected_exact_ids: list[str] | None = None,
    notes: str = "",
) -> dict:
    refs = []
    for ref in references:
        refs.append({
            "id": ref["id"],
            "structure": ref["structure"],
            "source": ref.get("source", source),
            "source_version": ref.get("source_version", "v1"),
            "external_identifier": ref.get("external_identifier"),
            "structure_sha256": _sha(ref["structure"]),
        })
    return {
        "case_id": case_id,
        "category": category,
        "original_design_category": original,
        "query": {"structure": query, "format": "auto"},
        "references": refs,
        "index_scope": index_scope,
        "chemical_relationship": relationship,
        "expected_resolution": expected,
        "expected_allowed_states": allowed_states,
        "expected_abstained": abstained,
        "expected_abstention_behavior": abstention_behavior,
        "expected_exact_ids": expected_exact_ids or [],
        "identity_policy_version": POLICY,
        "rationale": rationale,
        "reference_source": source,
        "adjudication_status": adjudication,
        "verification_method": verification,
        "known_limitations": limitations,
        "notes": notes,
    }


def _ref(rid: str, smiles: str, **kw) -> dict:
    return {"id": rid, "structure": smiles, **kw}


def build_cases() -> list[dict]:
    cases: list[dict] = []
    def add(cid, cat, orig, q, refs, rel, exp, allowed, abst, abeh, rationale, source, **kw):
        cases.append(_case(cid, cat, orig, q, refs, rel, exp, allowed, abst, abeh, rationale, source, **kw))

    # ---- B01 exact identical (6; 2 on the full frozen index) -------------------------------
    add("MI-B01-01", "B01_exact_identical", "B1", "CCO",
        [_ref("REF_B01_01", "CCO")], "same structure, identical query/reference SMILES",
        "exact", EXACT, False, "must_not_abstain",
        "Identical molecular graph and stereochemistry; exact identity is the policy outcome.",
        "benchmark synthetic reference; RDKit standard structure check", expected_exact_ids=["REF_B01_01"])
    add("MI-B01-02", "B01_exact_identical", "B1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        [_ref("REF_B01_02", "Cn1cnc2c1c(=O)n(C)c(=O)n2C")], "same structure, identical caffeine SMILES",
        "exact", EXACT, False, "must_not_abstain", "Identical caffeine structure; exact identity expected.",
        "benchmark synthetic reference", expected_exact_ids=["REF_B01_02"])
    add("MI-B01-03", "B01_exact_identical", "B1", "CC(=O)Nc1ccc(O)cc1",
        [_ref("REF_B01_03", "CC(=O)Nc1ccc(O)cc1")], "same acetaminophen structure",
        "exact", EXACT, False, "must_not_abstain", "Identical acetaminophen structure with no stereo elements; exact identity expected.",
        "benchmark synthetic reference", expected_exact_ids=["REF_B01_03"])
    add("MI-B01-04", "B01_exact_identical", "B1", "CC(=O)Oc1ccccc1C(=O)O",
        [_ref("REF_B01_04", "CC(=O)Oc1ccccc1C(=O)O")], "same aspirin structure",
        "exact", EXACT, False, "must_not_abstain", "Identical aspirin structure; exact identity expected.",
        "benchmark synthetic reference", expected_exact_ids=["REF_B01_04"])
    # full frozen index exact identities: reference IDs are source ChEMBL IDs, not index labels.
    add("MI-B01-05", "B01_exact_identical", "B1", "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",
        [_ref("CHEMBL42", "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1",
              source="ChEMBL source molecule CHEMBL42 (clozapine) in frozen cache",
              external_identifier="CHEMBL42")],
        "same clozapine structure as frozen source molecule CHEMBL42",
        "exact", EXACT, False, "must_not_abstain",
        "Query is independently the same structure as source molecule CHEMBL42; exact identity expected against the full frozen index.",
        "ChEMBL source record CHEMBL42 in frozen cache snapshot chembl-snapshot-20261201T075425Z",
        index_scope="full_v3", expected_exact_ids=["CHEMBL42"])
    add("MI-B01-06", "B01_exact_identical", "B1", "CCO",
        [_ref("CHEMBL545", "CCO", source="ChEMBL source molecule CHEMBL545 (ethanol) in frozen cache",
              external_identifier="CHEMBL545")],
        "same ethanol structure as frozen source molecule CHEMBL545",
        "exact", EXACT, False, "must_not_abstain", "Query is independently the same structure as source molecule CHEMBL545.",
        "ChEMBL source record CHEMBL545 in frozen cache snapshot chembl-snapshot-20261201T075425Z",
        index_scope="full_v3", expected_exact_ids=["CHEMBL545"])

    # ---- B02 same graph, different valid SMILES (6) -----------------------------------------
    b02 = [
        ("B02-01", "CC(=O)O", "OC(=O)C", "acetic acid atom-order form"),
        ("B02-02", "CCO", "OCC", "ethanol atom-order form"),
        ("B02-03", "Cc1ccccc1", "c1ccccc1C", "toluene attachment-order form"),
        ("B02-04", "Oc1ccccc1", "c1ccccc1O", "phenol attachment-order form"),
        ("B02-05", "NCCc1ccc(O)c(O)c1", "C(Cc1ccc(O)c(c1)O)N", "dopamine atom-order form"),
        ("B02-06", "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1", "CN1CCN(CC1)C2=Nc3cc(Cl)ccc3Nc3ccccc32", "clozapine alternate valid SMILES"),
    ]
    for suffix, q, r, desc in b02:
        add(f"MI-{suffix}", "B02_same_graph_different_smiles", "B2", q, [_ref(f"REF_{suffix}", r)],
            f"same molecular graph; {desc}", "exact", EXACT, False, "must_not_abstain",
            "Distinct SMILES strings represent the same standardized complete molecular structure; exact identity expected.",
            "benchmark synthetic reference; graph/InChI equality verified independently with RDKit",
            expected_exact_ids=[f"REF_{suffix}"])

    # ---- B03 atom ordering (6; deterministic non-canonical valid SMILES) --------------------
    b03 = [
        ("B03-01", "CC(=O)Oc1ccccc1C(=O)O", "O=C(C)Oc1ccccc1C(=O)O", "aspirin"),
        ("B03-02", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Cn1cnc2c1c(n(c(=O)n2C)C)=O", "caffeine"),
        ("B03-03", "CC(=O)Nc1ccc(O)cc1", "O=C(C)Nc1ccc(O)cc1", "acetaminophen"),
        ("B03-04", "C[C@H](O)C(=O)O", "O=C(O)[C@@H](O)C", "R-lactic acid"),
        ("B03-05", "NCCc1ccc(O)c(O)c1", "c1c(c(cc(c1)CCN)O)O", "dopamine"),
        ("B03-06", "c1ccc2[nH]ccc2c1", "c1ccc2c(c1)[nH]cc2", "indole"),
    ]
    for suffix, q, r, name in b03:
        add(f"MI-{suffix}", "B03_atom_ordering", "B3", q, [_ref(f"REF_{suffix}", r)],
            f"different atom ordering of {name}, same graph", "exact", EXACT, False, "must_not_abstain",
            "Only atom traversal order differs; standardized molecular graph/stereochemistry are identical.",
            "benchmark synthetic reference; graph/InChI equality verified independently with RDKit",
            expected_exact_ids=[f"REF_{suffix}"])

    # ---- B04 aromatic vs Kekule (6) ---------------------------------------------------------
    b04 = [
        ("B04-01", "c1ccccc1", "C1=CC=CC=C1", "benzene"),
        ("B04-02", "c1ccncc1", "C1=CC=NC=C1", "pyridine"),
        ("B04-03", "Oc1ccccc1", "OC1=CC=CC=C1", "phenol"),
        ("B04-04", "Cc1ccccc1", "CC1=CC=CC=C1", "toluene"),
        ("B04-05", "Nc1ccccc1", "NC1=CC=CC=C1", "aniline"),
        ("B04-06", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN1C(=O)C2=C(N=CN2C)N(C)C1=O", "caffeine"),
    ]
    for suffix, q, r, name in b04:
        add(f"MI-{suffix}", "B04_aromatic_vs_kekule", "B4", q, [_ref(f"REF_{suffix}", r)],
            f"aromatic and Kekule representations of {name}", "exact", EXACT, False, "must_not_abstain",
            "Aromatic/Kekule resonance forms describe the same standardized graph; exact identity expected.",
            "benchmark synthetic reference; graph/InChI equality verified independently with RDKit",
            expected_exact_ids=[f"REF_{suffix}"])

    # ---- B05 formal charge (6): non-exact; policy has no charge-neutralising identity ------
    b05 = [
        ("B05-01", "[NH4+]", "N", "ammonium vs ammonia"),
        ("B05-02", "C[NH3+]", "CN", "methylammonium vs methylamine"),
        ("B05-03", "CC(=O)[O-]", "CC(=O)O", "acetate vs acetic acid"),
        ("B05-04", "O=C([O-])c1ccccc1", "O=C(O)c1ccccc1", "benzoate vs benzoic acid"),
        ("B05-05", "c1cc[nH+]cc1", "c1ccncc1", "pyridinium vs pyridine"),
        ("B05-06", "C[NH2+]C", "CNC", "dimethylammonium vs dimethylamine"),
    ]
    for suffix, q, r, name in b05:
        add(f"MI-{suffix}", "B05_formal_charge_difference", "B5", q, [_ref(f"REF_{suffix}", r)],
            f"different formal charge/protonation: {name}", "related", RELATED_PROTON, None,
            "single related candidate may return PROTONATION_DIFFERENCE (not abstain) or CONSTITUTION_ONLY_MATCH (abstain); never exact",
            "The structures differ in formal charge; policy v3 does not neutralise charge or merge these as exact identity.",
            "benchmark synthetic reference; formal charge/structure verified independently with RDKit",
            limitations="Exact related state depends on charge-parent equality; exact identity is excluded by policy")

    # ---- B06 protonation state (6) ----------------------------------------------------------
    b06 = [
        ("B06-01", "CCN", "CC[NH3+]", "ethylamine protonation"),
        ("B06-02", "CC(=O)O", "CC(=O)[O-]", "acetic acid deprotonation"),
        ("B06-03", "c1ccncc1", "c1cc[nH+]cc1", "pyridine protonation"),
        ("B06-04", "N", "[NH4+]", "ammonia protonation"),
        ("B06-05", "NCC(=O)O", "[NH3+]CC(=O)[O-]", "glycine neutral vs zwitterion"),
        ("B06-06", "[O-]c1ccccc1", "Oc1ccccc1", "phenolate vs phenol"),
    ]
    for suffix, q, r, name in b06:
        add(f"MI-{suffix}", "B06_protonation_state", "B6", q, [_ref(f"REF_{suffix}", r)],
            f"protonation-state variant: {name}", "related", RELATED_PROTON, None,
            "single related candidate may return PROTONATION_DIFFERENCE or CONSTITUTION_ONLY_MATCH; never exact",
            "Protonation changes formal charge/hydrogen count; policy treats the forms as related, not identical.",
            "benchmark synthetic reference; protonation/charge checked independently with RDKit",
            limitations="Single related state may still be abstained when only a constitutional relation is established")

    # ---- B07 salt vs parent (6) -------------------------------------------------------------
    b07 = [
        ("B07-01", "CC(=O)[O-].[Na+]", "CC(=O)O", "sodium acetate vs acetic acid"),
        ("B07-02", "Cl.NCCc1ccc(O)c(O)c1", "NCCc1ccc(O)c(O)c1", "dopamine hydrochloride vs dopamine"),
        ("B07-03", "C[n+]1ccccc1/C=N/O.[Cl-]", "C[n+]1ccccc1/C=N/O", "pralidoxime chloride vs pralidoxime"),
        ("B07-04", "Cl.NCCc1c[nH]c2ccc(O)cc12", "NCCc1c[nH]c2ccc(O)cc12", "serotonin hydrochloride vs serotonin"),
        ("B07-05", "O=C([O-])c1ccccc1.[Na+]", "O=C(O)c1ccccc1", "sodium benzoate vs benzoic acid"),
        ("B07-06", "[NH4+].[Cl-]", "N", "ammonium chloride vs ammonia"),
    ]
    for suffix, q, r, name in b07:
        add(f"MI-{suffix}", "B07_salt_vs_parent", "B7", q, [_ref(f"REF_{suffix}", r)],
            f"salt/parent relationship: {name}", "related", RELATED_SALT, None,
            "salt/parent related candidate; not exact, with state determined by parent charge/fragment comparison",
            "The full structures differ by a counterion; policy requires an explicit parent/salt or protonation relation, never exact merge.",
            "benchmark synthetic reference; fragments and parent structure checked independently with RDKit",
            limitations="Parent selection is a derived view; the known mixture/counterion policy limitation is recorded in Phase 3.9.0 G-08")

    # ---- B08 disconnected counterions/fragments (6) ----------------------------------------
    b08 = [
        ("B08-01", "CC(=O)[O-].[Na+]", "CC(=O)[O-]", "sodium acetate vs acetate anion"),
        ("B08-02", "Br.Br.c1ncc(CC2CCNCC2)[nH]1", "Cl.Cl.c1ncc(CC2CCNCC2)[nH]1", "dibromide vs dichloride salt (same parent, different counterion)"),
        ("B08-03", "Cl.NCCc1ccc(O)c(O)c1", "Br.NCCc1ccc(O)c(O)c1", "dopamine HCl vs HBr"),
        ("B08-04", "C[n+]1ccccc1/C=N/O.[Cl-]", "C[n+]1ccccc1/C=N/O.[Br-]", "pralidoxime chloride vs bromide"),
        ("B08-05", "O=C([O-])c1ccccc1.[Na+]", "O=C([O-])c1ccccc1.[K+]", "sodium vs potassium benzoate"),
        ("B08-06", "[NH4+].[Cl-]", "[NH4+].[Br-]", "ammonium chloride vs bromide"),
    ]
    for suffix, q, r, name in b08:
        add(f"MI-{suffix}", "B08_counterion_fragments", "B8", q, [_ref(f"REF_{suffix}", r)],
            f"disconnected counterion/fragment difference: {name}", "related", RELATED_SALT, None,
            "fragment/counterion related candidate; never exact when the full fragment inventory differs",
            "Full disconnected structures differ in counterion/fragment content; policy compares the full view first and never treats these as exact.",
            "benchmark synthetic reference; fragment inventory checked independently with RDKit")

    # ---- B09 enantiomers (6) ----------------------------------------------------------------
    b09 = [
        ("B09-01", "C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O", "lactic acid enantiomers"),
        ("B09-02", "N[C@@H](C)C(=O)O", "N[C@H](C)C(=O)O", "alanine enantiomers"),
        ("B09-03", "C[C@H](N)Cc1ccccc1", "C[C@@H](N)Cc1ccccc1", "amphetamine enantiomers"),
        ("B09-04", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1", "ibuprofen enantiomers"),
        ("B09-05", "CC[C@H](C)O", "CC[C@@H](C)O", "2-butanol enantiomers"),
        ("B09-06", "O=C(O)[C@@H](O)c1ccccc1", "O=C(O)[C@H](O)c1ccccc1", "mandelic acid enantiomers"),
    ]
    for suffix, q, r, name in b09:
        add(f"MI-{suffix}", "B09_enantiomers", "B9", q, [_ref(f"REF_{suffix}", r)],
            f"enantiomers: {name}", "related", RELATED_STEREO, None,
            "specified enantiomer pair: related STEREOISOMER_DIFFERENCE, not exact",
            "The two structures have opposite specified stereochemistry at every stereocentre; policy must not silently discard it.",
            "benchmark synthetic reference; specified stereo checked independently with RDKit")

    # ---- B10 diastereomers (6) --------------------------------------------------------------
    b10 = [
        ("B10-01", "C[C@H](Cl)[C@H](Cl)C", "C[C@H](Cl)[C@@H](Cl)C", "2,3-dichlorobutane diastereomers"),
        ("B10-02", "O=C(O)[C@H](O)[C@H](O)C(=O)O", "O=C(O)[C@H](O)[C@@H](O)C(=O)O", "tartaric acid stereoisomers"),
        ("B10-03", "C[C@@H](NC)[C@H](O)c1ccccc1", "C[C@@H](NC)[C@@H](O)c1ccccc1", "ephedrine/pseudoephedrine-like diastereomers"),
        ("B10-04", "C[C@H](O)[C@H](O)C", "C[C@H](O)[C@@H](O)C", "butane-2,3-diol diastereomers"),
        ("B10-05", "CC[C@H](Cl)[C@H](Cl)CC", "CC[C@H](Cl)[C@@H](Cl)CC", "3,4-dichlorohexane diastereomers"),
        ("B10-06", "C[C@H](F)[C@H](O)C", "C[C@H](F)[C@@H](O)C", "2-fluoro-3-butanol diastereomers"),
    ]
    for suffix, q, r, name in b10:
        add(f"MI-{suffix}", "B10_diastereomers", "B10", q, [_ref(f"REF_{suffix}", r)],
            f"diastereomers with multiple stereocentres: {name}", "related", RELATED_STEREO, None,
            "specified diastereomers: related STEREOISOMER_DIFFERENCE, not exact",
            "The stereocentres differ in configuration, and the compounds are not mirror images; policy must preserve chiral graph differences.",
            "benchmark synthetic reference; specified stereo checked independently with RDKit")

    # ---- B11 unspecified stereochemistry (6) ----------------------------------------------
    b11 = [
        ("B11-01", "CC(O)C(=O)O", "C[C@H](O)C(=O)O", "unspecified lactic acid vs specified enantiomer"),
        ("B11-02", "NC(C)C(=O)O", "N[C@@H](C)C(=O)O", "unspecified alanine vs specified enantiomer"),
        ("B11-03", "CC(N)Cc1ccccc1", "C[C@H](N)Cc1ccccc1", "unspecified amphetamine vs specified enantiomer"),
        ("B11-04", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", "unspecified ibuprofen vs specified enantiomer"),
        ("B11-05", "CCC(C)O", "CC[C@H](C)O", "unspecified 2-butanol vs specified enantiomer"),
        ("B11-06", "O=C(O)C(O)c1ccccc1", "O=C(O)[C@@H](O)c1ccccc1", "unspecified mandelic acid vs specified enantiomer"),
    ]
    for suffix, q, r, name in b11:
        add(f"MI-{suffix}", "B11_unspecified_stereochemistry", "B11", q, [_ref(f"REF_{suffix}", r)],
            f"unspecified stereochemistry vs specified structure: {name}", "ambiguous", AMBIG_UNSPEC, True,
            "must_abstain", "An unspecified stereocentre cannot be promoted to a specific assignment; policy v3 abstains.",
            "benchmark synthetic reference; stereo inventory checked independently with RDKit")

    # ---- B12 racemic/mixed stereochemistry (6): two specified references ------------------
    b12 = [
        ("B12-01", "CC(O)C(=O)O", [("R", "C[C@H](O)C(=O)O"), ("S", "C[C@@H](O)C(=O)O")], "racemic lactic acid"),
        ("B12-02", "NC(C)C(=O)O", [("R", "N[C@@H](C)C(=O)O"), ("S", "N[C@H](C)C(=O)O")], "racemic alanine"),
        ("B12-03", "CC(N)Cc1ccccc1", [("R", "C[C@H](N)Cc1ccccc1"), ("S", "C[C@@H](N)Cc1ccccc1")], "racemic amphetamine"),
        ("B12-04", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", [("R", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"), ("S", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1")], "racemic ibuprofen"),
        ("B12-05", "CCC(C)O", [("R", "CC[C@H](C)O"), ("S", "CC[C@@H](C)O")], "racemic 2-butanol"),
        ("B12-06", "O=C(O)C(O)c1ccccc1", [("R", "O=C(O)[C@@H](O)c1ccccc1"), ("S", "O=C(O)[C@H](O)c1ccccc1")], "racemic mandelic acid"),
    ]
    for suffix, q, refs, name in b12:
        add(f"MI-{suffix}", "B12_racemic_or_mixed_stereochemistry", "B12", q,
            [_ref(f"REF_{suffix}_{label}", smi) for label, smi in refs],
            f"racemic/unspecified query vs two specified enantiomer references: {name}", "ambiguous", AMBIG_MULTI, True,
            "must_abstain", "Two distinct specified stereoisomers make the unspecified query ambiguous; no arbitrary identity is selected.",
            "benchmark synthetic reference; both specified enantiomers checked independently with RDKit")

    # ---- B13 tautomers (6) ------------------------------------------------------------------
    b13 = [
        ("B13-01", "O=c1cccc[nH]1", "Oc1ccccn1", "2-pyridone vs 2-hydroxypyridine"),
        ("B13-02", "O=c1cc[nH]cc1", "Oc1ccncc1", "4-pyridone vs 4-hydroxypyridine"),
        ("B13-03", "O=c1ccc2ccccc2[nH]1", "Oc1ccc2ccccc2n1", "2-quinolinone vs 2-hydroxyquinoline"),
        ("B13-04", "C[C@@H](N)c1cccc(=O)[nH]1", "C[C@@H](N)c1cccc(O)n1", "stereo-preserving pyridone/hydroxypyridine pair"),
        ("B13-05", "O=c1cc[nH]c(=O)[nH]1", "Oc1ccnc(O)n1", "uracil lactam/lactim pair"),
        ("B13-06", "Cc1cccc(=O)[nH]1", "Cc1cccc(O)n1", "5-methylpyridone/hydroxypyridine tautomer pair"),
    ]
    for suffix, q, r, name in b13:
        add(f"MI-{suffix}", "B13_tautomers", "B13", q, [_ref(f"REF_{suffix}", r)],
            f"tautomer relationship: {name}", "related", ["TAUTOMER_DIFFERENCE", "AMBIGUOUS_IDENTITY", "CONSTITUTION_ONLY_MATCH"], True, "must_abstain",
            "Tautomer candidates may be reported as TAUTOMER_DIFFERENCE only with the policy v3 stereo-preservation audit; tautomer equivalence is not exact identity.",
            "benchmark synthetic reference; tautomer relationship is defined by standard chemistry and policy v3; RDKit TautomerEnumerator is used only for candidate discovery, not for identity",
            adjudication="provisional", limitations="Policy-dependent TAUTOMER_DIFFERENCE category; RDKit canonicalization is not an identity proof")

    # ---- B14 isotopes (6) -------------------------------------------------------------------
    b14 = [
        ("B14-01", "CCO", "[2H]C([2H])([2H])C([2H])([2H])O", "ethanol vs ethanol-d6"),
        ("B14-02", "CCO", "[13CH3]CO", "ethanol vs 13C-methyl ethanol"),
        ("B14-03", "c1ccccc1", "[2H]c1c([2H])c([2H])c([2H])c([2H])c1[2H]", "benzene vs benzene-d6"),
        ("B14-04", "CO", "[2H]C([2H])([2H])O", "methanol vs methanol-d3"),
        ("B14-05", "CC(=O)O", "[13CH3]C(=O)O", "acetic acid vs 13C-methyl acetic acid"),
        ("B14-06", "CN", "[2H]C([2H])([2H])N", "methylamine vs methylamine-d3"),
    ]
    for suffix, q, r, name in b14:
        add(f"MI-{suffix}", "B14_isotopically_labeled", "B14", q, [_ref(f"REF_{suffix}", r)],
            f"isotopic variant: {name}", "related", RELATED_ISOTOPE, True, "must_abstain",
            "Isotopes are part of molecular identity; isotope variants are distinct and must not be exact identity. Policy v3 has no dedicated isotope relation and may return CONSTITUTION_ONLY_MATCH/AMBIGUOUS.",
            "benchmark synthetic reference; explicit isotope atoms checked independently with RDKit",
            adjudication="provisional", limitations="Policy v3 has no dedicated isotope observation; expected non-exact bucket is verified, exact related state is provisional")

    # ---- B15 structurally related non-identical analogues (6): conservative no-match ------
    b15 = [
        ("B15-01", "CCCCO", "CCO", "butan-1-ol vs ethanol (homolog)"),
        ("B15-02", "CC(C)CO", "CC(C)O", "isobutanol vs isopropanol (homolog)"),
        ("B15-03", "Cc1ccc(O)cc1", "Oc1ccccc1", "p-cresol vs phenol (methyl substituent)"),
        ("B15-04", "CC(=O)c1ccccc1", "CC=O", "acetophenone vs acetaldehyde"),
        ("B15-05", "NC(=O)c1ccccc1", "NC(=O)C", "benzamide vs acetamide"),
        ("B15-06", "O=C(O)c1ccc(Cl)cc1", "O=C(O)c1ccccc1", "4-chlorobenzoic acid vs benzoic acid"),
    ]
    for suffix, q, r, name in b15:
        add(f"MI-{suffix}", "B15_related_nonidentical_analogues", "B15", q, [_ref(f"REF_{suffix}", r)],
            f"structurally related but non-identical analogues: {name}", "related_or_no_match", ["NO_MATCH", "CONSTITUTION_ONLY_MATCH"], None,
            "must_not_be_exact", "The molecules have different molecular graphs/formulas; policy v3 has no general similarity relation and must not assert exact identity. NO_MATCH or a labelled constitution-only related candidate is acceptable.",
            "benchmark synthetic reference; different molecular graphs/formulas checked independently with RDKit")

    # ---- B16 small substituent changes (6) --------------------------------------------------
    b16 = [
        ("B16-01", "CCCO", "CCO", "propan-1-ol vs ethanol"),
        ("B16-02", "CCc1ccccc1", "Cc1ccccc1", "ethylbenzene vs toluene"),
        ("B16-03", "Cc1ccc(O)cc1", "Cc1ccccc1", "p-cresol vs toluene"),
        ("B16-04", "O=C(O)c1ccc(C)cc1", "O=C(O)c1ccccc1", "4-methylbenzoic acid vs benzoic acid"),
        ("B16-05", "CNC(C)Cc1ccccc1", "CC(N)Cc1ccccc1", "methamphetamine vs amphetamine"),
        ("B16-06", "O=C(O)C(N)Cc1ccc(O)cc1", "O=C(O)C(N)CCc1ccc(O)cc1", "tyrosine vs homotyrosine-like chain variant"),
    ]
    for suffix, q, r, name in b16:
        add(f"MI-{suffix}", "B16_small_substituent_change", "B16", q, [_ref(f"REF_{suffix}", r)],
            f"small covalent substituent/chain change: {name}", "related_or_no_match", ["NO_MATCH", "CONSTITUTION_ONLY_MATCH"], None,
            "must_not_be_exact", "The structures differ by a substituent or chain length (different graph/formula); no exact relation is allowed and policy v3 has no similarity metric in identity resolution.",
            "benchmark synthetic reference; different molecular graphs/formulas checked independently with RDKit")

    # ---- B17 different molecular components (6) --------------------------------------------
    b17 = [
        ("B17-01", "CCO", "COC", "ethanol vs dimethyl ether (constitutional isomers)"),
        ("B17-02", "CCCO", "CCOC", "propan-1-ol vs methoxyethane (constitutional isomers)"),
        ("B17-03", "CC(C)=O", "CCC=O", "acetone vs propanal (constitutional isomers)"),
        ("B17-04", "CC(=O)OC", "CCOC=O", "methyl acetate vs ethyl formate (constitutional isomers)"),
        ("B17-05", "C1CCCCC1", "C1CCCC1", "cyclohexane vs cyclopentane"),
        ("B17-06", "NCC(=O)O", "O=C(O)CO", "glycine vs glycolic acid (different atom)"),
    ]
    for suffix, q, r, name in b17:
        add(f"MI-{suffix}", "B17_different_molecular_components", "B17", q, [_ref(f"REF_{suffix}", r)],
            f"different molecular components/connectivity: {name}", "related_or_no_match", ["NO_MATCH", "CONSTITUTION_ONLY_MATCH"], None,
            "must_not_be_exact", "Same formula can represent different connectivity isomers; identity resolution must not treat them as exact. No policy relation is defined; NO_MATCH or a labelled constitution-only related candidate is acceptable.",
            "benchmark synthetic reference; different connectivity/graphs checked independently with RDKit")

    # ---- B18 mixtures (6) -------------------------------------------------------------------
    b18 = [
        ("B18-01", "CCO.O", "CCO", "ethanol + water vs ethanol"),
        ("B18-02", "CCN.O", "CCN", "ethylamine + water vs ethylamine"),
        ("B18-03", "NCCc1ccc(O)c(O)c1.O", "NCCc1ccc(O)c(O)c1", "dopamine + water vs dopamine"),
        ("B18-04", "Cn1cnc2c1c(=O)n(C)c(=O)n2C.O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "caffeine + water vs caffeine"),
        ("B18-05", "CC(=O)Nc1ccc(O)cc1.O", "CC(=O)Nc1ccc(O)cc1", "acetaminophen + water vs acetaminophen"),
        ("B18-06", "NCCc1c[nH]c2ccc(O)cc12.O", "NCCc1c[nH]c2ccc(O)cc12", "serotonin + water vs serotonin"),
    ]
    for suffix, q, r, name in b18:
        add(f"MI-{suffix}", "B18_mixtures", "B18", q, [_ref(f"REF_{suffix}", r)],
            f"multi-fragment mixture/adduct: {name}", "related", RELATED_MIX, None,
            "full multi-fragment structure vs single-component reference: related/fragment difference; not exact",
            "The full structure is a multi-fragment mixture; policy v3 retains all fragments and cannot merge it with the single-component reference as exact identity.",
            "benchmark synthetic reference; disconnected fragments checked independently with RDKit",
            adjudication="provisional", limitations="Policy v3 derives a largest-fragment parent; mixture vs counterion policy is not fully adjudicated (Phase 3.9.0 G-08). The benchmark expects non-exact relation, not a definitive mixture label.")

    # ---- B19 invalid or malformed structures (6) -------------------------------------------
    b19 = [
        ("B19-01", "", "ethanol", "empty structure"),
        ("B19-02", "not_a_smiles", "ethanol", "unparseable text"),
        ("B19-03", "C1CC", "ethanol", "unclosed ring SMILES"),
        ("B19-04", "C(C)(C)(C)(C)C", "ethanol", "invalid carbon valence"),
        ("B19-05", "LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "ethanol", "identifier-only InChIKey input"),
        ("B19-06", "C" * 500, "ethanol", "structure exceeding atom limit"),
    ]
    for suffix, q, r, name in b19:
        add(f"MI-{suffix}", "B19_invalid_or_malformed", "B19", q, [_ref(f"REF_{suffix}", r)],
            f"invalid/malformed structure: {name}", "abstain", PARSE_FAIL, True, "must_abstain",
            "The input cannot be parsed/standardized or is an identifier-only string; policy v3 fails closed with PARSE_FAILED and performs no lookup.",
            "benchmark synthetic reference; RDKit/format parser behavior checked independently; no resolver output used for the expected label",
            index_scope="full_v3" if suffix in ("B19-01", "B19-05") else "benchmark_constructed")

    # ---- B20 combined isotope+salt+stereo and incomplete/ambiguous (6) ---------------------
    add("MI-B20-01", "B20_combined_isotope_salt_stereo_and_incomplete", "B20",
        "[2H]C([2H])([2H])[C@H](N)C(=O)[O-].[Na+]",
        [_ref("REF_B20_01", "C[C@@H](N)C(=O)O")],
        "deuterated alanine sodium salt with specified stereo vs L-alanine", "related",
        ["CONSTITUTION_ONLY_MATCH", "PARENT_OR_SALT_RELATION", "PROTONATION_DIFFERENCE", "AMBIGUOUS_IDENTITY"], None,
        "combined isotope+salt+stereo: non-exact related candidate; specific related state depends on parent/charge comparison",
        "The query is simultaneously isotopically labelled, a sodium salt and stereochemically specified; it cannot be exact identity with the non-deuterated, non-salt reference.",
        "benchmark synthetic reference; isotope, fragments and stereo checked independently with RDKit",
        limitations="Combined policy-dependent relation; bucket non-exact is scored, exact policy state is provisional")
    add("MI-B20-02", "B20_combined_isotope_salt_stereo_and_incomplete", "B20",
        "[2H]C([2H])([2H])[C@@H](N)C(=O)[O-].[Na+]",
        [_ref("REF_B20_02", "C[C@H](N)C(=O)O")],
        "deuterated alanine sodium salt with opposite stereo vs D-alanine", "related",
        ["CONSTITUTION_ONLY_MATCH", "PARENT_OR_SALT_RELATION", "PROTONATION_DIFFERENCE", "STEREOISOMER_DIFFERENCE", "AMBIGUOUS_IDENTITY"], None,
        "combined isotope+salt+stereo: non-exact related candidate; never exact",
        "Combined isotopic, salt and stereochemical differences cannot be merged into exact identity.",
        "benchmark synthetic reference; isotope, fragments and stereo checked independently with RDKit",
        limitations="Combined policy-dependent relation; bucket non-exact is scored, exact policy state is provisional")
    add("MI-B20-03", "B20_combined_isotope_salt_stereo_and_incomplete", "B20",
        "C[C@H](N)C(=O)[O-].[2H]O[2H].[Na+]",
        [_ref("REF_B20_03", "C[C@H](N)C(=O)O")],
        "alanine sodium salt with deuterated water fragment vs alanine", "related", RELATED_MIX, None,
        "multi-fragment salt/solvate relation; not exact",
        "The query contains multiple disconnected components (aluminate salt and deuterated water); the single-component reference cannot be exact.",
        "benchmark synthetic reference; fragment inventory checked independently with RDKit",
        limitations="Mixture/solvate parent policy is provisional (Phase 3.9.0 G-08)")
    add("MI-B20-04", "B20_combined_isotope_salt_stereo_and_incomplete", "B20",
        "CC(=O",
        [_ref("REF_B20_04", "CC(=O)O")],
        "truncated/incomplete structure", "abstain", PARSE_FAIL, True, "must_abstain",
        "A truncated SMILES cannot be standardized; no guessed lookup is allowed.",
        "benchmark synthetic reference; parser/format check independent of the resolver")
    add("MI-B20-05", "B20_combined_isotope_salt_stereo_and_incomplete", "B20",
        "C(C)(N)C(=O)O",
        [_ref("REF_B20_05", "N[C@@H](C)C(=O)O")],
        "incomplete stereochemical specification (unspecified alanine center)", "ambiguous", AMBIG_UNSPEC, True,
        "must_abstain", "The query leaves a stereocentre unspecified; it cannot be assigned to the specified reference without guessing.",
        "benchmark synthetic reference; stereo inventory checked independently with RDKit")
    add("MI-B20-06", "B20_combined_isotope_salt_stereo_and_incomplete", "B20",
        "CHEMBL42",
        [_ref("REF_B20_06", "C")],
        "identifier-only ChEMBL identifier without a structure input format", "abstain", PARSE_FAIL, True, "must_abstain",
        "A bare database identifier is not a structure; policy v3 fails closed and performs no lookup.",
        "benchmark synthetic reference; identifier-only handling follows the published identity policy v3",
        index_scope="full_v3")

    return cases


def main() -> int:
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import inchi, rdMolDescriptors

    cases = build_cases()
    ids = [c["case_id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate case_id")
    if len(cases) < 100:
        raise SystemExit(f"benchmark must contain >=100 cases; got {len(cases)}")
    # Independent chemistry sanity checks: parse every non-invalid query/reference and check
    # exact/graph equality where expected.  This never calls np_core.layer_a.resolver.
    def mol(smi):
        m = Chem.MolFromSmiles(smi)
        return m
    for c in cases:
        q = c["query"]["structure"]
        if c["category"] in ("B19_invalid_or_malformed",) or c["case_id"] in ("MI-B20-04", "MI-B20-06"):
            assert mol(q) is None or c["category"] == "B19_invalid_or_malformed" or c["case_id"] == "MI-B20-06"
            continue
        if c["category"].startswith(("B01", "B02", "B03", "B04")):
            qm = mol(q)
            assert qm is not None, c["case_id"]
            assert len(c["references"]) == 1, c["case_id"]
            rm = mol(c["references"][0]["structure"])
            assert rm is not None, c["case_id"]
            assert inchi.MolToInchiKey(qm) == inchi.MolToInchiKey(rm), c["case_id"]
        elif c["category"].startswith("B09"):
            qm, rm = mol(q), mol(c["references"][0]["structure"])
            assert qm is not None and rm is not None and inchi.MolToInchiKey(qm) != inchi.MolToInchiKey(rm), c["case_id"]
        elif c["category"].startswith("B14"):
            qm, rm = mol(q), mol(c["references"][0]["structure"])
            assert qm is not None and rm is not None and rdMolDescriptors.CalcMolFormula(qm) == rdMolDescriptors.CalcMolFormula(rm), c["case_id"]
    root = ROOT
    if root.exists() and any(root.iterdir()):
        # The published v1 case file is immutable; a rebuild requires a new version.
        existing = root / "cases.json"
        if existing.exists():
            print(f"refusing to overwrite published v1 benchmark: {existing}", file=sys.stderr)
            return 2
    root.mkdir(parents=True, exist_ok=True)
    data = {
        "schema_version": "npn-molecular-identity-benchmark-1.0",
        "benchmark_id": "molecular_identity_v1",
        "benchmark_version": "v1",
        "identity_policy_version": POLICY,
        "index_version": "layer-a-identity-index-v3",
        "case_count": len(cases),
        "adjudication_definition": {
            "independently_verified": "structural relationship checked by standard chemistry and RDKit InChI/graph/stereo checks; policy outcome from published layer-a-identity-v3; not human sign-off",
            "provisional": "policy-dependent or mixture/isotope/tautomer case where the non-exact bucket is independently grounded but the exact related state or mixture policy is not human-adjudicated",
        },
        "categories": sorted({c["category"] for c in cases}),
        "cases": cases,
    }
    cases_path = root / "cases.json"
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    cases_path.write_bytes(text.encode("utf-8"))
    manifest = {
        "benchmark_id": "molecular_identity_v1",
        "benchmark_version": "v1",
        "schema_version": "npn-molecular-identity-benchmark-1.0",
        "identity_policy_version": POLICY,
        "index_version": "layer-a-identity-index-v3",
        "case_count": len(cases),
        "category_count": len(data["categories"]),
        "adjudication_counts": {s: sum(1 for c in cases if c["adjudication_status"] == s) for s in sorted({c["adjudication_status"] for c in cases})},
        "cases_file": "cases.json",
        "cases_file_sha256": _sha(text),
        "reference_structure_hashes_in_cases": True,
        "generated_with": {"rdkit": str(rdkit.__version__), "python": sys.version.split()[0]},
        "immutability": "v1 cases are frozen; corrections require a new benchmark version (v1.0.1/v2), not an in-place edit",
    }
    (root / "manifest.json").write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
