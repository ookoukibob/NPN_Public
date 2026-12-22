"""Structure parsing and *auditable* standardization.

Design rules
------------
1. The user's input text is preserved verbatim in ``StandardizedStructure.raw``.
2. Standardization is a sequence of named, reversible-by-inspection steps. Each
   step that changes the molecule appends a :class:`TransformEvent` carrying the
   before/after SMILES, the rule that fired and a human-readable rationale.
3. Salt stripping and charge handling are **reported**, never hidden. The
   parent structure keeps its formal charges: a quaternary ammonium is a
   pharmacologically different molecule from its neutral parent, so silently
   neutralising would be a scientific error.
4. Tautomer canonicalisation is produced as a *separate derived candidate*
   (``tautomer_canonical_smiles``) that carries an explicit warning. It is never
   used to overwrite the primary structure.
5. A structure that cannot be parsed raises :class:`ChemError`. It is never
   coerced into a near neighbour.

The module is pure: no network, no disk, no model state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from .errors import ChemError, ChemErrorCode

# RDKit is chatty about valence edge cases that we handle explicitly.
RDLogger.DisableLog("rdApp.warning")

#: Input formats we accept. `auto` runs format sniffing.
InputFormat = Literal["auto", "smiles", "inchi", "inchikey", "mol", "sdf", "mol2"]

#: A molecule with more atoms than this is not a small molecule CNS drug.
MAX_ATOMS = 400

_INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
_INCHI_RE = re.compile(r"^InChI=1S?/")
_SDF_MARKERS = ("\n$$$$", "M  END")
_MOL2_MARKERS = ("@<TRIPOS>MOLECULE", "@<TRIPOS>ATOM")


@dataclass(frozen=True)
class TransformEvent:
    """One auditable structure transformation.

    ``fired`` is False for steps that were evaluated and did not change the
    molecule — keeping them proves the step was considered rather than skipped.
    """

    step: str
    rule: str
    fired: bool
    before_smiles: str | None
    after_smiles: str | None
    rationale: str
    severity: Literal["info", "warning"] = "info"
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "rule": self.rule,
            "fired": self.fired,
            "before_smiles": self.before_smiles,
            "after_smiles": self.after_smiles,
            "rationale": self.rationale,
            "severity": self.severity,
            "detail": dict(self.detail),
        }


@dataclass
class StandardizedStructure:
    """The auditable result of parsing + standardizing one molecule."""

    raw: str
    input_format: InputFormat
    #: Canonical SMILES of the desalted, charge-preserving parent structure.
    canonical_smiles: str
    #: Standard InChI and InChIKey of the parent structure.
    inchi: str | None
    inchikey: str | None
    #: First InChIKey block — the skeleton (isomer-insensitive) key.
    inchikey_skeleton: str | None
    molecular_formula: str
    molecular_weight: float
    exact_mass: float
    heavy_atom_count: int
    formal_charge: int
    #: Every distinct fragment detected in the input, as canonical SMILES.
    fragments: list[str] = field(default_factory=list)
    #: Fragments removed as counter-ions / solvents, as canonical SMILES.
    removed_fragments: list[str] = field(default_factory=list)
    #: Number of undefined tetrahedral stereocentres (0 = fully specified).
    undefined_stereo_centres: int = 0
    #: Number of specified stereocentres.
    defined_stereo_centres: int = 0
    #: RDKit canonical tautomer (derived candidate only — see module docstring).
    tautomer_canonical_smiles: str | None = None
    tautomer_differs: bool = False
    transforms: list[TransformEvent] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    # ----- derived helpers -------------------------------------------------
    @property
    def is_multi_fragment(self) -> bool:
        return len(self.fragments) > 1

    @property
    def identity_key(self) -> str:
        """Stable compound identity.

        InChIKey when available (it encodes stereochemistry and connectivity),
        otherwise the canonical SMILES. Callers must record which one was used —
        see :meth:`identity_kind`.
        """
        return self.inchikey or self.canonical_smiles

    @property
    def identity_kind(self) -> str:
        return "inchikey" if self.inchikey else "canonical_smiles"

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "input_format": self.input_format,
            "canonical_smiles": self.canonical_smiles,
            "inchi": self.inchi,
            "inchikey": self.inchikey,
            "inchikey_skeleton": self.inchikey_skeleton,
            "molecular_formula": self.molecular_formula,
            "molecular_weight": self.molecular_weight,
            "exact_mass": self.exact_mass,
            "heavy_atom_count": self.heavy_atom_count,
            "formal_charge": self.formal_charge,
            "fragments": list(self.fragments),
            "removed_fragments": list(self.removed_fragments),
            "undefined_stereo_centres": self.undefined_stereo_centres,
            "defined_stereo_centres": self.defined_stereo_centres,
            "tautomer_canonical_smiles": self.tautomer_canonical_smiles,
            "tautomer_differs": self.tautomer_differs,
            "transforms": [t.to_dict() for t in self.transforms],
            "warnings": list(self.warnings),
            "identity_key": self.identity_key,
            "identity_kind": self.identity_kind,
        }


@dataclass(frozen=True)
class ParseResult:
    """Lightweight parse outcome without standardization side effects."""

    mol: Chem.Mol
    input_format: InputFormat
    warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def detect_format(text: str) -> InputFormat:
    """Sniff the input format. Raises for empty input only — mis-sniffs are
    handled by the parse fallbacks, which report every attempt made."""
    stripped = text.strip()
    if not stripped:
        raise ChemError(ChemErrorCode.EMPTY_INPUT, "structure input is empty")
    if any(marker in text for marker in _SDF_MARKERS):
        return "sdf"
    if any(marker in text for marker in _MOL2_MARKERS):
        return "mol2"
    if _INCHI_RE.match(stripped):
        return "inchi"
    if _INCHIKEY_RE.match(stripped) and "\n" not in stripped:
        return "inchikey"
    if "\n" in stripped and "V2000" in text or "V3000" in text:
        return "mol"
    # Single line: SMILES. InChIKey handled above.
    return "smiles"


def _mol_from_molblock(block: str) -> Chem.Mol | None:
    supplier = Chem.SDMolSupplier()
    supplier.SetData(block, sanitize=True, removeHs=True)
    for mol in supplier:
        if mol is not None:
            return mol
    mol = Chem.MolFromMolBlock(block, sanitize=True, removeHs=True)
    return mol


def _parse_mol2(block: str) -> Chem.Mol | None:
    """MOL2 needs a converter; RDKit has none for reading MOL2 directly.

    We attempt RDKit's ``MolFromMol2Block`` when the build provides it, and
    otherwise report the format as unsupported rather than guessing coordinates.
    """
    parser = getattr(Chem, "MolFromMol2Block", None)
    if parser is None:
        return None
    try:
        return parser(block, sanitize=True, removeHs=True)
    except Exception:  # pragma: no cover - defensive
        return None


def _attempts(text: str, fmt: InputFormat) -> list[tuple[str, InputFormat]]:
    """Ordered parse attempts. Every attempt is recorded on failure."""
    if fmt == "auto":
        base = detect_format(text)
        order: list[tuple[str, InputFormat]] = [(text, base)]
        # Cross-format fallbacks: an SDF block is also valid SMILES-free text.
        for alt in ("sdf", "mol", "smiles", "inchi"):
            if alt != base:
                order.append((text, alt))  # type: ignore[arg-type]
        return order
    return [(text, fmt)]


def parse_structure(text: str, fmt: InputFormat = "auto") -> ParseResult:
    """Parse a structure into an RDKit mol with an explicit format contract."""
    if text is None or not text.strip():
        raise ChemError(ChemErrorCode.EMPTY_INPUT, "structure input is empty")

    attempted: list[str] = []
    for payload, candidate in _attempts(text, fmt):
        attempted.append(candidate)
        mol: Chem.Mol | None = None
        warnings: list[str] = []
        if candidate == "smiles":
            mol = Chem.MolFromSmiles(payload.strip())
        elif candidate == "inchi":
            mol = Chem.MolFromInchi(payload.strip())
        elif candidate in ("mol", "sdf"):
            mol = _mol_from_molblock(payload)
        elif candidate == "mol2":
            mol = _parse_mol2(payload)
            if mol is None:
                warnings.append(
                    "MOL2 parsing is unavailable in this RDKit build; "
                    "convert to SDF (e.g. with Open Babel) to preserve coordinates."
                )
        elif candidate == "inchikey":
            raise ChemError(
                ChemErrorCode.INCHIKEY_LOOKUP_UNAVAILABLE,
                "InChIKey-only input requires an external structure lookup; "
                "supply a structure (SMILES/InChI/SDF) instead.",
                {"inchikey": payload.strip()},
            )
        if mol is not None:
            if mol.GetNumAtoms() == 0:
                raise ChemError(ChemErrorCode.NO_ATOMS, "parsed molecule has no atoms")
            if mol.GetNumAtoms() > MAX_ATOMS:
                raise ChemError(
                    ChemErrorCode.TOO_LARGE,
                    f"molecule has {mol.GetNumAtoms()} atoms; limit is {MAX_ATOMS}",
                    {"atoms": mol.GetNumAtoms(), "limit": MAX_ATOMS},
                )
            return ParseResult(mol=mol, input_format=candidate, warnings=tuple(warnings))

    raise ChemError(
        ChemErrorCode.PARSE_FAILED,
        "could not parse the structure in any supported format",
        {"attempted_formats": attempted, "input_length": len(text)},
    )


def try_parse(text: str, fmt: InputFormat = "auto") -> tuple[Chem.Mol | None, ChemError | None]:
    """Non-raising parse for batch ingestion."""
    try:
        return parse_structure(text, fmt).mol, None
    except ChemError as exc:
        return None, exc


# ---------------------------------------------------------------------------
# Standardization
# ---------------------------------------------------------------------------

#: Rules used to decide which fragment is the parent. Documentation only; the
#: actual decision is RDKit's LargestFragmentChooser with a set of organic-first
#: heuristics spelled out below.
_PARENT_SELECTION_RATIONALE = (
    "Largest-fragment selection scores fragments by heavy-atom count first, then "
    "by the presence of carbon, then by molecular weight. Inorganic counter-ions "
    "(Na+, K+, Cl-, Br-, I-, sulfate, phosphate) and common solvents (water, "
    "acetonitrile, DMSO, ethanol, methanol) are additionally flagged."
)

_COMMON_COUNTERIONS = {
    "[Na+]", "[K+]", "[Li+]", "[Ca+2]", "[Mg+2]", "[Zn+2]", "[NH4+]",
    "[Cl-]", "[Br-]", "[I-]", "[F-]", "[O-]S(=O)(=O)[O-]", "O=P([O-])([O-])[O-]",
    "CC(=O)[O-]", "O=C([O-])C(=O)[O-]", "[O-]C(=O)C(F)(F)F",
}
_COMMON_SOLVENTS = {
    "O", "CO", "CCO", "CC#N", "CS(C)=O", "ClCCl", "CCOC(C)=O", "C1CCOC1",
    "CCOCC", "Cc1ccccc1", "Cc1ccccc1C",
}


def _canonical(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _fragment_smiles(mol: Chem.Mol) -> list[str]:
    return [_canonical(frag) for frag in Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)]


def _is_counterion_or_solvent(smiles: str) -> bool:
    return smiles in _COMMON_COUNTERIONS or smiles in _COMMON_SOLVENTS


def standardize(
    text: str,
    fmt: InputFormat = "auto",
    *,
    keep_all_fragments: bool = False,
    compute_tautomer: bool = True,
) -> StandardizedStructure:
    """Parse and standardize, returning a fully auditable record.

    Parameters
    ----------
    keep_all_fragments
        When True the multi-fragment input is *not* reduced to a parent: the
        mixture is kept intact and a warning is attached. Use this when the
        mixture itself is the object of study.
    compute_tautomer
        Canonical tautomer enumeration can be slow for large molecules; set
        False for bulk ingestion where only the parent matters.
    """
    parsed = parse_structure(text, fmt)
    mol = parsed.mol
    events: list[TransformEvent] = []
    warnings: list[str] = list(parsed.warnings)

    original_smiles = _canonical(mol)

    # --- step 1: fragment inventory ---------------------------------------
    fragments = _fragment_smiles(mol)
    removed: list[str] = []
    if len(fragments) > 1 and not keep_all_fragments:
        chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        parent = chooser.choose(mol)
        parent_smiles = _canonical(parent)
        removed = [f for f in fragments if f != parent_smiles]
        events.append(
            TransformEvent(
                step="fragment_selection",
                rule="largest-fragment (organic-preferred)",
                fired=parent_smiles != original_smiles,
                before_smiles=original_smiles,
                after_smiles=parent_smiles,
                rationale=_PARENT_SELECTION_RATIONALE,
                detail={"removed_fragments": removed, "n_fragments": len(fragments)},
            )
        )
        if removed:
            flagged = [f for f in removed if _is_counterion_or_solvent(f)]
            warnings.append(
                "multi-fragment input: kept the largest organic fragment and removed "
                f"{len(removed)} fragment(s) — {', '.join(removed)}"
                + (" (recognised counter-ion/solvent)" if flagged else "")
            )
        mol = parent
    elif len(fragments) > 1:
        events.append(
            TransformEvent(
                step="fragment_selection",
                rule="keep-all (caller requested)",
                fired=False,
                before_smiles=original_smiles,
                after_smiles=original_smiles,
                rationale="caller asked to preserve the mixture as supplied",
                severity="warning",
                detail={"fragments": fragments},
            )
        )
        warnings.append(
            "mixture preserved as supplied: predictions describe the multi-component "
            "input, not a single parent molecule"
        )

    # --- step 2: charge / protonation preservation -------------------------
    formal_charge = Chem.GetFormalCharge(mol)
    events.append(
        TransformEvent(
            step="charge_preservation",
            rule="formal charges preserved verbatim",
            fired=False,
            before_smiles=_canonical(mol),
            after_smiles=_canonical(mol),
            rationale=(
                "Charged and neutral forms of the same skeleton are pharmacologically "
                "distinct (membrane permeability, transporter recognition, salt bridges). "
                "Neutralisation is deliberately not applied; it is available only as an "
                "explicitly labelled derived representation."
            ),
            detail={"formal_charge": formal_charge},
        )
    )
    if formal_charge != 0:
        warnings.append(
            f"net formal charge {formal_charge:+d} preserved; "
            "do not compare directly against neutral-form property models without acknowledging this"
        )

    # --- step 3: stereochemistry accounting -------------------------------
    unassigned: list[int] = []
    for atom in mol.GetAtoms():
        if atom.HasProp("_ChiralityPossible") and atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            unassigned.append(atom.GetIdx())
    defined = sum(
        1 for a in mol.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    )
    if unassigned:
        events.append(
            TransformEvent(
                step="stereochemistry_check",
                rule="undefined stereocentre detection",
                fired=False,
                before_smiles=_canonical(mol),
                after_smiles=_canonical(mol),
                rationale=(
                    "Stereocentres that could be specified but are not: enantiomers can differ "
                    "in affinity and efficacy, so the prediction covers the unspecified mixture."
                ),
                severity="warning",
                detail={"undefined_centres": len(unassigned), "atom_indices": unassigned[:50]},
            )
        )
        warnings.append(
            f"{len(unassigned)} unspecified stereocentre(s): predictions describe the "
            "unspecified stereoisomer, not a resolved enantiomer"
        )

    # --- step 4: tautomer candidate (explicitly derived) -------------------
    tautomer_smiles: str | None = None
    tautomer_differs = False
    if compute_tautomer:
        try:
            enumerator = rdMolStandardize.TautomerEnumerator()
            enumerator.SetMaxTautomers(64)
            enumerator.SetMaxTransforms(256)
            tautomer = enumerator.Canonicalize(mol)
            tautomer_smiles = _canonical(tautomer)
            tautomer_differs = tautomer_smiles != _canonical(mol)
        except Exception as exc:  # pragma: no cover - RDKit version drift
            # Workstream B. `f"...{exc}"` put a dependency's message — which can name an
            # absolute path, a temp directory or a library internal — into a warning that
            # `/api/standardize`, `/api/predict` and `/api/profile` all publish. The public text
            # now states the three facts a caller needs and nothing about the exception; the
            # detail goes to the log.
            from ..diagnostics import describe, log_exception

            description = describe(exc, code="internal_error")
            log_exception(description, where="standardize.tautomer", error=exc)
            warnings.append(
                "tautomer enumeration unavailable; primary structure retained and "
                "unchanged (this does not affect the returned structure)"
            )
        events.append(
            TransformEvent(
                step="tautomer_candidate",
                rule="RDKit canonical tautomer (derived only)",
                fired=tautomer_differs,
                before_smiles=_canonical(mol),
                after_smiles=tautomer_smiles,
                rationale=(
                    "Tautomer form affects protonation state, aromaticity perception and "
                    "H-bond donor/acceptor counts. The canonical tautomer is recorded as a "
                    "derived candidate for inspection; the primary structure is unchanged."
                ),
                severity="info" if tautomer_differs else "info",
                detail={"differs": tautomer_differs},
            )
        )

    # --- step 5: identity assignment --------------------------------------
    canonical_smiles = _canonical(mol)
    inchi: str | None = None
    inchikey: str | None = None
    try:
        inchi = Chem.MolToInchi(mol)
        inchikey = Chem.InchiToInchiKey(inchi) if inchi else None
    except Exception:
        warnings.append("InChI generation failed; identity falls back to canonical SMILES")
    skeleton = inchikey.split("-")[0] if inchikey else None

    if inchikey is None:
        events.append(
            TransformEvent(
                step="identity",
                rule="canonical SMILES fallback",
                fired=False,
                before_smiles=canonical_smiles,
                after_smiles=canonical_smiles,
                rationale="no InChIKey available; identity is the canonical SMILES string",
                severity="warning",
            )
        )

    return StandardizedStructure(
        raw=text,
        input_format=parsed.input_format,
        canonical_smiles=canonical_smiles,
        inchi=inchi,
        inchikey=inchikey,
        inchikey_skeleton=skeleton,
        molecular_formula=rdMolDescriptors.CalcMolFormula(mol),
        molecular_weight=float(Descriptors.MolWt(mol)),
        exact_mass=float(Descriptors.ExactMolWt(mol)),
        heavy_atom_count=mol.GetNumHeavyAtoms(),
        formal_charge=Chem.GetFormalCharge(mol),
        fragments=fragments,
        removed_fragments=removed,
        undefined_stereo_centres=len(unassigned),
        defined_stereo_centres=defined,
        tautomer_canonical_smiles=tautomer_smiles,
        tautomer_differs=tautomer_differs,
        transforms=events,
        warnings=warnings,
    )
