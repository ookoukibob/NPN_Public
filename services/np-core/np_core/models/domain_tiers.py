"""Tiered, per-target applicability domain: decide from evidence when not to trust a score.

How this differs from `np_core.models.applicability`
----------------------------------------------------
That module answers a **cross-model** question — "do the base models agree this molecule is
inside their joint domain?" — and returns an `ApplicabilityAssessment` built from
`DomainCheck`s. It is the right tool for the profile builder and the API.

This module answers a **per-target, per-compound** question — "is this compound inside the
region where *this target's* model was validated?" — and returns a three-tier verdict with the
error rate that tier was measured to have. The two are complementary and must not be merged:
one is a consensus across models, the other is a single model's training distribution.

Why this module exists at all
-----------------------------
The model card claimed "Tanimoto to nearest training ligand (reported, threshold 0.3)" and
"calibrated probability plus ensemble spread across seeds". The serving code returned
`in_domain=None`, `uncertainty=None`, `uncertainty_kind=None`. **The capability was described
in metadata and did not exist.** This is the implementation.

Design rules
------------
1. **No threshold is inherited from a model card.** A 0.3 Tanimoto cutoff appears throughout
   the literature and in this project's own card; it is a convention, not a measurement. Every
   threshold here is either derived from the training distribution or selected by
   `scripts/calibrate_applicability.py` and reported with the performance it buys.
2. **Several independent signals, not one.** Similarity to known ligands, scaffold novelty,
   descriptor-space distance and per-target sample size fail in different ways; a compound can
   be novel on one axis and familiar on another.
3. **The signals combine into a tier, and the tier is what the caller acts on.** A continuous
   score invites a threshold nobody validated; three named tiers with measured error rates are
   actionable and auditable.
4. **A missing signal is reported as missing**, never defaulted to "fine". If a target has no
   stored training ligands, the similarity axis is `None` and the tier says so.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "DomainSignals",
    "DomainVerdict",
    "ApplicabilityDomain",
    "DomainThresholds",
    "DEFAULT_THRESHOLDS",
    "TIER_IN",
    "TIER_MARGINAL",
    "TIER_OUT",
    "TIER_UNKNOWN",
    "VALIDATION_STATUSES",
    "VALIDATION_VALIDATED",
    "VALIDATION_PROVISIONAL",
    "VALIDATION_UNVALIDATED",
    "normalize_validation_status",
]

TIER_IN = "in_domain"
TIER_MARGINAL = "marginal"
TIER_OUT = "out_of_domain"
TIER_UNKNOWN = "unknown"

#: Descriptors excluded from the z-score axis, with the reason.
#:
#: `formal_charge` is not a property of the molecule — it is a property of how the structure
#: was *written*. The training frame's standard deviation is 0.17 and the values are integers,
#: so any |charge| >= 1 reaches |z| >= 3 immediately. Measured on the shipped artifact, the
#: same compound supplied as `NCCc1ccc(O)c(O)c1` and as `[NH3+]CCc1ccc(O)c(O)c1` scored
#: `in_domain` and `out_of_domain` respectively — whether a user got an answer depended on
#: which protonation state they typed. `standardize()` does not neutralise, so this had to be
#: fixed here rather than upstream.
DESCRIPTOR_AXIS_EXCLUDED = frozenset({"formal_charge", "desc_formal_charge",
                                      "desc_num_charged_atoms"})

#: The only statuses a threshold may declare about itself.
VALIDATION_VALIDATED = "validated"
VALIDATION_PROVISIONAL = "provisional"
VALIDATION_UNVALIDATED = "unvalidated"

VALIDATION_STATUSES: tuple[str, ...] = (
    VALIDATION_VALIDATED,
    VALIDATION_PROVISIONAL,
    VALIDATION_UNVALIDATED,
)

#: Statuses that are *not* a validation. `None`, empty and unrecognised strings all
#: collapse to `"unknown"` so no downstream consumer can read a missing status as
#: validated — the failure mode this field exists to prevent.
_STATUS_UNKNOWN = "unknown"


def normalize_validation_status(value: str | None) -> str:
    """Map any stored status to one of the four values callers may branch on.

    `None`, `""` and unrecognised strings become ``"unknown"`` rather than raising or
    defaulting to something permissive: an artifact written before this field existed must
    never be treated as validated.
    """
    if value is None:
        return _STATUS_UNKNOWN
    text = str(value).strip().lower()
    return text if text in VALIDATION_STATUSES else _STATUS_UNKNOWN


@dataclass(frozen=True)
class DomainThresholds:
    """Thresholds, each with the provenance of how it was chosen.

    ``source`` is not documentation garnish: it is what distinguishes a threshold that was
    validated from one copied out of a paper.

    ``validation_status`` is the machine-readable form of the same claim, and it is the field
    that gates abstention. It has **no default that could be mistaken for validated**: the
    default is ``"unvalidated"``, and ``"validated"`` cannot be constructed without naming a
    protocol and a population. A threshold existing is not evidence that it works — that is
    exactly the confusion `docs/validation/model-reliability-and-applicability.md` §2.3
    documents, where the calibration sweep produced thresholds whose apparent performance was
    an artefact of the negative-construction confound.
    """

    max_similarity_low: float
    max_similarity_high: float
    descriptor_z_high: float
    descriptor_z_low: float
    min_positives_for_reliable: int
    scaffold_novel_is_out: bool = True
    source: str = "default"

    #: ``"unvalidated"`` | ``"provisional"`` | ``"validated"``. Anything else raises.
    validation_status: str = VALIDATION_UNVALIDATED
    #: How it was validated, or why it was not. Required when the status is "validated".
    validation_protocol: str | None = None
    #: The population the validation applies to. Required when the status is "validated".
    validated_population: str | None = None

    def __post_init__(self) -> None:
        status = normalize_validation_status(self.validation_status)
        if status == _STATUS_UNKNOWN:
            raise ValueError(
                f"validation_status {self.validation_status!r} is not one of "
                f"{VALIDATION_STATUSES}; a missing or unrecognised status is reported as "
                "'unknown' downstream, never assumed validated"
            )
        # Frozen dataclass: write the normalised value through object.__setattr__.
        object.__setattr__(self, "validation_status", status)

        protocol = (self.validation_protocol or "").strip()
        population = (self.validated_population or "").strip()
        if status == VALIDATION_VALIDATED and not (protocol and population):
            missing = [
                name
                for name, value in (
                    ("validation_protocol", protocol),
                    ("validated_population", population),
                )
                if not value
            ]
            raise ValueError(
                "validation_status='validated' requires non-empty "
                f"{' and '.join(missing)}. A threshold is not validated because it exists or "
                "because a model card asserts it: name the protocol that measured it and the "
                "population the measurement applies to."
            )

    @property
    def is_validated(self) -> bool:
        """True only for an explicit, complete validation. Everything else is not."""
        return self.validation_status == VALIDATION_VALIDATED

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_similarity_low": self.max_similarity_low,
            "max_similarity_high": self.max_similarity_high,
            "descriptor_z_high": self.descriptor_z_high,
            "descriptor_z_low": self.descriptor_z_low,
            "min_positives_for_reliable": self.min_positives_for_reliable,
            "scaffold_novel_is_out": self.scaffold_novel_is_out,
            "source": self.source,
            "validation_status": self.validation_status,
            "validation_protocol": self.validation_protocol,
            "validated_population": self.validated_population,
        }


#: Starting point only. `scripts/calibrate_applicability.py` replaces these with values
#: selected on a scaffold-held-out set, and its report records what they buy.
#:
#: Explicitly **unvalidated**: the sweep's out-of-domain AUC exceeded its in-domain AUC,
#: which is a defect in the measurement rather than a result
#: (`docs/validation/model-reliability-and-applicability.md` §2.3).
DEFAULT_THRESHOLDS = DomainThresholds(
    max_similarity_low=0.35,
    max_similarity_high=0.55,
    descriptor_z_high=3.0,
    descriptor_z_low=2.0,
    min_positives_for_reliable=50,
    source="default (NOT validated — replaced by scripts/calibrate_applicability.py)",
    validation_status=VALIDATION_UNVALIDATED,
    validation_protocol=(
        "none: these are round-number starting values, not values selected on held-out data"
    ),
    validated_population=None,
)


@dataclass
class DomainSignals:
    """Every axis measured for one (compound, target) pair.

    Each is `None` when it cannot be computed, which is a different fact from a bad value.
    """

    max_similarity: float | None = None
    mean_similarity_topk: float | None = None
    n_ligands_compared: int | None = None
    scaffold_novel: bool | None = None
    descriptor_z: float | None = None
    descriptor_axis: str | None = None
    n_positives: int | None = None
    n_negatives: int | None = None
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_similarity": self.max_similarity,
            "mean_similarity_topk": self.mean_similarity_topk,
            "n_ligands_compared": self.n_ligands_compared,
            "scaffold_novel": self.scaffold_novel,
            "descriptor_z": self.descriptor_z,
            "descriptor_axis": self.descriptor_axis,
            "n_positives": self.n_positives,
            "n_negatives": self.n_negatives,
            "missing_signals": list(self.missing),
        }


_TIER_TEXT = {
    TIER_IN: (
        "the compound is chemically close to known ligands for this target and inside the "
        "training distribution on every measured axis. A prediction is still conditional on "
        "the model's negative construction."
    ),
    TIER_MARGINAL: (
        "the compound is at the edge of the training distribution on at least one axis. The "
        "score exists but its error rate is higher than in-domain; measured error rates per "
        "tier are in the applicability report."
    ),
    TIER_OUT: (
        "the compound is outside the training distribution. The model produces a number here, "
        "but it is an extrapolation and should not be read as evidence. This is not the same "
        "as predicting inactivity."
    ),
    TIER_UNKNOWN: (
        "the applicability domain could not be determined because a required signal is "
        "missing. Reported as unknown rather than assumed in-domain."
    ),
}


@dataclass
class DomainVerdict:
    """The tier plus the reasoning that produced it."""

    tier: str
    reasons: list[str]
    signals: DomainSignals
    thresholds: DomainThresholds
    triggered_by: list[str] = field(default_factory=list)

    @property
    def in_domain(self) -> bool | None:
        """Tri-state: True, False, or None when the tier could not be determined.

        **`marginal` is `False`**, matching the strict reading: a compound at the edge of the
        training distribution is not inside it.

        Phase 3.1 briefly flipped this to `True` to stop contradicting
        `applicability.assess_applicability`, which returns `True` for a `borderline` check.
        That was the wrong direction: `in_domain` feeds
        `derive_applicability` → `context["applicability_in_domain"]` →
        `EnsembleMetaModel.combine`'s abstain gate, so making `marginal` in-domain silently
        converted "the ensemble abstains" into "the ensemble publishes". Measured on the
        shipped artifacts over 5 molecules × 40 targets, published ensemble scores rose from
        **1 to 6 of 120** pairs. A consistency fix must not loosen a safety gate.

        The contradiction is resolved on the *other* side instead: `assess_applicability` is
        the one that treats a borderline check as passing, and it says so in its own summary
        ("inside … but borderline"). Callers that need the nuance read `tier`.
        """
        if self.tier == TIER_UNKNOWN:
            return None
        return self.tier == TIER_IN

    @property
    def validation_status(self) -> str:
        """The status of the thresholds that produced this tier.

        Carried on the verdict so a caller cannot read a tier without also seeing whether the
        rule behind it was validated — the two facts travel together or not at all.
        """
        return self.thresholds.validation_status

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "in_domain": self.in_domain,
            "reasons": list(self.reasons),
            "triggered_by": list(self.triggered_by),
            "signals": self.signals.to_dict(),
            "thresholds": self.thresholds.to_dict(),
            "validation_status": self.validation_status,
            "interpretation": _TIER_TEXT.get(self.tier, ""),
        }


class ApplicabilityDomain:
    """Computes a domain verdict from stored training ligands and descriptors.

    Built once per model from the training frame; the per-target ligand sets and the
    descriptor distribution are the reference.
    """

    def __init__(
        self,
        *,
        thresholds: DomainThresholds | None = None,
        descriptor_stats: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.thresholds = thresholds or DEFAULT_THRESHOLDS
        self.descriptor_stats = descriptor_stats or {}
        self._ligand_fps: dict[str, Any] = {}
        self._ligand_scaffolds: dict[str, set[str]] = {}
        #: Per-target fingerprint row-sums, computed once. Recomputing `matrix.sum(axis=1)`
        #: inside every Tanimoto call turned a domain sweep into an O(rows x ligands) matrix
        #: sum per row; it is a constant of the reference set.
        self._ligand_sums: dict[str, Any] = {}
        self._descriptor_cache: dict[int, dict[str, float]] = {}
        #: How many unique ``(target_id, compound_key)`` pairs the per-target references were
        #: built from. A compound measured against three targets counts three times, because
        #: it occupies a row in three targets' reference sets.
        self.n_ligand_pairs: int = 0
        #: Stable hash of the reference contents, so a reported evaluation can prove which
        #: reference produced it. Recomputed whenever the ligand sets change.
        self.reference_fingerprint: str = _fingerprint_ligand_sets({})

    # -- construction ------------------------------------------------------
    @classmethod
    def from_training_frame(
        cls,
        frame: Any,
        *,
        target_column: str = "target_id",
        smiles_column: str = "canonical_smiles",
        descriptor_columns: Sequence[str] | None = None,
        thresholds: DomainThresholds | None = None,
        max_ligands_per_target: int = 400,
    ) -> "ApplicabilityDomain":
        """Build the reference from the training data.

        Two different deduplications, for two different reasons:

        * **Descriptor statistics are global over `compound_key`.** A compound's descriptors
          are a property of the molecule, not of the assay it was run in, so a compound
          measured against five targets must contribute one observation — otherwise heavily
          assayed compounds dominate the mean and inflate the standard deviation.
        * **Per-target ligand fingerprints and scaffolds come from unique `(target_id,
          compound_key)` pairs.** A compound active at HTR2A and DRD2 belongs in *both*
          targets' references. Deduplicating globally before grouping (the previous
          behaviour) kept whichever target row happened to survive and silently dropped the
          other association — on the shipped dataset 73 926 pairs collapsed to 51 116
          compounds, losing 22 810 target-ligand associations and truncating the reference of
          every one of the 13 764 multi-target compounds.

        The descriptor distribution is measured on the training compounds, so a query's
        z-score is relative to what the model actually saw — not to a literature range.
        """
        import pandas as pd

        from ..chem.descriptors import DESCRIPTOR_NAMES

        columns = list(descriptor_columns or DESCRIPTOR_NAMES)

        # -- descriptor statistics: one row per compound, globally -------------
        if "compound_key" in frame:
            unique_compounds = frame.drop_duplicates(subset=["compound_key"])
        else:
            unique_compounds = frame

        stats: dict[str, tuple[float, float]] = {}
        for col in columns:
            if col not in unique_compounds:
                continue
            if col in DESCRIPTOR_AXIS_EXCLUDED:
                # See DESCRIPTOR_AXIS_EXCLUDED: `formal_charge` is a drawing convention, not a
                # property of the molecule. Including it made the domain gate reject any
                # compound supplied in its ionised form.
                continue
            values = pd.to_numeric(unique_compounds[col], errors="coerce").dropna()
            if len(values) > 2:
                stats[col] = (float(values.mean()), float(values.std(ddof=0) or 1.0))

        instance = cls(thresholds=thresholds, descriptor_stats=stats)

        # -- per-target references: unique (target, compound) pairs ------------
        if target_column not in frame:
            raise ValueError(
                f"training frame has no {target_column!r} column; per-target ligand references "
                "cannot be built without it"
            )
        pair_columns = [target_column]
        if "compound_key" in frame:
            pair_columns.append("compound_key")
        pairs = frame.drop_duplicates(subset=pair_columns)
        # One SMILES per pair; a compound appearing twice under one target with different
        # SMILES spellings is still one ligand for that target.
        pairs = pairs.drop_duplicates(subset=pair_columns + [smiles_column])

        grouped: dict[str, list[str]] = {}
        for target_id, group in pairs.groupby(target_column):
            smiles = group[smiles_column].dropna().astype(str).unique().tolist()
            grouped[str(target_id)] = smiles[:max_ligands_per_target]
        instance._add_ligand_sets(grouped, n_pairs=int(len(pairs)))
        return instance

    @classmethod
    def from_ligand_sets(
        cls,
        ligand_smiles: dict[str, Iterable[str]],
        *,
        descriptor_stats: dict[str, tuple[float, float]] | None = None,
        thresholds: DomainThresholds | None = None,
        max_ligands_per_target: int = 400,
    ) -> "ApplicabilityDomain":
        """Build from per-target SMILES lists (e.g. SEA-lite's stored ligand sets)."""
        instance = cls(thresholds=thresholds, descriptor_stats=descriptor_stats)
        instance._add_ligand_sets(
            {str(k): list(v)[:max_ligands_per_target] for k, v in ligand_smiles.items()}
        )
        return instance

    def _add_ligand_sets(
        self, grouped: dict[str, list[str]], *, n_pairs: int | None = None
    ) -> None:
        from rdkit import Chem, RDLogger

        from ..chem.descriptors import fingerprint_matrix
        from ..chem.scaffold import murcko_scaffold

        RDLogger.DisableLog("rdApp.*")

        for target_id, smiles_list in grouped.items():
            mols = []
            for s in smiles_list:
                m = Chem.MolFromSmiles(str(s))
                if m is not None:
                    # Neutralised for the same reason the query is: the reference and the
                    # query must be described the same way, or a free base and its salt form
                    # score as different molecules against each other.
                    mols.append(_neutralise(m))
            if not mols:
                continue
            self._ligand_fps[target_id] = fingerprint_matrix(mols, "ecfp4")
            self._ligand_sums[target_id] = self._ligand_fps[target_id].sum(axis=1)
            scaffolds = set()
            for m in mols:
                try:
                    sc = murcko_scaffold(m)
                except Exception:
                    continue
                if sc:
                    scaffolds.add(str(sc))
            self._ligand_scaffolds[target_id] = scaffolds

        self.n_ligand_pairs = (
            int(n_pairs)
            if n_pairs is not None
            else int(sum(len(v) for v in grouped.values()))
        )
        self.reference_fingerprint = _fingerprint_ligand_sets(grouped)

    # -- reference introspection -------------------------------------------
    @property
    def target_ids(self) -> list[str]:
        """Targets that actually have a fingerprint reference."""
        return sorted(self._ligand_fps)

    def n_ligands_for(self, target_id: str) -> int:
        """Reference ligand count for one target (0 when it has none)."""
        fps = self._ligand_fps.get(str(target_id))
        return 0 if fps is None else int(len(fps))

    def scaffolds_for(self, target_id: str) -> set[str]:
        """The Murcko scaffolds stored for one target. Empty set when it has none."""
        return set(self._ligand_scaffolds.get(str(target_id), set()))

    def has_ligand(self, target_id: str, smiles: str) -> bool:
        """Whether ``smiles`` is in this target's reference (canonical-form comparison)."""
        from rdkit import Chem

        fps = self._ligand_fps.get(str(target_id))
        if fps is None:
            return False
        query = Chem.MolFromSmiles(str(smiles))
        if query is None:
            return False
        from ..chem.descriptors import morgan_fingerprint_bits

        bits = morgan_fingerprint_bits(query, radius=2, n_bits=fps.shape[1])
        sims = _tanimoto_rows(fps, bits, row_sums=self._ligand_sums.get(str(target_id)))
        return bool(sims.size and float(sims.max()) >= 1.0)

    def reference_summary(self) -> dict[str, Any]:
        """What this reference actually contains, for reports and evaluation records."""
        return {
            "reference_fingerprint": self.reference_fingerprint,
            "n_ligand_pairs": self.n_ligand_pairs,
            "n_targets": len(self._ligand_fps),
            "n_ligands_total": int(sum(len(v) for v in self._ligand_fps.values())),
            "n_scaffolds_total": int(
                sum(len(v) for v in self._ligand_scaffolds.values())
            ),
            "validation_status": self.thresholds.validation_status,
            "validation_protocol": self.thresholds.validation_protocol,
            "validated_population": self.thresholds.validated_population,
        }

    # -- signals -----------------------------------------------------------
    def signals_for(
        self,
        mol: Any,
        target_id: str,
        *,
        n_positives: int | None = None,
        n_negatives: int | None = None,
    ) -> DomainSignals:
        """Measure every applicable axis for one molecule against one target."""
        from ..chem.descriptors import compute_descriptors, morgan_fingerprint_bits
        from ..chem.scaffold import murcko_scaffold

        # Neutralise once, up front, so **every** axis sees the same molecule regardless of how
        # the caller wrote it. Applying it only to the descriptor axis was not enough: the
        # ECFP4 fingerprint also encodes charge, so `NCCc1ccc(O)c(O)c1` and its `[NH3+]` form
        # still landed in different tiers through the similarity axis.
        mol = _neutralise(mol)

        signals = DomainSignals(n_positives=n_positives, n_negatives=n_negatives)

        fps = self._ligand_fps.get(str(target_id))
        if fps is None or len(fps) == 0:
            signals.missing.append("max_similarity (no training ligands stored for this target)")
        else:
            query = morgan_fingerprint_bits(mol, radius=2, n_bits=fps.shape[1])
            sims = _tanimoto_rows(fps, query, row_sums=self._ligand_sums.get(str(target_id)))
            if sims.size:
                signals.max_similarity = round(float(sims.max()), 4)
                k = min(10, sims.size)
                signals.mean_similarity_topk = round(float(np.sort(sims)[-k:].mean()), 4)
                signals.n_ligands_compared = int(sims.size)
            else:
                signals.missing.append("max_similarity (fingerprint comparison produced nothing)")

        scaffolds = self._ligand_scaffolds.get(str(target_id))
        if scaffolds is None:
            signals.missing.append("scaffold_novel (no scaffold set for this target)")
        else:
            try:
                sc = murcko_scaffold(mol)
            except Exception:
                sc = None
            if sc is None:
                signals.missing.append("scaffold_novel (query has no scaffold)")
            else:
                signals.scaffold_novel = str(sc) not in scaffolds

        if not self.descriptor_stats:
            signals.missing.append("descriptor_z (no descriptor distribution recorded)")
        else:
            try:
                # Neutralise first, so the same molecule written as a salt/ionised form and as
                # its free base produce identical descriptor signals. `standardize()` does not
                # do this, and without it the z-score axis encodes protonation state.
                desc = compute_descriptors(_neutralise(mol))
            except Exception:
                desc = None
            if desc is None:
                signals.missing.append("descriptor_z (descriptor computation failed)")
            else:
                best_axis, best_z = None, 0.0
                for name, (mu, sd) in self.descriptor_stats.items():
                    if name not in desc or sd <= 0:
                        continue
                    z = abs((float(desc[name]) - mu) / sd)
                    if z > best_z:
                        best_axis, best_z = name, z
                if best_axis is not None:
                    signals.descriptor_z = round(best_z, 4)
                    signals.descriptor_axis = best_axis

        return signals

    # -- verdict -----------------------------------------------------------
    def judge(
        self, signals: DomainSignals, *, thresholds: DomainThresholds | None = None
    ) -> DomainVerdict:
        """Combine the signals into a tier, recording which axes drove the decision.

        ``thresholds`` overrides the instance's own for this call. The sweep in
        `scripts/calibrate_applicability.py` needs this: without it every candidate pair was
        silently judged with the *default* thresholds, so all 33 rows of the sweep came out
        identical — a calibration procedure that cannot vary its parameter is not calibrating
        anything.
        """
        t = thresholds or self.thresholds
        reasons: list[str] = []
        triggered: list[str] = []
        tiers: list[str] = []

        if signals.max_similarity is not None:
            if signals.max_similarity >= t.max_similarity_high:
                tiers.append(TIER_IN)
                reasons.append(
                    f"max Tanimoto to a training ligand {signals.max_similarity:.3f} "
                    f">= {t.max_similarity_high:.2f}"
                )
            elif signals.max_similarity >= t.max_similarity_low:
                tiers.append(TIER_MARGINAL)
                triggered.append("max_similarity")
                reasons.append(
                    f"max Tanimoto {signals.max_similarity:.3f} is between "
                    f"{t.max_similarity_low:.2f} and {t.max_similarity_high:.2f}"
                )
            else:
                tiers.append(TIER_OUT)
                triggered.append("max_similarity")
                reasons.append(
                    f"max Tanimoto {signals.max_similarity:.3f} < {t.max_similarity_low:.2f}: "
                    "no close analogue in training"
                )
        else:
            tiers.append(TIER_UNKNOWN)

        if signals.descriptor_z is not None:
            if signals.descriptor_z >= t.descriptor_z_high:
                tiers.append(TIER_OUT)
                triggered.append("descriptor_z")
                reasons.append(
                    f"descriptor z-score {signals.descriptor_z:.2f} on "
                    f"{signals.descriptor_axis} >= {t.descriptor_z_high:.1f}"
                )
            elif signals.descriptor_z >= t.descriptor_z_low:
                tiers.append(TIER_MARGINAL)
                triggered.append("descriptor_z")
                reasons.append(
                    f"descriptor z-score {signals.descriptor_z:.2f} on "
                    f"{signals.descriptor_axis} is elevated"
                )

        if signals.scaffold_novel is True and t.scaffold_novel_is_out:
            tiers.append(TIER_MARGINAL)
            triggered.append("scaffold_novel")
            reasons.append("Murcko scaffold is absent from this target's training ligands")

        if (
            signals.n_positives is not None
            and signals.n_positives < t.min_positives_for_reliable
        ):
            tiers.append(TIER_MARGINAL)
            triggered.append("n_positives")
            reasons.append(
                f"only {signals.n_positives} training positives "
                f"(< {t.min_positives_for_reliable})"
            )

        if not tiers:
            return DomainVerdict(
                tier=TIER_UNKNOWN,
                reasons=["no applicability signal could be computed"] + reasons,
                signals=signals,
                thresholds=t,
                triggered_by=[],
            )

        # Worst axis wins: a compound is only in-domain if every measured axis agrees.
        chosen = TIER_UNKNOWN
        for tier in (TIER_OUT, TIER_UNKNOWN, TIER_MARGINAL, TIER_IN):
            if tier in tiers:
                chosen = tier
                break

        if not reasons:
            reasons.append("all measured axes are inside the training distribution")
        return DomainVerdict(
            tier=chosen,
            reasons=reasons,
            signals=signals,
            thresholds=t,
            triggered_by=sorted(set(triggered)),
        )


def _fingerprint_ligand_sets(grouped: dict[str, Iterable[str]]) -> str:
    """Stable hash of a per-target reference.

    Two references hash the same only if they hold the same ligands for the same targets,
    independent of row order and of dictionary insertion order. An evaluation record can
    therefore state which reference it used, and a later run can prove it used the same one —
    which is what makes the multi-target fix checkable rather than asserted.
    """
    digest = hashlib.sha256()
    for target_id in sorted(str(k) for k in grouped):
        digest.update(target_id.encode("utf-8"))
        digest.update(b"\x00")
        key = next(k for k in grouped if str(k) == target_id)
        for smiles in sorted({str(s) for s in grouped[key]}):
            digest.update(smiles.encode("utf-8"))
            digest.update(b"\x01")
        digest.update(b"\x02")
    return "sha256:" + digest.hexdigest()[:32]


def _neutralise(mol: Any) -> Any:
    """Strip the protonation state so descriptors describe the molecule, not its drawing.

    Falls back to the input unchanged if RDKit cannot neutralise it, so a failure here
    degrades the descriptor axis rather than removing the prediction entirely.
    """
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        return rdMolStandardize.Uncharger().uncharge(mol)
    except Exception:
        return mol


def _tanimoto_rows(
    matrix: np.ndarray, query: np.ndarray, *, row_sums: np.ndarray | None = None
) -> np.ndarray:
    """Tanimoto similarity of one query against every row of a bit matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    intersection = matrix @ query
    sums = row_sums if row_sums is not None else matrix.sum(axis=1)
    denom = sums + query.sum() - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(denom > 0, intersection / denom, 0.0)
    return sims
