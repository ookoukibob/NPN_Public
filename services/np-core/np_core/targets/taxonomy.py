"""CNS target taxonomy — the structured target space.

The taxonomy is deliberately a *closed vocabulary* for families and a list of
neurotransmitter systems for cross-cutting grouping. It exists so that every
prediction, evidence record and mechanistic edge can be aggregated by
biologically meaningful family without string matching on target names.
"""

from __future__ import annotations

from typing import Final

#: Family → allowed subfamilies. Extending this is a schema change.
FAMILY_TAXONOMY: Final[dict[str, tuple[str, ...]]] = {
    "gpcr": (
        "serotonin",
        "dopamine",
        "adrenergic",
        "muscarinic",
        "histamine",
        "opioid",
        "cannabinoid",
        "adenosine",
        "gaba_metabotropic",
        "glutamate_metabotropic",
        "melatonin",
        "orexin",
        "neuropeptide",
        "trace_amine",
        "other_gpcr",
    ),
    "transporter": (
        "solute_carrier_6",       # SLC6: SERT/DAT/NET/GAT/GlyT
        "solute_carrier_1",       # SLC1: EAATs
        "vesicular",              # VMAT/VGLUT/VGAT/VACHT
        "solute_carrier_18",
        "other_transporter",
    ),
    "ion_channel": (
        "nav",
        "cav",
        "kv",
        "ligand_gated_cys_loop",  # nAChR, 5-HT3, GABA-A
        "ionotropic_glutamate",   # NMDA/AMPA/kainate
        "trp",
        "other_channel",
    ),
    "enzyme": (
        "monoamine_oxidase",
        "comt",
        "cholinesterase",
        "amino_acid_decarboxylase",
        "transaminase",
        "phosphodiesterase",
        "kinase",
        "other_enzyme",
    ),
    "nuclear_receptor": (
        "steroid",
        "orphan",
        "other_nuclear",
    ),
    "kinase": (
        "trk",
        "other_kinase",
    ),
    "other": (
        "synaptic_protein",
        "neurotrophic",
        "neuroimmune",
        "signalling",
        "other",
    ),
}

#: Neurotransmitter / neuromodulator systems used for cross-cutting aggregation.
NEUROTRANSMITTER_SYSTEMS: Final[tuple[str, ...]] = (
    "serotonergic",
    "dopaminergic",
    "noradrenergic",
    "adrenergic",
    "cholinergic",
    "histaminergic",
    "gabaergic",
    "glutamatergic",
    "glycinergic",
    "opioidergic",
    "endocannabinoid",
    "adenosinergic",
    "melatonergic",
    "orexinergic",
    "trace_amine",
    "neurotrophic",
    "neuroinflammatory",
)

#: Functional pharmacology task vocabulary. Kept separate from target identity:
#: one target supports many mechanism questions, and each needs its own data.
MECHANISM_VOCABULARY: Final[tuple[str, ...]] = (
    "binding",
    "functional_agonist",
    "functional_partial_agonist",
    "functional_antagonist",
    "functional_inverse_agonist",
    "positive_allosteric_modulator",
    "negative_allosteric_modulator",
    "transporter_substrate",
    "transporter_inhibitor",
    "channel_blocker",
    "channel_opener",
    "enzyme_inhibitor",
    "enzyme_substrate",
    "unknown_mechanism",
)

#: Endpoint kinds that are NOT interchangeable. Used to block silent substitution.
ENDPOINT_KINDS: Final[tuple[str, ...]] = (
    "ki",
    "kd",
    "ic50",
    "ec50",
    "ac50",
    "potency",
    "percent_inhibition",
    "percent_activation",
    "efficacy_emax",
    "hill_slope",
    "koff",
    "kon",
    "t_half",
)

#: Assay-system classes with materially different interpretation.
ASSAY_TECHNIQUES: Final[tuple[str, ...]] = (
    "radioligand_binding",
    "filter_binding",
    "spa_binding",
    "fret_binding",
    "functional_camp",
    "functional_calcium",
    "functional_gcamp",
    "functional_bt_arrival",
    "functional_gtp_gamma_s",
    "electrophysiology",
    "transporter_uptake",
    "transporter_release",
    "enzyme_activity",
    "phenotypic",
    "unknown",
)


def validate_family(family: str, subfamily: str) -> tuple[bool, str]:
    """Check a (family, subfamily) pair against the closed vocabulary."""
    if family not in FAMILY_TAXONOMY:
        return False, f"unknown family '{family}'"
    if subfamily not in FAMILY_TAXONOMY[family]:
        return False, f"unknown subfamily '{subfamily}' for family '{family}'"
    return True, ""
