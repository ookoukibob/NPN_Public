"""Target mapping: species validation and ambiguity accounting.

Phase 2.1 finding A3. The previous `map_targets()` did two things that silently inflated the
external validation:

1. it **discarded `species_raw` entirely**, mapping rat, bovine and frog measurements onto a
   registry that is 100 % *Homo sapiens*;
2. it **broke out of the candidate loop on the first hit**, so a name matching several
   registry targets took whichever came first in iteration order.

Measured on the PDSP set: 13 364 rows resolve to a registry target but only **6 132** are
from the registry organism. More than half the evaluation frame was a different species.
"""

from __future__ import annotations

import pandas as pd
import pytest

from np_core.bench.target_mapping import (
    MappingResult,
    build_registry_index,
    map_target,
    map_targets_with_species,
    mapping_report,
    normalise_target_name,
)


class _Rec:
    """Minimal registry record, shaped like `TargetRecord`."""

    def __init__(self, target_id, gene_symbol, protein_name, organism="Homo sapiens"):
        self.target_id = target_id
        self.gene_symbol = gene_symbol
        self.protein_name = protein_name
        self.organism = organism


@pytest.fixture
def registry():
    return [
        _Rec("TGT_HTR2A_HUMAN", "HTR2A", "5-hydroxytryptamine receptor 2A"),
        _Rec("TGT_HTR2B_HUMAN", "HTR2B", "5-hydroxytryptamine receptor 2B"),
        _Rec("TGT_HTR2C_HUMAN", "HTR2C", "5-hydroxytryptamine receptor 2C"),
        _Rec("TGT_OPRM1_HUMAN", "OPRM1", "Mu-type opioid receptor"),
        _Rec("TGT_OPRK1_HUMAN", "OPRK1", "Kappa-type opioid receptor"),
        _Rec("TGT_OPRD1_HUMAN", "OPRD1", "Delta-type opioid receptor"),
        _Rec("TGT_GABRA2_HUMAN", "GABRA2", "Gamma-aminobutyric acid receptor subunit alpha-2"),
        _Rec("TGT_GABRB2_HUMAN", "GABRB2", "Gamma-aminobutyric acid receptor subunit beta-2"),
        _Rec("TGT_DRD2_HUMAN", "DRD2", "D(2) dopamine receptor"),
        _Rec("TGT_DRD1_HUMAN", "DRD1", "D(1A) dopamine receptor"),
    ]


# ---------------------------------------------------------------------------
# 1. Normalisation preserves what discriminates
# ---------------------------------------------------------------------------


def test_species_annotation_does_not_change_the_key():
    assert normalise_target_name("5-hydroxytryptamine receptor 2A") == normalise_target_name(
        "5-hydroxytryptamine receptor 2A (rat)"
    )
    assert normalise_target_name("5-hydroxytryptamine receptor 2A") == normalise_target_name(
        "5-hydroxytryptamine receptor 2A [Homo sapiens]"
    )


def test_subtype_digits_survive_parenthesis_stripping():
    """PDSP writes `D(2) dopamine receptor`; the 2 is the discriminating part.

    Stripping all parentheses maps D1, D2 and D3 onto one key and invents an ambiguity
    that does not exist.
    """
    d1 = normalise_target_name("D(1A) dopamine receptor")
    d2 = normalise_target_name("D(2) dopamine receptor")
    assert d1 != d2
    assert "2" in d2


def test_greek_letters_are_not_stripped_as_generic():
    """mu/kappa/delta and alpha/beta/gamma distinguish receptor families.

    An earlier version listed them as generic words, which collapsed the three opioid
    receptors onto the key "opioid" and the three GABA-A subunits onto "gamma aminobutyric
    acid 2" — reporting a fabricated three-way ambiguity for unambiguous names.
    """
    mu = normalise_target_name("Mu-type opioid receptor")
    kappa = normalise_target_name("Kappa-type opioid receptor")
    delta = normalise_target_name("Delta-type opioid receptor")
    assert len({mu, kappa, delta}) == 3

    alpha = normalise_target_name("Gamma-aminobutyric acid receptor subunit alpha-2")
    beta = normalise_target_name("Gamma-aminobutyric acid receptor subunit beta-2")
    assert alpha != beta


def test_generic_words_are_removed():
    assert "receptor" not in normalise_target_name("5-hydroxytryptamine receptor 2A")
    assert "protein" not in normalise_target_name("Some protein")


# ---------------------------------------------------------------------------
# 2. Species is part of the answer
# ---------------------------------------------------------------------------


def test_human_measurement_is_a_species_match(registry):
    index = build_registry_index(registry)
    result = map_target("5-hydroxytryptamine receptor 2A", ["Homo sapiens"], index)
    assert result.status == "species_match"
    assert result.target_id == "TGT_HTR2A_HUMAN"
    assert result.registry_organism == "Homo sapiens"


def test_rat_measurement_is_a_species_mismatch(registry):
    """The defect this module exists for: a rat measurement of a human target.

    Under the old mapper this row was indistinguishable from a human one and entered the
    evaluation frame as evidence about the human model.
    """
    index = build_registry_index(registry)
    result = map_target("5-hydroxytryptamine receptor 2A", ["Rattus norvegicus"], index)
    assert result.status == "species_mismatch"
    assert result.target_id == "TGT_HTR2A_HUMAN"
    assert "differ from the registry organism" in result.note


def test_bovine_and_frog_are_also_mismatches(registry):
    index = build_registry_index(registry)
    for organism in ("Bos taurus", "Xenopus laevis", "Cavia porcellus", "Mus musculus"):
        result = map_target("5-hydroxytryptamine receptor 2A", [organism], index)
        assert result.status == "species_mismatch", organism


def test_missing_organism_cannot_be_a_match(registry):
    """No organism means no species claim, which is not the same as a match."""
    index = build_registry_index(registry)
    result = map_target("5-hydroxytryptamine receptor 2A", [], index)
    assert result.status == "organism_unknown"
    assert result.target_id == "TGT_HTR2A_HUMAN"


# ---------------------------------------------------------------------------
# 3. Ambiguity is never resolved by picking the first
# ---------------------------------------------------------------------------


def test_ambiguous_name_reports_all_candidates(registry):
    """A name matching several targets must not silently take the first.

    Constructed so two registry records normalise to the same key.
    """
    ambiguous_registry = list(registry) + [
        _Rec("TGT_HTR2A_MOUSE", "HTR2A", "5-hydroxytryptamine receptor 2A"),
    ]
    index = build_registry_index(ambiguous_registry)
    result = map_target("5-hydroxytryptamine receptor 2A", ["Homo sapiens"], index)
    assert result.status == "ambiguous"
    assert result.target_id is None
    assert sorted(result.candidates) == ["TGT_HTR2A_HUMAN", "TGT_HTR2A_MOUSE"]


def test_ambiguous_result_never_has_a_target_id(registry):
    """The type must make it impossible to read a target from an ambiguous mapping."""
    index = build_registry_index(registry + [_Rec("X1", "HTR2A", "5-hydroxytryptamine receptor 2A")])
    result = map_target("5-hydroxytryptamine receptor 2A", ["Homo sapiens"], index)
    assert result.status == "ambiguous"
    assert result.target_id is None


def test_unmapped_name(registry):
    index = build_registry_index(registry)
    result = map_target("Angiotensin-converting enzyme 2", ["Homo sapiens"], index)
    assert result.status == "unmapped"
    assert result.target_id is None


def test_gene_symbol_is_an_accepted_key(registry):
    index = build_registry_index(registry)
    result = map_target("HTR2A", ["Homo sapiens"], index)
    assert result.status == "species_match"
    assert result.target_id == "TGT_HTR2A_HUMAN"
    assert result.matched_on == "gene_symbol"


# ---------------------------------------------------------------------------
# 4. Row-level species, not name-level
# ---------------------------------------------------------------------------


def test_species_is_checked_per_row_not_per_name(registry):
    """The same target name appears with both human and rat rows.

    A name-level species test marks the whole name "matched" as soon as one row is human,
    which passes every rat row for that target. The species verdict has to be per row.
    """
    frame = pd.DataFrame(
        {
            "target_name_raw": ["5-hydroxytryptamine receptor 2A"] * 4,
            "species_raw": [
                "Homo sapiens",
                "Rattus norvegicus",
                "Homo sapiens",
                "Bos taurus",
            ],
            "compound_key": ["IK:A", "IK:B", "IK:C", "IK:D"],
        }
    )
    mapped, _ = map_targets_with_species(frame, registry)
    assert mapped["mapping_status"].tolist() == ["resolved"] * 4
    assert mapped["species_status"].tolist() == [
        "species_match",
        "species_mismatch",
        "species_match",
        "species_mismatch",
    ]
    assert mapped["species_match"].tolist() == [True, False, True, False]


def test_null_species_is_organism_unknown(registry):
    frame = pd.DataFrame(
        {
            "target_name_raw": ["5-hydroxytryptamine receptor 2A"],
            "species_raw": [None],
            "compound_key": ["IK:A"],
        }
    )
    mapped, _ = map_targets_with_species(frame, registry)
    assert mapped["species_status"].tolist() == ["organism_unknown"]
    assert mapped["species_match"].tolist() == [False]


def test_unmapped_rows_have_no_target_id(registry):
    frame = pd.DataFrame(
        {
            "target_name_raw": ["Angiotensin-converting enzyme 2", "HTR2A"],
            "species_raw": ["Homo sapiens", "Homo sapiens"],
            "compound_key": ["IK:A", "IK:B"],
        }
    )
    mapped, _ = map_targets_with_species(frame, registry)
    assert pd.isna(mapped.loc[0, "target_id"])
    assert mapped.loc[1, "target_id"] == "TGT_HTR2A_HUMAN"


# ---------------------------------------------------------------------------
# 5. The report accounts for every loss
# ---------------------------------------------------------------------------


def test_unmapped_rows_are_not_counted_as_species_mismatches(registry):
    """A row lost to the name mapping must not also be lost to a species rule.

    The two counts have to partition the losses, otherwise a reader cannot tell how many
    rows each gate removed.
    """
    frame = pd.DataFrame(
        {
            "target_name_raw": ["Angiotensin-converting enzyme 2"],
            "species_raw": ["Rattus norvegicus"],
            "compound_key": ["IK:A"],
        }
    )
    mapped, _ = map_targets_with_species(frame, registry)
    assert mapped["mapping_status"].tolist() == ["unmapped"]
    assert mapped["species_status"].tolist() == ["not_applicable"]
    assert mapped["species_match"].tolist() == [False]


def test_report_counts_every_outcome(registry):
    frame = pd.DataFrame(
        {
            "target_name_raw": [
                "5-hydroxytryptamine receptor 2A",
                "5-hydroxytryptamine receptor 2A",
                "Angiotensin-converting enzyme 2",
            ],
            "species_raw": ["Homo sapiens", "Rattus norvegicus", "Homo sapiens"],
            "compound_key": ["IK:A", "IK:B", "IK:C"],
        }
    )
    mapped, per_name = map_targets_with_species(frame, registry)
    report = mapping_report(mapped, per_name)

    assert report["rows_resolved"] == 2
    assert report["rows_resolved_and_species_matched"] == 1
    assert report["rows_by_species_status"]["species_match"] == 1
    assert report["rows_by_species_status"]["species_mismatch"] == 1
    assert report["n_unmapped_names"] == 1
    assert report["mapping_rule"]


def test_report_lists_ambiguous_and_unmapped_explicitly(registry):
    frame = pd.DataFrame(
        {
            "target_name_raw": ["Nothing matches this", "5-hydroxytryptamine receptor 2A"],
            "species_raw": ["Homo sapiens", "Homo sapiens"],
            "compound_key": ["IK:A", "IK:B"],
        }
    )
    mapped, per_name = map_targets_with_species(frame, registry)
    report = mapping_report(mapped, per_name)
    assert "Nothing matches this" in report["unmapped_names_sample"]
    assert report["ambiguous_names"] == {}


def test_mapping_result_is_serialisable(registry):
    index = build_registry_index(registry)
    result: MappingResult = map_target("HTR2A", ["Homo sapiens"], index)
    payload = result.to_dict()
    assert payload["status"] == "species_match"
    assert payload["matched_on"] == "gene_symbol"
    assert isinstance(payload["source_organisms"], list)
