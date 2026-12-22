"""Target-registry and taxonomy tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from np_core.targets.registry import TargetRecord, TargetRegistry
from np_core.targets.seed_cns import SEED
from np_core.targets.taxonomy import (
    ASSAY_TECHNIQUES,
    ENDPOINT_KINDS,
    FAMILY_TAXONOMY,
    MECHANISM_VOCABULARY,
    NEUROTRANSMITTER_SYSTEMS,
    validate_family,
)

REGISTRY_PATH = Path(__file__).resolve().parents[3] / "data" / "targets" / "cns_targets.json"


@pytest.fixture(scope="module")
def registry() -> TargetRegistry:
    if not REGISTRY_PATH.exists():
        pytest.skip("target registry not built")
    return TargetRegistry.load(REGISTRY_PATH)


class TestSeedCuration:
    def test_seed_is_non_empty_and_taxonomically_valid(self):
        assert len(SEED) >= 100
        for s in SEED:
            ok, msg = validate_family(s["family"], s["subfamily"])
            assert ok, f"{s['gene']}: {msg}"

    def test_every_seed_has_systems_from_the_vocabulary(self):
        for s in SEED:
            for system in s.get("systems", []):
                assert system in NEUROTRANSMITTER_SYSTEMS, (s["gene"], system)

    def test_no_duplicate_gene_symbols(self):
        genes = [s["gene"] for s in SEED]
        assert len(genes) == len(set(genes))

    def test_family_coverage_spans_all_major_classes(self):
        families = {s["family"] for s in SEED}
        assert {"gpcr", "transporter", "ion_channel", "enzyme"} <= families

    def test_cns_role_values_are_from_the_vocabulary(self):
        for s in SEED:
            assert s.get("cns_role", "primary") in ("primary", "secondary", "peripheral")


class TestBuiltRegistry:
    def test_registry_loads_with_full_family_coverage(self, registry):
        assert len(registry) >= 100
        families = registry.families()
        assert families["gpcr"] >= 50
        assert families["transporter"] >= 15
        assert families["ion_channel"] >= 30

    def test_every_target_has_a_uniprot_accession(self, registry):
        missing = [r.gene_symbol for r in registry if not r.uniprot_id]
        assert missing == [], f"missing UniProt accessions: {missing}"

    def test_uniprot_accessions_look_like_accessions(self, registry):
        import re

        pattern = re.compile(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$")
        bad = [r.uniprot_id for r in registry if r.uniprot_id and not pattern.match(r.uniprot_id)]
        assert bad == []

    def test_resolve_by_all_identity_spaces(self, registry):
        htr2a = registry.by_gene("HTR2A")
        assert htr2a is not None
        assert registry.resolve(htr2a.target_id) is htr2a
        assert registry.resolve(htr2a.gene_symbol) is htr2a
        assert registry.resolve(htr2a.uniprot_id) is htr2a
        assert registry.resolve(htr2a.chembl_target_id) is htr2a

    def test_unknown_returns_none(self, registry):
        assert registry.resolve("NOPE_NOT_A_TARGET") is None

    def test_filter_by_family_and_system(self, registry):
        gpcr = registry.filter(family="gpcr")
        assert gpcr and all(r.family == "gpcr" for r in gpcr)
        sero = registry.filter(system="serotonergic")
        assert sero and all("serotonergic" in r.systems for r in sero)

    def test_coverage_report_is_consistent(self, registry):
        report = registry.coverage_report()
        assert report["n_targets"] == len(registry)
        assert sum(report["families"].values()) == len(registry)

    def test_registry_file_declares_its_identifier_sources(self):
        payload = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        assert "UniProtKB" in " ".join(payload["identifier_sources"])
        assert payload["target_count"] == len(payload["targets"])

    def test_provenance_file_exists_and_matches_target_count(self, registry):
        prov_path = REGISTRY_PATH.parent / "cns_targets.provenance.json"
        assert prov_path.exists()
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))
        assert len(provenance) == len(registry)
        for entry in list(provenance.values())[:5]:
            assert entry["uniprot"]["query"].startswith("gene_exact:")
            assert "retrieved_at" in entry["uniprot"]


class TestRegistryMechanics:
    def test_duplicate_target_ids_are_rejected(self):
        rec = TargetRecord(
            target_id="TGT_X_HUMAN", gene_symbol="X", protein_name="x",
            family="gpcr", subfamily="serotonin", organism="Homo sapiens", taxid=9606,
        )
        with pytest.raises(ValueError):
            TargetRegistry([rec, rec], version="t", source="mem")

    def test_dump_and_reload_round_trip(self, tmp_path, registry):
        path = tmp_path / "reg.json"
        registry.dump(path)
        reloaded = TargetRegistry.load(path)
        assert len(reloaded) == len(registry)
        assert reloaded.by_gene("HTR2A").uniprot_id == registry.by_gene("HTR2A").uniprot_id


class TestTaxonomy:
    def test_every_family_has_at_least_one_subfamily(self):
        for family, subs in FAMILY_TAXONOMY.items():
            assert len(subs) > 0, family

    def test_validate_family_rejects_unknown(self):
        ok, msg = validate_family("gpcr", "not_a_subfamily")
        assert ok is False and "unknown subfamily" in msg
        ok, msg = validate_family("not_a_family", "x")
        assert ok is False and "unknown family" in msg

    def test_mechanism_vocabulary_separates_binding_from_function(self):
        assert "binding" in MECHANISM_VOCABULARY
        assert "functional_agonist" in MECHANISM_VOCABULARY
        assert "functional_antagonist" in MECHANISM_VOCABULARY

    def test_endpoint_kinds_keep_ki_and_ic50_distinct(self):
        assert "ki" in ENDPOINT_KINDS and "ic50" in ENDPOINT_KINDS
        assert "kd" in ENDPOINT_KINDS and "ec50" in ENDPOINT_KINDS

    def test_neurotransmitter_systems_are_unique(self):
        assert len(NEUROTRANSMITTER_SYSTEMS) == len(set(NEUROTRANSMITTER_SYSTEMS))
