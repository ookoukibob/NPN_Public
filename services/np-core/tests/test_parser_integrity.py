"""Parser-integrity regressions: relation operators, exponents, and the filter partition.

These are not general ingestion tests (those live in `test_data.py`); each one pins a
measured defect or a measured total, so that a future change to the parser either keeps
the number or fails loudly here:

* four raw records with `standard_relation = ">>"` were stored as `qualifier = "="` in
  the shipped artifact;
* 153 built rows carried a logged potency as a nanomolar concentration, up to 1e28 nM;
* five further log records had their exponent copied through unchanged;
* the build's drop side is a partition of 4 976 + 362 records with a stated reason each.

The whole-corpus assertions run against the cached ChEMBL payloads; they are skipped
when the cache is absent, exactly like the existing cache-backed tests.
"""

from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from np_core.data.chembl import (
    MOLAR_CEILING_NM,
    RELATION_OPERATORS,
    _log_form,
    _parse_decimal,
    _parse_relation,
    _qualifier,
    activity_to_evidence,
    evidence_to_frame,
    parse_measurement,
    provenance_from_chain,
)
from np_core.evidence.model import Endpoint, Qualifier

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "cache" / "chembl_activities"
PARQUET = Path(__file__).resolve().parents[3] / "data" / "datasets" / "cns_chembl_v1.activities.parquet"

pytestmark = pytest.mark.skipif(not CACHE.exists(), reason="no cached ChEMBL payloads")

#: The four records the shipped artifact promoted to `=`.
NOT_DETERMINED_IDS = ("390995", "390996", "390997", "93691")

#: Three of the 153 exponent-corrupted rows, from the defect report.
EXPONENT_IDS = ("830140", "833644", "852691")

#: The build as shipped.
SHIPPED_RAW = 97_339
SHIPPED_KEPT = 92_363
SHIPPED_DROPPED = 4_976
#: Rows present in the shipped artifact that the current parser refuses. This is a defect in the
#: artifact, not a target: 198 non-positive + 155 implausible + 5 log-inconsistent + 4 not-determined
#: relations. Named so the number appears in one place and any change is deliberate.
SHIPPED_DEFICIT = 362


def _activity(**overrides) -> dict:
    base = {
        "activity_id": 1,
        "assay_chembl_id": "CHEMBL616136",
        "assay_description": "Affinity for 5-hydroxytryptamine 1A receptor subtype",
        "assay_type": "B",
        "target_chembl_id": "CHEMBL214",
        "target_organism": "Homo sapiens",
        "standard_type": "Ki",
        "standard_value": "72.0",
        "standard_units": "nM",
        "standard_relation": "=",
        "type": "Ki",
        "value": "72.0",
        "units": "nM",
        "relation": "=",
        "document_chembl_id": "CHEMBL1150041",
        "document_journal": "Bioorg Med Chem Lett",
        "document_year": 1997,
        "canonical_smiles": "COc1ccc(NC(=O)c2ccc(-c3ccc(-c4noc(C)n4)cc3C)cc2)cc1N1CCN(C)CC1",
        "action_type": None,
        "bao_label": "single protein format",
        "activity_comment": None,
        "data_validity_comment": None,
        "assay_variant_mutation": None,
    }
    base.update(overrides)
    return base


@pytest.fixture(scope="module")
def raw_index() -> dict[str, dict]:
    """Raw records the shipped v1 build was produced from.

    Scoped to the v1 manifest's per-target counts; see _v1_scope_records for why the live cache
    is no longer the right population for this reconstruction.
    """
    return _v1_scope_records()


def _v1_scope_records() -> dict[str, dict]:
    """The raw records the **shipped v1 build** was produced from.

    The cache is no longer the cache v1 was built from. Every target had originally been fetched as
    a single page, 82 of 139 were truncated at exactly 1000 rows, and later work paged through the
    remainder — so the live cache now holds far more activities than the 97,339 v1 used.

    The tests in this module are a historical reconstruction of *that build*, so they must be
    scoped to the records it actually saw. The scope is derived from the v1 manifest's per-target
    `fetched` counts rather than hardcoded, and fails loudly if the cache ever loses records the
    build depended on.
    """
    manifest_path = ROOT / "data" / "datasets" / "cns_chembl_v1.manifest.json"
    if not manifest_path.exists():
        return raw_index_fallback()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    per_target = {
        str(r.get("chembl_target_id") or ""): int(r.get("fetched") or 0)
        for r in (manifest.get("ingestion_reports") or [])
    }
    if not per_target:
        return raw_index_fallback()

    by_target: dict[str, list[dict]] = {}
    for path in sorted(CACHE.glob("chembl_act_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for activity in payload.get("activities") or []:
            tid = str(activity.get("target_chembl_id") or "")
            by_target.setdefault(tid, []).append(activity)

    scoped: list[dict] = []
    for tid, expected in per_target.items():
        rows = by_target.get(tid, [])
        if expected and len(rows) < expected:
            raise AssertionError(
                f"target {tid}: cache holds {len(rows)} records, the v1 build used {expected}"
            )
        scoped.extend(rows[:expected] if len(rows) > expected else rows)
    return {str(a.get("activity_id")): a for a in scoped}


def raw_index_fallback() -> dict[str, dict]:
    records: list[dict] = []
    for path in sorted(CACHE.glob("chembl_act_*.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8")).get("activities") or [])
    return {str(a.get("activity_id")): a for a in records}


@pytest.fixture(scope="module")
def structure_refusals(raw_index: dict[str, dict]) -> dict[str, str]:
    """SMILES the standardizer refuses, scanned over the plausible candidates only.

    A SMILES string is never shorter than its atom count, so a structure above the
    400-atom limit cannot be shorter than 400 characters. Scanning the long strings
    therefore finds every oversized structure; `scripts/audit_parser_integrity.py
    --deep` runs the same check over all 52 628 SMILES and finds the same one.
    """
    from np_core.chem.standardize import standardize

    failures: dict[str, str] = {}
    for record in raw_index.values():
        smiles = record.get("canonical_smiles")
        if not smiles or len(smiles) < 400 or smiles in failures:
            continue
        try:
            standardize(smiles, compute_tautomer=False)
        except Exception as exc:  # noqa: BLE001 - the refusal itself is the datum
            failures[smiles] = f"{type(exc).__name__}: {exc}"
    return failures


@pytest.fixture(scope="module")
def corpus(raw_index: dict[str, dict], structure_refusals: dict[str, str]) -> dict:
    """One classification pass over the corpus, shared by the aggregate tests."""
    measurements = {aid: parse_measurement(a) for aid, a in raw_index.items()}
    buckets: Counter[str] = Counter()
    for aid, record in raw_index.items():
        if not record.get("canonical_smiles"):
            buckets["no_smiles"] += 1
        elif record["canonical_smiles"] in structure_refusals:
            buckets["unparseable_structure"] += 1
        else:
            measurement = measurements[aid]
            buckets[measurement.reason or "kept"] += 1
    return {"measurements": measurements, "buckets": buckets, "n": len(raw_index)}


@pytest.fixture(scope="module")
def shipped_ids() -> set[str]:
    if not PARQUET.exists():
        pytest.skip("shipped artifact absent")
    import pandas as pd

    frame = pd.read_parquet(PARQUET, columns=["source_record_id"])
    return set(frame["source_record_id"].astype(str))


# --------------------------------------------------------------------------- #
# Defect 1 — the relation operator
# --------------------------------------------------------------------------- #
class TestNotDeterminedRelation:
    def test_the_four_records_are_reproduced_from_the_source(self, raw_index):
        """`>>` is ChEMBL's "not determined"; all four carry a reported number."""
        found = [aid for aid in NOT_DETERMINED_IDS
                 if raw_index[aid].get("standard_relation") == ">>"]
        assert found == list(NOT_DETERMINED_IDS)

    @pytest.mark.parametrize("activity_id", NOT_DETERMINED_IDS)
    def test_parser_marks_them_not_determined(self, activity_id, raw_index):
        measurement = parse_measurement(raw_index[activity_id])
        assert measurement.relation.raw == ">>"
        assert measurement.relation.outcome == "not_determined"
        assert measurement.relation.qualifier is None
        assert measurement.parse_status == "relation_not_determined"
        assert measurement.quarantined is True
        assert measurement.reason == "unmapped_relation"

    @pytest.mark.parametrize("activity_id", NOT_DETERMINED_IDS)
    def test_they_never_become_an_equality(self, activity_id, raw_index):
        """The regression the shipped artifact exhibits: 200 nM Ki stored as exact."""
        evidence, reason = activity_to_evidence(
            raw_index[activity_id], target_id="TGT_CHRM2_HUMAN", compound_key="IK:X"
        )
        assert evidence is None
        assert reason == "unmapped_relation"

    def test_qualifier_table_has_no_default(self):
        assert _qualifier(">>") is None
        assert _qualifier("--") is None
        assert _qualifier("approx") is None
        assert _qualifier("ND") is None
        # ... while every operator it does know still maps.
        for operator, (_outcome, qualifier) in RELATION_OPERATORS.items():
            assert _qualifier(operator) is qualifier

    def test_no_corpus_record_with_a_bang_relation_is_exact(self, corpus, raw_index):
        """Whole-corpus guard: nothing whose relation is `>>` or `--` can be built."""
        offenders = []
        for aid, measurement in corpus["measurements"].items():
            if raw_index[aid].get("standard_relation") in (">>", "--"):
                if not measurement.quarantined:
                    offenders.append(aid)
        assert offenders == []
        assert len([a for a in raw_index.values() if a.get("standard_relation") == ">>"]) == 4


class TestUnrecognisedRelation:
    def test_unknown_operator_is_unrecognised_not_exact(self):
        measurement = parse_measurement(_activity(standard_relation="≠"))
        assert measurement.relation.outcome == "unrecognised"
        assert measurement.relation.qualifier is None
        assert measurement.reason == "unmapped_relation"

    def test_unparseable_raw_relation_behind_an_empty_standard_field(self):
        """The raw field may carry syntax we do not understand; empty is not '='."""
        measurement = parse_measurement(
            _activity(standard_relation="", relation="--")
        )
        assert measurement.relation.source_field == "relation"
        assert measurement.relation.outcome == "not_determined"
        assert measurement.relation.qualifier is None
        assert measurement.quarantined is True

    def test_absent_relation_is_explicit(self):
        measurement = parse_measurement(_activity(standard_relation=None, relation=None))
        assert measurement.relation.outcome == "absent"
        assert measurement.relation.qualifier is Qualifier.UNSPECIFIED
        assert measurement.quarantined is False


# --------------------------------------------------------------------------- #
# Defect 2 — exponents
# --------------------------------------------------------------------------- #
class TestExponentCorruption:
    def test_the_corpus_contains_exactly_153(self, corpus):
        implausible = [m for m in corpus["measurements"].values()
                       if m.parse_status == "implausible_magnitude"]
        log_rows = [m for m in implausible
                    if m.log_form is not None and m.exponent is not None and m.exponent > 0]
        linear_rows = [m for m in implausible if m not in log_rows]
        assert len(log_rows) == 153
        assert len(linear_rows) == 2  # EC50 = 9.1 M and 8.3 M on CHEMBL2034
        assert len(implausible) == 155

    @pytest.mark.parametrize("activity_id", EXPONENT_IDS)
    def test_named_records_carry_the_exponent_as_provenance(self, activity_id, raw_index):
        record = raw_index[activity_id]
        measurement = parse_measurement(record)
        assert measurement.parse_status == "implausible_magnitude"
        assert measurement.reason == "implausible_magnitude"
        assert measurement.log_form == "log10"
        assert measurement.log_label == "Log IC50"
        assert measurement.exponent == Decimal(str(record["value"]))
        # the published nanomolar value is 10**(exponent + 9), i.e. a molar potency > 1 M
        assert measurement.value_published_nm == Decimal(str(record["standard_value"]))
        assert measurement.value_published_nm > MOLAR_CEILING_NM
        assert measurement.value_reconstructed_nm is not None
        assert Decimal("0.99") < measurement.reconstruction_ratio < Decimal("1.01")

    @pytest.mark.parametrize("activity_id", EXPONENT_IDS)
    def test_named_records_are_quarantined_not_clamped(self, activity_id, raw_index):
        evidence, reason = activity_to_evidence(
            raw_index[activity_id], target_id="TGT_HTR2C_HUMAN", compound_key="IK:X"
        )
        assert evidence is None
        assert reason == "implausible_magnitude"

    def test_the_parser_cannot_emit_a_row_above_the_ceiling(self, corpus):
        built = [m for m in corpus["measurements"].values() if not m.quarantined]
        assert built
        for measurement in built:
            if measurement.endpoint in (Endpoint.KI, Endpoint.KD, Endpoint.IC50, Endpoint.EC50):
                assert measurement.quantity is not None
                assert measurement.quantity > 0
                assert measurement.quantity <= MOLAR_CEILING_NM

    def test_exponent_copied_through_unchanged_is_caught(self, corpus, raw_index):
        """`Log Ki 26` stored as `26 nM`: no ceiling catches it, the reconstruction does."""
        stuck = [aid for aid, m in corpus["measurements"].items()
                 if m.parse_status == "log_transform_inconsistent"]
        assert len(stuck) == 5
        for aid in stuck:
            record = raw_index[aid]
            assert record["standard_value"] == record["value"]

    def test_tolerance_does_not_quarantine_ordinary_potencies(self, corpus):
        ok = [m for m in corpus["measurements"].values()
              if m.parse_status in ("ok_log_molar", "log_exponent_absent")]
        assert len(ok) > 16_000
        for measurement in ok:
            if measurement.reconstruction_ratio is not None:
                assert Decimal("0.5") < measurement.reconstruction_ratio < Decimal("2")


# --------------------------------------------------------------------------- #
# A valid record must be untouched
# --------------------------------------------------------------------------- #
class TestValidRecordsAreUnaffected:
    def test_linear_record_is_unchanged(self):
        evidence, reason = activity_to_evidence(
            _activity(), target_id="TGT_HTR1A_HUMAN", compound_key="IK:X"
        )
        assert reason == ""
        assert evidence is not None
        assert evidence.value == 72.0
        assert evidence.unit == "nM"
        assert evidence.qualifier is Qualifier.EXACT

    def test_real_log_record_keeps_the_published_value(self, raw_index):
        """A log record whose exponent is negative is ordinary data, not corruption."""
        evidence, reason = activity_to_evidence(
            raw_index["830138"], target_id="TGT_HTR2C_HUMAN", compound_key="IK:X"
        )
        assert reason == ""
        assert evidence is not None
        assert evidence.value == pytest.approx(35481.34)
        assert evidence.unit == "nM"
        measurement = parse_measurement(raw_index["830138"])
        assert measurement.parse_status == "ok_log_molar"
        assert measurement.exponent == Decimal("-4.45")
        assert measurement.value_reconstructed_nm is not None

    def test_percent_endpoint_is_not_converted(self):
        measurement = parse_measurement(
            _activity(standard_type="% inhibition", standard_value="88", standard_units="%")
        )
        assert measurement.parse_status == "ok_percent"
        assert measurement.quantity == Decimal("88")
        assert measurement.unit_stored == "%"
        assert measurement.quarantined is False

    def test_provenance_survives_into_the_frame(self):
        evidence, _ = activity_to_evidence(_activity(), target_id="T", compound_key="K")
        assert evidence is not None
        provenance = provenance_from_chain(evidence.transform_chain)
        assert provenance["relation_raw"] == "="
        assert provenance["relation_outcome"] == "exact"
        assert provenance["value_raw"] == "72.0"
        assert provenance["units_raw"] == "nM"
        assert provenance["parse_status"] == "ok_linear"
        assert provenance["value_stored"] == "72"
        frame = evidence_to_frame([evidence])
        assert frame.loc[0, "relation_raw"] == "="
        assert frame.loc[0, "parse_status"] == "ok_linear"
        assert "activity_comment" in frame.columns


# --------------------------------------------------------------------------- #
# Decimal parsing
# --------------------------------------------------------------------------- #
class TestDecimalParsing:
    def test_digits_are_not_lost(self):
        """`float` cannot hold 12882495516931.32; the parser must."""
        parsed = _parse_decimal("12882495516931.32")
        assert parsed.status == "ok"
        assert parsed.value == Decimal("12882495516931.32")
        assert str(parsed.value) == "12882495516931.32"

    @pytest.mark.parametrize(
        "raw,status",
        [(None, "absent"), ("", "absent"), ("abc", "not_numeric"),
         ("nan", "non_finite"), ("inf", "non_finite")],
    )
    def test_non_values_are_named(self, raw, status):
        parsed = _parse_decimal(raw)
        assert parsed.status == status
        assert parsed.value is None


# --------------------------------------------------------------------------- #
# The partition
# --------------------------------------------------------------------------- #
class TestPartition:
    def test_corpus_partition_totals(self, corpus):
        buckets = corpus["buckets"]
        assert corpus["n"] == SHIPPED_RAW
        assert sum(buckets.values()) == SHIPPED_RAW
        # the shipped filter's own buckets, unchanged
        assert buckets["no_value"] == 4_741
        assert buckets["no_smiles"] == 137
        assert buckets["unconvertible_unit"] == 84
        assert buckets["percent_unit"] == 6
        assert buckets["unparseable_structure"] == 6
        assert buckets["unmapped_relation"] == 6
        # the buckets the old parser could not distinguish
        assert buckets["implausible_magnitude"] == 155
        assert buckets["non_positive_value"] == 198
        assert buckets["log_transform_inconsistent"] == 5

    def test_kept_count_is_the_arithmetic_of_the_drops(self, corpus):
        buckets = corpus["buckets"]
        dropped = sum(count for bucket, count in buckets.items() if bucket != "kept")
        assert buckets["kept"] + dropped == SHIPPED_RAW
        # 92,363 shipped - (4 relations + 155 magnitudes + 198 non-positive + 5 log).
        #
        # This 362-row gap is NOT a property to be proud of: it is the measured proof that the
        # shipped artifact contains 362 rows the current parser refuses. The assertion is kept
        # because a change in the gap means the parser or the artifact moved, and either deserves
        # attention - but the test is named for what it documents, not as a correctness claim.
        assert buckets["kept"] == SHIPPED_KEPT - SHIPPED_DEFICIT == 92_001

    def test_the_artifacts_own_drops_reproduce_the_claimed_partition(
        self, raw_index, shipped_ids, corpus, structure_refusals
    ):
        """4 976 dropped: 4 743 no value, 137 no SMILES, 84 unit, 6 percent-unit, 6 oversized."""
        dropped = [aid for aid in raw_index if aid not in shipped_ids]
        assert len(dropped) == SHIPPED_DROPPED
        reclassified: Counter[str] = Counter()
        for aid in dropped:
            smiles = raw_index[aid].get("canonical_smiles")
            if not smiles:
                reclassified["no_smiles"] += 1
            elif smiles in structure_refusals:
                reclassified["unparseable_structure"] += 1
            else:
                measurement = corpus["measurements"][aid]
                reclassified[measurement.reason or "kept"] += 1
        assert reclassified["kept"] == 0
        assert sum(reclassified.values()) == SHIPPED_DROPPED
        # the two `--` records carry no value and are now attributed to the relation
        assert reclassified["no_value"] + reclassified["unmapped_relation"] == 4_743
        assert reclassified["no_smiles"] == 137
        assert reclassified["unconvertible_unit"] == 84
        assert reclassified["percent_unit"] == 6
        assert reclassified["unparseable_structure"] == 6

    def test_the_six_ambiguous_unit_rows_are_one_oversized_peptide(
        self, raw_index, structure_refusals
    ):
        """`dropped_ambiguous_unit = 6` was a mislabel: the unit was nM all along."""
        assert len(structure_refusals) == 1
        (smiles, failure), = structure_refusals.items()
        assert "530 atoms" in failure
        ids = {aid for aid, a in raw_index.items() if a.get("canonical_smiles") == smiles}
        assert len(ids) == 6
        for aid in ids:
            assert (raw_index[aid].get("standard_units") or "").strip() == "nM"


class TestAbsentRelation:
    """A reported number with no stated relation is not an equality.

    The shipped build published 2 172 such rows as `qualifier = "="`. Silence from the
    source is not a claim of exactness; it is its own state (`UNSPECIFIED`), and the row
    is retained, because the number itself is a real measurement.
    """

    def test_qualifier_none_is_not_exact(self):
        assert _qualifier(None) is not Qualifier.EXACT
        assert _qualifier(None) is Qualifier.UNSPECIFIED
        assert _qualifier("") is Qualifier.UNSPECIFIED
        # an unrecognised relation is still a refusal, not a state
        assert _qualifier(">>") is None
        assert _qualifier("bogus") is None

    def test_absent_relation_row_is_retained_with_an_honest_qualifier(self):
        evidence, reason = activity_to_evidence(
            _activity(standard_relation=None, relation=None),
            target_id="TGT_SLC5A7_HUMAN",
            compound_key="IK:X",
        )
        assert reason == ""
        assert evidence is not None
        assert evidence.qualifier is Qualifier.UNSPECIFIED
        assert evidence.qualifier is not Qualifier.EXACT
        assert evidence.is_censored is True
        # the measurement itself is untouched
        assert evidence.value == 72.0
        provenance = provenance_from_chain(evidence.transform_chain)
        assert provenance["relation_outcome"] == "absent"
        assert provenance["relation_raw"] == ""
        assert provenance["parse_status"] == "ok_linear"

    def test_the_2172_rows_are_reproduced_from_the_artifact(
        self, raw_index, shipped_ids, corpus
    ):
        """2 172 built rows have a null `standard_relation`; all were stored as '='."""
        assert len(shipped_ids) == SHIPPED_KEPT
        absent = [aid for aid in shipped_ids
                  if raw_index[aid].get("standard_relation") is None]
        assert len(absent) == 2_172
        # none of them may be promoted to an equality by the parser
        promoted = [aid for aid in absent
                    if not corpus["measurements"][aid].quarantined
                    and corpus["measurements"][aid].relation.qualifier is Qualifier.EXACT]
        assert promoted == []
        retained = [aid for aid in absent if not corpus["measurements"][aid].quarantined]
        relabelled = [aid for aid in retained
                      if corpus["measurements"][aid].relation.qualifier is Qualifier.UNSPECIFIED]
        # every retained row keeps the honest qualifier; the rest fail a *value* rule
        assert len(retained) == len(relabelled)
        assert len(retained) < len(absent)  # 189 of them are non-positive values

    def test_absent_relation_disappears_from_the_exact_count(self, raw_index, corpus):
        """Counting `qualifier is EXACT` must no longer include the absent-relation rows."""
        exact_with_absent_relation = [
            aid for aid, m in corpus["measurements"].items()
            if not m.quarantined
            and m.relation.qualifier is Qualifier.EXACT
            and raw_index[aid].get("standard_relation") is None
        ]
        assert exact_with_absent_relation == []


# --------------------------------------------------------------------------- #
# Log-type label recognition
# --------------------------------------------------------------------------- #
class TestLogLabelRecognition:
    @pytest.mark.parametrize(
        "label,expected",
        [
            ("Log Ki", ("log10", "M", "Log Ki")),
            ("Log IC50(nM)", ("log10", "nM", "Log IC50(nM)")),
            ("-Log IC50", ("negative_log10", "M", "-Log IC50")),
            ("pIC50", ("negative_log10", "M", "pIC50")),
            ("pIC50(uM)", ("negative_log10", "uM", "pIC50(uM)")),
            ("pA2", ("negative_log10", "M", "pA2")),
        ],
    )
    def test_shapes_present_in_the_source(self, label, expected):
        assert _log_form({"type": label}) == expected

    @pytest.mark.parametrize("label", ["IC50", "Ki", "Potency", "Log S", "Log K'", "", "pEC50 ratio"])
    def test_non_log_labels_are_not_treated_as_exponents(self, label):
        assert _log_form({"type": label}) is None
