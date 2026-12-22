"""Phase 2 external-overlap gate tests.

The leakage gate decides how many external rows are usable, and therefore what the headline
external metric is computed on. Two defects in it were found during Phase 2 and are pinned
here so neither can come back:

1. the tautomer level was **one-sided** — the external canonical tautomer was compared against
   the internal canonical *SMILES*, so a compound written as a non-canonical tautomer on both
   sides was passed through as "new";
2. the audit script and the validation script applied **different** gates, so they reported
   different usable-row counts (6 273 vs 4 164) for the same pair of datasets.

Both are silent under-detection: the metric still computes, and the number is simply too
optimistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from np_core.bench.external_overlap import (
    EXCLUSION_ORDER,
    IDENTITY_SCHEME_VERSION,
    LEVEL_TO_IDENTITY,
    build_training_index,
    exclusion_mask,
    index_fingerprint,
)
from np_core.bench.structure_audit import IDENTITY_LEVELS


# ---------------------------------------------------------------------------
# Fixtures: molecules chosen so each identity level is exercised distinctly
# ---------------------------------------------------------------------------

#: The training corpus. Real InChIKeys, so the gate is tested against real identities rather
#: than invented strings that happen to match. Sodium acetate is stored as its salt form so
#: the desalted level has something to find.
TRAINING = pd.DataFrame(
    {
        "compound_key": [
            "IK:RYYVLZVUVIJVGH-UHFFFAOYSA-N",  # caffeine
            "IK:HEFNNWSXXWATRW-UHFFFAOYSA-N",  # ibuprofen (unspecified stereo)
            "IK:VMHLLURERBWHNL-UHFFFAOYSA-M",  # sodium acetate
        ],
        "canonical_smiles": [
            "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
            "CC(=O)[O-].[Na+]",
        ],
    }
)


@pytest.fixture(scope="module")
def index() -> dict:
    """Training index built without a cache file, so the test is hermetic."""
    return build_training_index(TRAINING)


# ---------------------------------------------------------------------------
# 1. The four levels exist and are consistently named
# ---------------------------------------------------------------------------


def test_exclusion_levels_cover_every_identity_level():
    """Every RDKit identity level has exactly one short report name."""
    assert set(LEVEL_TO_IDENTITY.values()) == set(IDENTITY_LEVELS)
    assert set(LEVEL_TO_IDENTITY) == set(EXCLUSION_ORDER)
    assert len(set(LEVEL_TO_IDENTITY.values())) == len(IDENTITY_LEVELS)


def test_index_reports_a_size_for_every_level(index):
    assert set(index["set_sizes"]) == set(IDENTITY_LEVELS)
    assert index["n_compounds"] == len(TRAINING)


# ---------------------------------------------------------------------------
# 2. Exact identity is caught
# ---------------------------------------------------------------------------


def test_exact_inchikey_is_excluded(index):
    external = pd.DataFrame(
        {
            "compound_key": ["IK:RYYVLZVUVIJVGH-UHFFFAOYSA-N", "IK:SIKJAQJRHWYJAI-UHFFFAOYSA-N"],
            "canonical_smiles": ["Cn1c(=O)c2c(ncn2C)n(C)c1=O", "c1ccc2[nH]ccc2c1"],
        }
    )
    keep, counts, _diag = exclusion_mask(external=external, index=index)
    assert list(keep) == [False, True]
    assert counts["exact"] == 1
    assert sum(counts.values()) == 1


def test_exact_gate_matches_on_structure_not_on_the_declared_key(index):
    """A row whose declared InChIKey is wrong must still be caught by its structure.

    The training index is computed from structures. If the external side were matched only on
    its declared `compound_key` column, a database export with a stale, truncated or absent
    InChIKey would pass the gate untouched — the structure would be a known training compound
    and the row would be scored as if it were new. Matching on the recomputed key as well
    makes the gate symmetric with the index.
    """
    external = pd.DataFrame(
        {
            # declared key does not match the structure it is attached to
            "compound_key": ["IK:AAAAAAAAAAAAAAAA-UHFFFAOYSA-N"],
            "canonical_smiles": ["Cn1c(=O)c2c(ncn2C)n(C)c1=O"],  # caffeine
        }
    )
    keep, counts, _diag = exclusion_mask(external=external, index=index)
    assert not keep[0], "structure matched a training compound but the row was kept"
    assert counts["exact"] == 1


def test_ik_prefix_is_not_part_of_the_identity(index):
    """`compound_key` carries an `IK:` prefix; the index must not store it.

    A prefix mismatch would make the exact gate match nothing at all — a gate that silently
    passes every row is the worst failure mode available here. Both spellings must match.
    """
    external = pd.DataFrame(
        {
            "compound_key": ["RYYVLZVUVIJVGH-UHFFFAOYSA-N", "IK:RYYVLZVUVIJVGH-UHFFFAOYSA-N"],
            "canonical_smiles": ["Cn1c(=O)c2c(ncn2C)n(C)c1=O", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"],
        }
    )
    keep, counts, _diag = exclusion_mask(external=external, index=index)
    assert counts["exact"] == 2
    assert not keep.any()


# ---------------------------------------------------------------------------
# 3. The tautomer gate is symmetric — the Phase 2 defect
# ---------------------------------------------------------------------------


def test_tautomer_gate_compares_tautomer_to_tautomer_not_to_smiles():
    """A tautomer match must be found even when neither side is written canonically.

    This is the regression test for the one-sided gate. The training set stores one
    tautomer; the external row stores a *different* writing of the same molecule. Comparing
    external-tautomer against internal-SMILES misses it; comparing both through RDKit's
    canonicaliser finds it.
    """
    # 2-hydroxypyridine vs 2-pyridone: same molecule, different tautomer, different SMILES
    training = pd.DataFrame(
        {
            "compound_key": ["IK:UBQKCCHYAOITMY-UHFFFAOYSA-N"],
            "canonical_smiles": ["Oc1ccccn1"],  # the hydroxy form
        }
    )
    idx = build_training_index(training)
    external = pd.DataFrame(
        {
            "compound_key": ["IK:UBQKCCHYAOITMY-UHFFFAOYSA-Z"],  # deliberately not matching
            "canonical_smiles": ["O=c1cccc[nH]1"],  # the pyridone form
        }
    )
    keep, counts, _diag = exclusion_mask(external=external, index=idx)
    # whichever level fires, the row must be excluded — that is the point
    assert not keep[0], "a tautomer of a training compound was treated as a new compound"
    assert sum(counts.values()) == 1


def test_symmetric_gate_never_excludes_fewer_rows_than_the_one_sided_one():
    """Symmetrising the tautomer level can only add exclusions, never remove them.

    The old gate tested `external_tautomer in internal_canonical_smiles`; the new one tests
    `external_tautomer in internal_tautomers`. The internal tautomer set is produced by
    canonicalising the internal structure, so it contains the canonical form of that
    molecule — which is what the old gate compared against, and often more than that. The
    excluded count is therefore monotone non-decreasing.

    The pyridinone/hydroxypyridine pair makes the difference concrete: the training structure
    is written `Oc1ccccn1` and canonicalises to `O=c1cccc[nH]1`, so an external row written as
    the hydroxy form is **missed** by a canonical-SMILES comparison and **caught** by a
    tautomer-set comparison.
    """
    training = pd.DataFrame(
        {
            "compound_key": ["IK:UBQKCCHYAOITMY-UHFFFAOYSA-N"],
            "canonical_smiles": ["Oc1ccccn1"],
        }
    )
    idx = build_training_index(training)
    tautomers = set(idx["sets"]["tautomer"])
    canonical_smiles = set(training["canonical_smiles"])

    external = pd.DataFrame(
        {
            "compound_key": ["IK:UBQKCCHYAOITMY-UHFFFAOYSA-Q"],
            "canonical_smiles": ["Oc1ccccn1"],  # the same writing as the training row
        }
    )
    keep, counts, _diag = exclusion_mask(external=external, index=idx)
    assert not keep[0]

    # the one-sided test compared against the raw SMILES; show that it is a strictly
    # weaker set than the canonicalised one for this molecule
    assert "Oc1ccccn1" not in tautomers, (
        "the internal tautomer set should hold the canonical form, not the raw string"
    )
    assert tautomers - canonical_smiles, (
        "the canonicalised tautomer set must contain forms the raw SMILES does not"
    )


# ---------------------------------------------------------------------------
# 4. Counts partition the excluded rows
# ---------------------------------------------------------------------------


def test_exclusion_counts_sum_to_removed_rows(index):
    """The four reported counts must add up to the rows actually removed.

    A row matching several levels is attributed once, to the strictest. Without that, the
    numbers on the documentation page would not reconcile with the frame size.
    """
    external = pd.DataFrame(
        {
            "compound_key": [
                "IK:RYYVLZVUVIJVGH-UHFFFAOYSA-N",   # exact match
                "IK:HEFNNWSXXWATRW-SNVBAGLBSA-N",   # skeleton match (stereo differs)
                "IK:SIKJAQJRHWYJAI-UHFFFAOYSA-N",   # new
                "IK:KXDAEFPNCMNJSK-UHFFFAOYSA-N",   # new
            ],
            "canonical_smiles": [
                "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
                "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
                "c1ccc2[nH]ccc2c1",
                "O=C(N)c1ccccc1",
            ],
        }
    )
    keep, counts, _diag = exclusion_mask(external=external, index=index)
    assert int((~keep).sum()) == sum(counts.values())
    assert counts["exact"] == 1
    assert counts["skeleton"] == 1


def test_kept_rows_are_the_ones_matching_no_level(index):
    external = pd.DataFrame(
        {
            "compound_key": ["IK:SIKJAQJRHWYJAI-UHFFFAOYSA-N"],
            "canonical_smiles": ["c1ccc2[nH]ccc2c1"],
        }
    )
    keep, counts, _diag = exclusion_mask(external=external, index=index)
    assert bool(keep[0]) is True
    assert sum(counts.values()) == 0


def test_cache_key_carries_the_identity_scheme_version():
    """A change to how identities are derived must invalidate the cached index.

    The index is expensive and cached on disk. If the cache key covered only the compound
    set, changing the derivation — as happened when the desalted level started uncharging —
    would keep serving an index built by the old scheme, and the gate would silently test
    the wrong identities. The scheme version is in the key so that cannot happen.
    """
    assert IDENTITY_SCHEME_VERSION
    same_keys = ["IK:A", "IK:B"]
    assert index_fingerprint(same_keys) == index_fingerprint(same_keys)
    # the fingerprint must be a function of the version, not only of the keys
    import np_core.bench.external_overlap as mod

    original = mod.IDENTITY_SCHEME_VERSION
    try:
        before = index_fingerprint(same_keys)
        mod.IDENTITY_SCHEME_VERSION = original + "-bumped"
        after = index_fingerprint(same_keys)
    finally:
        mod.IDENTITY_SCHEME_VERSION = original
    assert before != after, "the cache key does not depend on the identity scheme version"


def test_salt_form_is_excluded_by_the_desalted_level(index):
    """Sodium acetate in training must exclude acetic acid in the external set.

    Stripping the counterion without neutralising leaves `CC(=O)[O-]` against `CC(=O)O`, so
    the salt and its free acid never match — and this is the one pair the level is named for.
    Measured on the PDSP set the level removed 0 rows before the fix.
    """
    external = pd.DataFrame(
        {
            "compound_key": ["IK:QTBSBXVTEAMEQO-UHFFFAOYSA-N"],  # acetic acid
            "canonical_smiles": ["CC(=O)O"],
        }
    )
    keep, counts, _diag = exclusion_mask(external=external, index=index)
    assert not keep[0]
    assert counts["desalted"] == 1


# ---------------------------------------------------------------------------
# 5. The index is keyed to the dataset, so a stale cache cannot be reused
# ---------------------------------------------------------------------------


def test_fingerprint_changes_when_the_compound_set_changes():
    a = index_fingerprint(["IK:A", "IK:B"])
    b = index_fingerprint(["IK:A", "IK:B", "IK:C"])
    assert a != b


def test_fingerprint_is_order_independent():
    """The cache key must not depend on row order; the same set is the same index."""
    assert index_fingerprint(["IK:B", "IK:A"]) == index_fingerprint(["IK:A", "IK:B"])


def test_stale_cache_is_rebuilt_rather_than_reused(tmp_path):
    """A cache written for a different training set must not be trusted.

    Silently reusing a stale identity index would make the leakage gate test the wrong
    dataset while still reporting a confident number.
    """
    cache = tmp_path / "index.json"
    first = build_training_index(TRAINING, cache_path=cache)
    assert cache.exists()

    other = pd.DataFrame(
        {
            "compound_key": ["IK:DIFFERENT00000000-UHFFFAOYSA-N"],
            "canonical_smiles": ["c1ccccc1"],
        }
    )
    second = build_training_index(other, cache_path=cache)
    assert second["fingerprint"] != first["fingerprint"]
    assert second["n_compounds"] == 1


def test_cache_hit_returns_the_same_index(tmp_path):
    cache = tmp_path / "index.json"
    first = build_training_index(TRAINING, cache_path=cache)
    second = build_training_index(TRAINING, cache_path=cache)
    assert first["fingerprint"] == second["fingerprint"]
    assert first["sets"] == second["sets"]


# ---------------------------------------------------------------------------
# 6. A malformed structure does not become a wildcard match
# ---------------------------------------------------------------------------


def test_unparseable_smiles_is_not_treated_as_a_match(index):
    """RDKit cannot derive an identity for a broken structure.

    The fallback keeps the raw string as its own identity. It must therefore match nothing
    in training rather than matching everything, which an empty string would do.
    """
    external = pd.DataFrame(
        {
            "compound_key": ["IK:BROKEN00000000000-UHFFFAOYSA-N"],
            "canonical_smiles": ["this-is-not-a-molecule"],
        }
    )
    keep, counts, _diag = exclusion_mask(external=external, index=index)
    assert bool(keep[0]) is True
    assert sum(counts.values()) == 0


# ---------------------------------------------------------------------------
# 7. Declared vs derived InChIKey (finding A4)
# ---------------------------------------------------------------------------


def test_declared_key_conflict_is_detected(index):
    """A row whose declared key disagrees with its structure must still be caught.

    The training index is computed from structures. A row whose declared key says
    "something else" but whose SMILES is a training compound is a training compound; if the
    gate consulted only the declared key it would score it as new.
    """
    external = pd.DataFrame(
        {
            "compound_key": ["IK:AAAAAAAAAAAAAAAA-UHFFFAOYSA-N"],
            # declared key claims a different molecule entirely
            "inchikey_declared": ["AAAAAAAAAAAAAAAA-UHFFFAOYSA-N"],
            "canonical_smiles": ["Cn1c(=O)c2c(ncn2C)n(C)c1=O"],  # caffeine, in training
        }
    )
    keep, counts, diag = exclusion_mask(external=external, index=index)
    assert not keep[0], "structure matched a training compound but the row was kept"
    assert counts["exact"] == 1
    assert diag["inchikey_conflicts"] == 1


def test_declared_key_alone_can_exclude(index):
    """A row whose structure is new but whose declared key is a training compound is
    excluded too: the two keys are two claims, and either one identifies the compound."""
    external = pd.DataFrame(
        {
            "compound_key": ["IK:SIKJAQJRHWYJAI-UHFFFAOYSA-N"],
            # declared key is caffeine's, structure is indole
            "inchikey_declared": ["RYYVLZVUVIJVGH-UHFFFAOYSA-N"],
            "canonical_smiles": ["c1ccc2[nH]ccc2c1"],
        }
    )
    keep, counts, diag = exclusion_mask(external=external, index=index)
    assert not keep[0]
    assert counts["exact"] == 1
    assert diag["inchikey_conflicts"] == 1


def test_agreeing_keys_are_not_reported_as_conflicts(index):
    external = pd.DataFrame(
        {
            "compound_key": ["IK:RYYVLZVUVIJVGH-UHFFFAOYSA-N"],
            "inchikey_declared": ["RYYVLZVUVIJVGH-UHFFFAOYSA-N"],
            "canonical_smiles": ["Cn1c(=O)c2c(ncn2C)n(C)c1=O"],
        }
    )
    keep, counts, diag = exclusion_mask(external=external, index=index)
    assert not keep[0]
    assert diag["inchikey_conflicts"] == 0


def test_missing_declared_key_falls_back_without_inventing_a_conflict(index):
    """A frame without the declared column must still gate on the derived key."""
    external = pd.DataFrame(
        {
            "compound_key": ["IK:RYYVLZVUVIJVGH-UHFFFAOYSA-N"],
            "canonical_smiles": ["Cn1c(=O)c2c(ncn2C)n(C)c1=O"],
        }
    )
    keep, counts, diag = exclusion_mask(external=external, index=index)
    assert not keep[0]
    assert diag["declared_key_used"] is False
    assert diag["inchikey_conflicts"] == 0
