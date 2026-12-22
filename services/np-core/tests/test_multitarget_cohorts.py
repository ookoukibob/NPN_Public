"""Multi-target cohort invariants, checked against PostgreSQL.

These tests exist because Phase 3.5's whole claim is that the SAME infrastructure produces several
cohorts without silently changing scientific definitions. A test that only checked one target would
not demonstrate that, so every assertion is parameterised over the registry.

The failures they guard against are the ones this project has actually produced:
  * an exclusion ledger that is not the complement of eligibility (Phase 3.4.1, 11 records vanished);
  * a join multiplying source activities into duplicate disposition rows;
  * a wrong or apparent endpoint entering a cohort;
  * a mutant or non-human target entering a human wild-type task;
  * a compound key mapping to more than one structure;
  * identical structures crossing a compound-identity split.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

SNAP = "chembl-snapshot-20261201T075425Z"
URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"
BENCH = ROOT / "data" / "experiments" / "phase-03.5" / "benchmarks"


def _registry():
    import yaml

    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))


def _ready():
    return [c for c in _registry()["candidates"]
            if c.get("status") in ("ready", "exploratory") and c.get("canonical_query")]


def _db():
    import psycopg

    return psycopg.connect(URL, connect_timeout=5)


def _available() -> bool:
    try:
        with _db() as c, c.cursor() as cur:
            cur.execute("SELECT count(*) FROM npn.source_activity WHERE snapshot_id=%s", (SNAP,))
            return cur.fetchone()[0] > 0
    except Exception:  # noqa: BLE001
        return False


# The previous form was `pytestmark = pytest.mark.skipif(...)`, evaluated at import time, so it
# could not honour NPN_REQUIRE_DATABASE_TESTS: a strict run reported success while this module
# never executed.
@pytest.fixture(scope="module", autouse=True)
def _require_database_when_strict():
    """Fail rather than skip when NPN_REQUIRE_DATABASE_TESTS=1 and the store is unreachable.

    A module-level `pytestmark = pytest.mark.skipif(...)` is evaluated at import time and cannot see the
    flag, so a strict run reported success while this module never executed.
    """
    import os

    if os.environ.get("NPN_REQUIRE_DATABASE_TESTS") != "1":
        pytest.skip("database-backed module; set NPN_REQUIRE_DATABASE_TESTS=1 to require it")
    assert _available(), (
        "NPN_REQUIRE_DATABASE_TESTS=1 but the PostgreSQL evidence store is not reachable")



def _q(name, assay_context="__registry_default__"):
    """Run a canonical query with the parameters a stratified contract requires.

    A stratified cohort query takes an assay_context; passing None returns every stratum with the
    label attached. The default here is the REGISTRY's default, so these tests exercise the cohort a
    consumer would actually build rather than an arbitrary stratum.
    """
    os.environ.setdefault("NPN_DATABASE_URL", URL)
    from np_core.benchmarks.patterns import cohort_params
    from np_core.db import query

    if assay_context == "__registry_default__":
        # Match EITHER query field. An exclusion query is a stratified query too, and resolving only
        # canonical_query left it with assay_context=None, which for a stratified predicate matches
        # nothing and makes every activity look excluded.
        spec = next(
            (c for c in _registry()["candidates"]
             if name in (c.get("canonical_query"), c.get("exclusion_query"))),
            None)
        assay_context = spec.get("default_assay_context") if spec else None
    return query.run_query(name, cohort_params(SNAP, assay_context=assay_context))


READY = _ready()
IDS = [c["candidate_id"] for c in READY]


class TestRegistryContract:

    def test_registry_parses_and_has_candidates(self):
        reg = _registry()
        assert reg["candidates"], "registry has no candidates"
        assert reg["registry_version"]

    @pytest.mark.parametrize("c", _registry()["candidates"], ids=lambda c: c["candidate_id"])
    def test_every_candidate_has_a_status_from_the_fixed_vocabulary(self, c):
        allowed = {"candidate", "ready", "exploratory", "blocked_by_semantics",
                   "insufficient_evidence", "rejected"}
        assert c["status"] in allowed, f"{c['candidate_id']}: {c['status']}"

    @pytest.mark.parametrize("c", _registry()["candidates"], ids=lambda c: c["candidate_id"])
    def test_every_candidate_declares_an_estimand_and_assay_context(self, c):
        """A candidate without a stated estimand cannot have a justified contract.

        The registry no longer uses a single `accepted_assay_context` free-text list; the contract is
        now the pair (assay_format_allowed or assay_type_required) plus context_strata. The test
        checks those, so a candidate cannot declare an estimand while leaving the population
        undefined.
        """
        cid = c["candidate_id"]
        assert c.get("estimand"), f"{cid} has no estimand"
        defines_population = bool(
            c.get("assay_format_allowed")
            or c.get("assay_type_required")
            or c.get("context_strata"))
        assert defines_population, (
            f"{cid} declares neither an assay-format restriction, a required assay type, nor a "
            f"context stratum, so its population is undefined")

    @pytest.mark.parametrize("c", _registry()["candidates"], ids=lambda c: c["candidate_id"])
    def test_candidate_targets_are_human(self, c):
        assert c["target_id"].endswith("_HUMAN"), (
            f"{c['candidate_id']}: {c['target_id']} is not a human target; a wild-type human task "
            f"must not include another organism")


class TestEligibilityContract:
    """Per-candidate membership rules, verified from the emitted records."""

    @pytest.mark.parametrize("cid", IDS)
    def test_endpoint_is_exactly_the_declared_one(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        df = _q(spec["canonical_query"]).frame
        assert set(df["endpoint"].astype(str)) == {spec["endpoint"].lower()}, (
            f"{cid}: endpoint set is {set(df['endpoint'].astype(str))}")

    @pytest.mark.parametrize("cid", IDS)
    def test_no_apparent_or_pa2_endpoint_enters(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        df = _q(spec["canonical_query"]).frame
        bad = {"ki_apparent", "kd_apparent", "pa2"} & set(df["endpoint"].astype(str))
        assert not bad, f"{cid}: apparent/functional endpoints present: {bad}"

    @pytest.mark.parametrize("cid", IDS)
    def test_no_mutant_target_enters(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        df = _q(spec["canonical_query"]).frame
        if "assay_variant_mutation" not in df.columns:
            pytest.skip("query does not project the mutation field")
        assert df["assay_variant_mutation"].isna().all(), (
            f"{cid}: mutant target records present in a wild-type task")

    @pytest.mark.parametrize("cid", IDS)
    def test_concentrations_are_positive_and_potency_finite(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        df = _q(spec["canonical_query"]).frame
        conc = "ki_nm" if spec["endpoint"].lower() == "ki" else "ic50_nm"
        assert (df[conc] > 0).all()
        pot = "pki" if spec["endpoint"].lower() == "ki" else "pic50"
        assert df[pot].notna().all()

    @pytest.mark.parametrize("cid", IDS)
    def test_emitted_cohort_matches_the_selected_assay_context(self, cid):
        """A stratified cohort must contain only its selected stratum.

        An independent review refuted the v1 contracts by showing that filtering on assay_type split
        identical displacement assays across two codes (CHEMBL4031999 'B' admitted vs CHEMBL5144870
        'T' excluded). The contracts now stratify on the assay DESCRIPTION instead, so this test
        asserts the stratum rather than the assay_type code.
        """
        spec = next(c for c in READY if c["candidate_id"] == cid)
        want = spec.get("default_assay_context")
        df = _q(spec["canonical_query"]).frame
        if "assay_context" not in df.columns:
            pytest.skip(f"{cid} has no stratified contract")
        got = set(df["assay_context"].astype(str))
        if want is None:
            assert got, f"{cid}: no assay_context produced"
        else:
            assert got == {want}, (
                f"{cid}: expected only stratum {want!r}, got {got}. A mixed estimand has leaked "
                f"into the cohort.")


class TestPartition:
    """The eligible/excluded partition must be exact for EVERY cohort."""

    @pytest.mark.parametrize("cid", IDS)
    def test_partition_is_exact(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        e = set(_q(spec["canonical_query"]).frame["source_activity_id"].astype(str))
        x = set(_q(spec["exclusion_query"]).frame["source_activity_id"].astype(str))
        with _db() as c, c.cursor() as cur:
            cur.execute("SELECT source_activity_id FROM npn.source_activity"
                        " WHERE snapshot_id=%s AND target_id=%s", (SNAP, spec["target_id"]))
            cand = {r[0] for r in cur.fetchall()}
        assert not (e & x), f"{cid}: {len(e & x)} activities both eligible and excluded"
        assert e | x == cand, (
            f"{cid}: missing {len(cand - (e | x))}, extra {len((e | x) - cand)}")

    @pytest.mark.parametrize("cid", IDS)
    def test_no_duplicate_exclusion_rows(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        df = _q(spec["exclusion_query"]).frame
        assert len(df) == int(df["source_activity_id"].nunique()), (
            f"{cid}: a join multiplied exclusion rows")

    @pytest.mark.parametrize("cid", IDS)
    def test_no_unresolved_reason(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        df = _q(spec["exclusion_query"]).frame
        n = int((df["exclusion_reason"] == "UNRESOLVED").sum())
        assert n == 0, f"{cid}: {n} activities fell through the reason hierarchy"

    @pytest.mark.parametrize("cid", IDS)
    def test_no_null_exclusion_reason(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        df = _q(spec["exclusion_query"]).frame
        assert df["exclusion_reason"].notna().all()


class TestStructureIdentity:
    """A compound-identity split is only an unseen-MOLECULE test if this holds."""

    @pytest.mark.parametrize("cid", IDS)
    def test_one_compound_key_maps_to_one_structure(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        df = _q(spec["canonical_query"]).frame
        if "structure_sha256" not in df.columns:
            pytest.skip("query does not project the structure hash")
        per = df.groupby("compound_key")["structure_sha256"].nunique()
        assert (per <= 1).all(), f"{cid}: {int((per > 1).sum())} keys map to multiple structures"

    @pytest.mark.parametrize("cid", IDS)
    def test_compounds_equal_distinct_structures(self, cid):
        spec = next(c for c in READY if c["candidate_id"] == cid)
        df = _q(spec["canonical_query"]).frame
        if "structure_sha256" not in df.columns:
            pytest.skip("query does not project the structure hash")
        assert df["compound_key"].nunique() == df["structure_sha256"].nunique(), (
            f"{cid}: compound count differs from structure count, so grouping by key is not "
            f"grouping by exact molecule")


class TestSplitIntegrity:

    @pytest.mark.parametrize("cid", IDS)
    @pytest.mark.parametrize("kind,primary", [
        ("compound_identity", "compound_key"),
        ("scaffold_disjoint", "scaffold"),
        ("document_holdout", "document_chembl_id"),
    ])
    def test_primary_group_key_has_zero_crossings(self, cid, kind, primary):
        d = BENCH / cid / "splits" / kind
        if not d.exists():
            pytest.skip(f"{cid}/{kind} not built")
        import pandas as pd

        a = pd.read_parquet(d / "assignments.parquet", columns=[primary, "partition"])
        crossings = int((a.groupby(primary)["partition"].nunique() > 1).sum())
        assert crossings == 0, f"{cid}/{kind}: {crossings} {primary} cross partitions"

    @pytest.mark.parametrize("cid", IDS)
    def test_exact_structures_do_not_cross_the_compound_split(self, cid):
        d = BENCH / cid / "splits" / "compound_identity"
        if not d.exists():
            pytest.skip(f"{cid} compound split not built")
        import pandas as pd

        a = pd.read_parquet(d / "assignments.parquet")
        if "structure_sha256" not in a.columns:
            pytest.skip("assignments do not carry the structure hash")
        crossings = int((a.groupby("structure_sha256")["partition"].nunique() > 1).sum())
        assert crossings == 0, (
            f"{cid}: {crossings} exact structures cross the compound-identity split")

    @pytest.mark.parametrize("cid", IDS)
    def test_all_three_partitions_are_non_empty(self, cid):
        for kind in ("compound_identity", "scaffold_disjoint", "document_holdout"):
            d = BENCH / cid / "splits" / kind
            if not d.exists():
                continue
            import pandas as pd

            a = pd.read_parquet(d / "assignments.parquet", columns=["partition"])
            for p in ("train", "validation", "test"):
                assert (a["partition"] == p).sum() > 0, f"{cid}/{kind}: empty {p} partition"


class TestManifestProvenance:

    @pytest.mark.parametrize("cid", IDS)
    def test_manifest_records_query_hash_and_snapshot(self, cid):
        p = BENCH / cid / "manifest.json"
        if not p.exists():
            pytest.skip(f"{cid} not built")
        m = json.loads(p.read_text(encoding="utf-8"))
        assert m["snapshot_id"] == SNAP
        assert m["canonical_query"]["sql_sha256"]
        assert m["exclusion_query"]["sql_sha256"]
        assert m["dataset_sha256"]

    @pytest.mark.parametrize("cid", IDS)
    def test_manifest_potency_column_matches_the_endpoint(self, cid):
        """A pIC50 must never be reported as a pKi."""
        p = BENCH / cid / "manifest.json"
        if not p.exists():
            pytest.skip(f"{cid} not built")
        m = json.loads(p.read_text(encoding="utf-8"))
        expected = "pki" if m["endpoint"].lower() == "ki" else "pic50"
        assert m["potency_column"] == expected, (
            f"{cid}: endpoint {m['endpoint']} reports potency column {m['potency_column']}")
