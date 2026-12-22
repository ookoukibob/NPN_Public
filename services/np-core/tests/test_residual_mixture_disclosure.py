"""Exact-claim verification for residual mixtures and the OPRM1 set reconciliation (Phase 3.5.2).

The previous tests asserted `> 0` and "witness is non-empty". That is insufficient when the
documentation states exact counts, exact assay counts and exact witnesses: a test that a field is
populated does not verify the field is correct.

Every assertion here checks a documented number against the frozen snapshot, and every witness must
resolve to a real activity whose description supports the claimed interpretation.

Database-dependent tests obey NPN_REQUIRE_DATABASE_TESTS=1: when set, an unavailable database is a
FAILURE, not a skip, so a broken environment cannot produce a misleading green run.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

SNAP = "chembl-snapshot-20261201T075425Z"
URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
REQUIRE_DB = os.environ.get("NPN_REQUIRE_DATABASE_TESTS") == "1"
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"
QUAL = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"


def _reg():
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))


def _me(cid):
    return next(c for c in _reg()["candidates"] if c["candidate_id"] == cid)["measured_evidence"]


def _skip_or_fail(reason: str) -> None:
    """Strict mode: a required database test FAILS when the database is unavailable."""
    if REQUIRE_DB:
        pytest.fail(f"database required but unavailable: {reason}")
    pytest.skip(reason)


def _db_ok() -> tuple[bool, str]:
    try:
        import psycopg

        with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
            cur.execute("SELECT count(*) FROM npn.source_activity WHERE snapshot_id=%s", (SNAP,))
            if cur.fetchone()[0] == 0:
                return False, "evidence store not imported"
            return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def _require_db():
    ok, why = _db_ok()
    if not ok:
        _skip_or_fail(why)


def _q(sql, params):
    import psycopg

    with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def _ors(n):
    return " OR ".join(["sa.description ILIKE %s"] * n)


class TestResidualClaimsAreExact:
    """Each documented count must match the snapshot exactly, not approximately."""

    def test_kcnh2_binding_rows_and_assays(self):
        _require_db()
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        rm = _me("kcnh2_ic50")["residual_mixture"]
        k = query.run_query("benchmarks/kcnh2_ic50/eligible_v3",
                            cohort_params(SNAP, assay_context="functional_block")).frame
        ids = [str(x) for x in k["source_activity_id"]]
        rows = _q(
            "SELECT DISTINCT a.source_activity_id, sa.assay_chembl_id"
            " FROM npn.source_activity a"
            " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
            "   AND sa.assay_chembl_id=a.assay_chembl_id"
            f" WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s)"
            f"   AND ({_ors(2)})",
            (SNAP, ids, "%specific binding%", "%dofetilide%"))
        assert len({r[0] for r in rows}) == rm["binding_rows_admitted"], (
            f"documented {rm['binding_rows_admitted']} binding rows, measured "
            f"{len({r[0] for r in rows})}")
        assert len({r[1] for r in rows if r[1]}) == rm["assays_involved"]
        assert rm["binding_rows_admitted"] == 150 and rm["assays_involved"] == 11

    def test_kcnh2_witness_is_in_the_selected_cohort_and_is_binding_related(self):
        _require_db()
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        aid = _me("kcnh2_ic50")["residual_mixture"]["witness_source_activity_id"]
        k = query.run_query("benchmarks/kcnh2_ic50/eligible_v3",
                            cohort_params(SNAP, assay_context="functional_block")).frame
        assert aid in set(k["source_activity_id"].astype(str)), (
            f"witness {aid} is not in the functional_block cohort it is cited against")
        rows = _q(
            "SELECT sa.description FROM npn.source_activity a"
            " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
            "   AND sa.assay_chembl_id=a.assay_chembl_id"
            " WHERE a.snapshot_id=%s AND a.source_activity_id=%s", (SNAP, aid))
        assert rows, f"witness {aid} does not resolve"
        assert "binding" in str(rows[0][0]).lower(), (
            f"witness {aid} description does not support the binding interpretation")

    def test_oprm1_excluded_displacement_rows_and_assays(self):
        _require_db()
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        rm = _me("oprm1_ki")["residual_mixture"]
        _c = next(c for c in _reg()["candidates"] if c["candidate_id"] == "oprm1_ki")
        x = query.run_query(_c["exclusion_query"],
                            cohort_params(SNAP, assay_context="displacement")).frame
        other = x[x["exclusion_reason"] == "other_assay_context"]
        ids = [str(v) for v in other["source_activity_id"]]
        rows = _q(
            "SELECT DISTINCT a.source_activity_id, sa.assay_chembl_id"
            " FROM npn.source_activity a"
            " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
            "   AND sa.assay_chembl_id=a.assay_chembl_id"
            f" WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s) AND ({_ors(2)})",
            (SNAP, ids, "%[3H]%", "%[125I]%"))
        assert len({r[0] for r in rows}) == 155
        assert len({r[1] for r in rows if r[1]}) == 24
        assert rm["displacement_rows_excluded_as_other"] == 155
        assert len(other) == 637, "the 'other' ledger population changed"

    def test_oprm1_witness_is_excluded_and_names_a_tracer(self):
        _require_db()
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        aid = "1016506"
        _c = next(c for c in _reg()["candidates"] if c["candidate_id"] == "oprm1_ki")
        x = query.run_query(_c["exclusion_query"],
                            cohort_params(SNAP, assay_context="displacement")).frame
        other_ids = set(x.loc[x["exclusion_reason"] == "other_assay_context",
                              "source_activity_id"].astype(str))
        assert aid in other_ids, f"witness {aid} is not excluded as 'other'"
        rows = _q(
            "SELECT sa.description FROM npn.source_activity a"
            " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
            "   AND sa.assay_chembl_id=a.assay_chembl_id"
            " WHERE a.snapshot_id=%s AND a.source_activity_id=%s", (SNAP, aid))
        assert "diprenorphine" in str(rows[0][0]).lower()

    def test_oprm1_admitted_functional_rows(self):
        _require_db()
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        d = query.run_query("benchmarks/oprm1_ki/eligible_v2",
                            cohort_params(SNAP, assay_context="displacement")).frame
        ids = [str(x) for x in d["source_activity_id"]]
        rows = _q(
            "SELECT DISTINCT a.source_activity_id, sa.assay_chembl_id"
            " FROM npn.source_activity a"
            " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
            "   AND sa.assay_chembl_id=a.assay_chembl_id"
            f" WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s) AND ({_ors(1)})",
            (SNAP, ids, "%gtp%"))
        assert len({r[0] for r in rows}) == 24
        assert len({r[1] for r in rows if r[1]}) == 5

    def test_oprm1_functional_witness_is_admitted(self):
        _require_db()
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        aid = "1982158"
        d = query.run_query("benchmarks/oprm1_ki/eligible_v2",
                            cohort_params(SNAP, assay_context="displacement")).frame
        assert aid in set(d["source_activity_id"].astype(str)), (
            f"witness {aid} is not in the displacement cohort")
        rows = _q(
            "SELECT sa.description FROM npn.source_activity a"
            " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
            "   AND sa.assay_chembl_id=a.assay_chembl_id"
            " WHERE a.snapshot_id=%s AND a.source_activity_id=%s", (SNAP, aid))
        assert "gtp" in str(rows[0][0]).lower(), (
            "witness does not support the functional-activity interpretation")

    def test_ache_bche_rows_assays_and_witness(self):
        """Enumerate the whole cohort, classify explicitly, and compare to the registry.

        The previous version fetched rows with `%bche%`/`%butyrylcholine%` and asserted 55/5. That
        filter cannot match "BuChE" (no "bche" substring) or "AChE/BuChE", so it reproduced the
        pipeline's blind spot and agreed with a figure the registry had already withdrawn. A test that
        shares the implementation's filter cannot audit the implementation.
        """
        _require_db()
        import re

        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        rm = _me("ache_ic50")["residual_mixture"]
        a = query.run_query("benchmarks/ache_ic50/eligible_v1",
                            cohort_params(SNAP, assay_context=None)).frame
        ids = [str(x) for x in a["source_activity_id"]]

        # Every assay in the cohort - no description filter at all.
        rows = _q(
            "SELECT sa.assay_chembl_id, count(DISTINCT a.source_activity_id),"
            "       min(sa.description)"
            " FROM npn.source_activity a"
            " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
            "   AND sa.assay_chembl_id=a.assay_chembl_id"
            " WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s)"
            " GROUP BY 1", (SNAP, ids))

        bche_pat = re.compile(
            r"butyrylcholinesterase|butyrylcholine|butyrylcholin|\bbche\b|\bbuche\b"
            r"|pseudo\s*cholinesterase", re.I)
        ache_pat = re.compile(
            r"acetylcholinesterase|acetylcholine\s+esterase|acetyl/butyrylcholin|\bache\b"
            r"|true\s+cholinesterase", re.I)

        bche_rows = sum(n for _a, n, d in rows if bche_pat.search(d or ""))
        bche_assays = sum(1 for _a, _n, d in rows if bche_pat.search(d or ""))
        dual_rows = sum(n for _a, n, d in rows
                        if bche_pat.search(d or "") and ache_pat.search(d or ""))
        dual_assays = sum(1 for _a, _n, d in rows
                          if bche_pat.search(d or "") and ache_pat.search(d or ""))

        # Compare against the registry, not against a constant that may itself be stale.
        assert bche_rows == rm["bche_rows_admitted"], (
            f"measured {bche_rows} BChE rows; registry says {rm['bche_rows_admitted']}")
        assert bche_assays == rm["bche_assays_involved"], (
            f"measured {bche_assays} assays; registry says {rm['bche_assays_involved']}")
        assert dual_rows == rm["bche_rows_in_dual_named_assays"], (
            f"measured {dual_rows} dual-named rows; registry says "
            f"{rm['bche_rows_in_dual_named_assays']}")
        assert dual_assays == rm["bche_dual_named_assay_count"], (
            f"measured {dual_assays} dual-named assays; registry says "
            f"{rm['bche_dual_named_assay_count']}")

        # The witness must be real and in the cohort.
        wid = rm["witness_source_activity_id"]
        assert wid in set(a["source_activity_id"].astype(str)), (
            f"ACHE witness {wid} is not in the cohort")
        wrows = _q(
            "SELECT sa.description FROM npn.source_activity a"
            " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
            "   AND sa.assay_chembl_id=a.assay_chembl_id"
            " WHERE a.snapshot_id=%s AND a.source_activity_id=%s", (SNAP, wid))
        assert wrows, f"witness {wid} does not resolve"
        assert bche_pat.search(str(wrows[0][0])), (
            f"ACHE witness {wid} description does not name BChE")


class TestOprm1SetReconciliation:
    """The 152/155/636/637 relationship, verified by ID set rather than by arithmetic."""

    def test_sets_partition_exactly(self):
        _require_db()
        import psycopg

        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        base = (
            "SELECT DISTINCT a.source_activity_id FROM npn.atomic_label l"
            " JOIN npn.source_activity a ON a.snapshot_id=l.snapshot_id"
            "   AND a.source_activity_id=l.source_activity_id"
            " JOIN npn.source_assay sa ON sa.snapshot_id=l.snapshot_id"
            "   AND sa.assay_chembl_id=l.assay_chembl_id"
            " WHERE l.snapshot_id=%s AND l.target_id='TGT_OPRM1_HUMAN' AND l.endpoint='ki'"
            "   AND a.qualifier='=' AND a.value_nm>0 AND l.potency_log10_nm IS NOT NULL"
            "   AND (a.assay_variant_mutation IS NULL OR btrim(a.assay_variant_mutation)='')"
            "   AND l.assay_type <> 'A'"
            f"   AND NOT ({_ors(3)})"
        )
        clf = ["%displac%", "%radioligand%", "%binding assay%"]

        def ids(extra, params):
            with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
                cur.execute(base + extra, (SNAP, *clf, *params))
                return {r[0] for r in cur.fetchall()}

        floor = ids(" AND l.potency_log10_nm > 0", [])
        tracer = ids(f" AND ({_ors(2)}) AND l.potency_log10_nm > 0",
                     ["%[3H]%", "%[125I]%"])
        none_ = ids(f" AND NOT ({_ors(2)}) AND l.potency_log10_nm > 0",
                    ["%[3H]%", "%[125I]%"])

        assert len(floor) == 636
        assert len(tracer) == 155
        assert len(none_) == 481
        assert tracer | none_ == floor, "tracer + none does not cover 'other'"
        assert not (tracer & none_), "the two subsets overlap"

    def test_the_withdrawn_152_is_recorded_as_withdrawn(self):
        rm = _me("oprm1_ki")["residual_mixture"]["set_reconciliation"]
        assert rm["withdrawn_figure"] == 152
        assert "unsupported inference" in rm["withdrawal_reason"].lower()
        assert rm["names_no_radiolabel"] == 481, (
            "the corrected remainder must be recorded, not the withdrawn figure")

    def test_636_and_637_are_verified_by_canonical_id_sets(self):
        """The 636/637 distinction must be proved by ID sets, not by a string check.

        The previous assertion was `... or True`, which is unconditionally true - it verified
        nothing about the very distinction this test is named after.
        """
        _require_db()
        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        S = SNAP
        # Set A: the canonical OPRM1 query restricted to the 'other' stratum.
        c = next(x for x in _reg()["candidates"] if x["candidate_id"] == "oprm1_ki")
        set_a = set(
            query.run_query(c["canonical_query"],
                            cohort_params(S, assay_context="other")).frame["source_activity_id"]
            .astype(str))

        # Set B: the CURRENT exclusion query, other_assay_context.
        excl_name = c["exclusion_query"]
        assert excl_name.endswith("exclusions_v4"), (
            f"the test must use the registry's current exclusion query, got {excl_name}")
        x = query.run_query(excl_name, cohort_params(S, assay_context="displacement")).frame
        set_b = set(x.loc[x["exclusion_reason"] == "other_assay_context", "source_activity_id"]
                    .astype(str))

        assert len(set_a) == 636, f"'other' stratum has {len(set_a)} activities, expected 636"
        assert len(set_b) == 637, f"other_assay_context has {len(set_b)}, expected 637"
        assert set_a <= set_b, "the 'other' stratum is not contained in the exclusion set"
        assert set_b - set_a == {"23363984"}, (
            f"the difference is {sorted(set_b - set_a)}, expected exactly {{'23363984'}}")

    def test_the_one_differing_record_is_what_the_registry_claims(self):
        """23363984 must be the single record, with the stated properties, read from PostgreSQL."""
        _require_db()
        import psycopg

        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        S = SNAP
        rows = _q(
            "SELECT a.endpoint, a.value_nm, l.potency_log10_nm, l.assay_chembl_id,"
            "       sa.description"
            " FROM npn.source_activity a"
            " JOIN npn.atomic_label l ON l.snapshot_id=a.snapshot_id"
            "   AND l.source_activity_id=a.source_activity_id"
            " LEFT JOIN npn.source_assay sa ON sa.snapshot_id=l.snapshot_id"
            "   AND sa.assay_chembl_id=l.assay_chembl_id"
            " WHERE a.snapshot_id=%s AND a.source_activity_id='23363984'"
            "   AND l.target_id='TGT_OPRM1_HUMAN'", (S,))
        assert rows, "activity 23363984 does not resolve to an OPRM1 label"
        endpoint, value, potency, assay_id, _desc = rows[0]
        assert endpoint == "ki", f"endpoint is {endpoint}, expected ki"
        assert assay_id == "CHEMBL4880042", f"assay is {assay_id}, expected CHEMBL4880042"
        assert float(value) == 1e9, f"value is {value}, expected 1e9 nM"
        assert float(potency) == 0.0, f"potency is {potency}, expected 0.0"

        # It is excluded from the selected displacement cohort.
        c = next(x for x in _reg()["candidates"] if x["candidate_id"] == "oprm1_ki")
        disp = set(
            query.run_query(c["canonical_query"],
                            cohort_params(S, assay_context="displacement"))
            .frame["source_activity_id"].astype(str))
        assert "23363984" not in disp, "23363984 must NOT be in the selected displacement cohort"

    def test_the_other_stratum_has_no_multi_label_activity(self):
        """The 'one activity with two labels' hypothesis was disproved; record it as disproved."""
        _require_db()
        import psycopg

        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        S = SNAP
        c = next(x for x in _reg()["candidates"] if x["candidate_id"] == "oprm1_ki")
        other_ids = [
            str(v) for v in
            query.run_query(c["canonical_query"], cohort_params(S, assay_context="other"))
            .frame["source_activity_id"]]
        multi = _q(
            "SELECT l.source_activity_id, count(*) FROM npn.atomic_label l"
            " WHERE l.snapshot_id=%s AND l.target_id='TGT_OPRM1_HUMAN' AND l.endpoint='ki'"
            "   AND l.source_activity_id = ANY(%s)"
            " GROUP BY 1 HAVING count(*) > 1", (S, other_ids))
        assert multi == [], f"found multi-label activities: {multi[:5]}"

    def test_636_637_explanation_is_preserved(self):
        """The registry must record both figures and the disproved hypothesis as disproved."""
        me = _me("oprm1_ki")
        assert me["strata_other_with_potency_floor"] == 636
        assert me["strata_other_without_potency_floor"] == 637
        blob = json.dumps(me)
        assert "23363984" in blob, (
            "the registry must name the single differing record; a count without the record is an "
            "assertion, not an explanation")
        # The historical conclusion is asserted against the TRACKED registry, unconditionally.
        #
        # The previous version read a git-ignored generated artifact behind `if art.exists():`, so in a
        # clean checkout it passed without checking anything. `data/experiments/` is git-ignored: the
        # artifact is a local output of verify_unchanged_membership.py, legitimately absent elsewhere.
        # The registry is committed and records the same fact, so it is the right referent.
        rec = me["residual_mixture"]["set_reconciliation"]
        assert rec["withdrawn_figure"] == 152, (
            "the registry must keep the withdrawn 152 recorded, not delete it")
        reason = rec["withdrawal_reason"].lower()
        assert "unsupported inference" in reason or "withdrawn" in reason, (
            "the registry must state that 152 was withdrawn rather than computed")
        assert "damgo" in reason, (
            "the registry must acknowledge that an arbitrary combination can produce 152, or the "
            "withdrawal reason is itself over-broad")
        assert rec["names_no_radiolabel"] == 481, (
            "the corrected remainder must be recorded, not the withdrawn figure")
        assert "155 + 481 = 636" in rec["identity"], (
            "the identity that replaced 152 must be stated")

        # The disproved 'two labels' hypothesis must still be recorded as disproved. It lives in
        # `semantic_restrictions`, not `measured_evidence`, so search the candidate's WHOLE entry rather
        # than one sub-block - which sub-block holds it is an editorial choice, not a contract.
        candidate = next(c for c in _reg()["candidates"] if c["candidate_id"] == "oprm1_ki")
        blob = json.dumps(candidate).lower()
        assert "disproved" in blob, (
            "the registry must state that the 'one activity carried two labels' hypothesis was disproved")
        assert "two labels" in blob, (
            "the disproved hypothesis must be named, not merely alluded to")

        # If the local generated artifact happens to be present, check it too - but its ABSENCE is not a
        # pass. This is additive, never a substitute.
        art = QUAL / "membership_and_units.json"
        if art.exists():
            data = json.loads(art.read_text(encoding="utf-8"))
            text = json.dumps(data).lower()
            assert "disproved" in text or "superseded" in text or "wrong" in text, (
                "the generated artifact records the hypothesis as disproved; it has drifted")
    def test_validator_documents_its_scope(self):
        src = (ROOT / "scripts" / "validate_registry.py").read_text(encoding="utf-8")
        assert "NOT a SQL parser" in src or "not a SQL parser" in src
        assert "unsupported" in src, "the validator must have an explicit unsupported status"

    def test_fail_closed_proof_passes(self):
        import subprocess

        p = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "prove_validator_fails_closed.py")],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=300, check=False)
        assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-800:]
