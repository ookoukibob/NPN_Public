"""Verification-layer invariances (Phase 3.5.3, after the third review).

Each of these guards a defect that actually occurred and survived an earlier fix:

  * a prover that corrupts the artifacts it inspects, and reports [ok] anyway;
  * a script with a verdict block and no `check()` call, so its exit can never fire;
  * a witness quotation that is a paraphrase.

They assert BEHAVIOUR - they run the scripts and compare bytes - because the previous failures were
all cases of a file looking right while doing the wrong thing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
QUAL = ROOT / "data" / "experiments" / "phase-03.5" / "qualification"
ARTIFACTS = ("residual_mixture_verification.json", "membership_and_units.json",
             "oprm1_other_sets.json", "partition_verification.json")
PY = sys.executable
URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
REQUIRE_DB = os.environ.get("NPN_REQUIRE_DATABASE_TESTS") == "1"


def _require_db():
    try:
        import psycopg

        with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
            cur.execute("SELECT count(*) FROM npn.source_activity WHERE snapshot_id=%s",
                        ("chembl-snapshot-20261201T075425Z",))
            if cur.fetchone()[0] == 0:
                raise RuntimeError("evidence store not imported")
    except Exception as exc:  # noqa: BLE001
        if REQUIRE_DB:
            pytest.fail(f"database required but unavailable: {exc}")
        pytest.skip(f"database unavailable: {type(exc).__name__}")


def _hashes() -> dict[str, str]:
    out = {}
    for f in ARTIFACTS:
        p = QUAL / f
        if p.exists():
            out[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _run(name: str, timeout: int = 3600) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run([PY, str(SCRIPTS / name)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout,
                          env=env, cwd=str(ROOT), check=False)


def _flatten_strings(node):
    """Every string in a nested structure, keys included.

    Defined once. An earlier version had two private copies - the guard's and the proof's - so
    breaking the guard's flatten left the proof green. A proof that exercises its own copy proves
    nothing about the code under test.
    """
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield str(k)
            yield from _flatten_strings(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            yield from _flatten_strings(v)



class TestProversDoNotCorruptEvidence:
    """A harness that injects failures writes real failure markers; it must put them back."""

    def test_partition_prover_restores_artifacts(self):
        _require_db()
        before = _hashes()
        r = _run("prove_partition_verifier_fails.py")
        after = _hashes()
        changed = [f for f, h in before.items() if after.get(f) != h]
        assert not changed, f"prover left these artifacts changed: {changed}"
        assert r.returncode == 0, r.stdout[-1500:]

    def test_evidence_prover_restores_artifacts(self):
        """The same defect existed in the sibling prover and was missed once already."""
        _require_db()
        before = _hashes()
        r = _run("prove_evidence_scripts_fail.py")
        after = _hashes()
        changed = [f for f, h in before.items() if after.get(f) != h]
        assert not changed, f"prover left these artifacts changed: {changed}"
        assert r.returncode == 0, r.stdout[-1500:]

    def test_suite_is_not_green_only_because_a_later_test_heals_it(self):
        """The corruption was masked by a subsequent test rewriting the artifacts.

        Running the prover test in isolation and then re-checking the artifacts catches that, which a
        whole-suite pass cannot.
        """
        _require_db()
        before = _hashes()
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        subprocess.run(
            [PY, "-m", "pytest",
             "services/np-core/tests/test_verification_integrity.py"
             "::TestEvidenceScriptsCanFail::test_the_fail_prover_detects_all_false_claims",
             "-o", "addopts=", "-q"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, cwd=str(ROOT), timeout=3600, check=False)
        after = _hashes()
        changed = [f for f, h in before.items() if after.get(f) != h]
        assert not changed, (
            f"running the prover test alone left artifacts corrupted: {changed}. The suite only "
            f"passes because a later test repairs them.")


class TestExitMachineryIsLive:
    """A verdict block with no `check()` call site cannot fire, and looks like verification."""

    SCRIPTS = [
        "resolve_oprm1_units.py",
        "summarize_drd2_benchmark.py",
        "verify_residual_mixtures.py",
        "verify_unchanged_membership.py",
        "verify_multi_target_partitions.py",
        "reconcile_oprm1_sets.py",
    ]

    @pytest.mark.parametrize("name", SCRIPTS)
    def test_at_least_one_check_call_site(self, name):
        src = (SCRIPTS / name).read_text(encoding="utf-8")
        if "VERIFICATION FAILED" not in src:
            pytest.fail(f"{name} has no verdict block")
        # Count call sites excluding the definition.
        calls = len(re.findall(r"(?m)^\s*check\(", src))
        assert calls >= 1, (
            f"{name} prints a verdict but never calls check(), so VIOLATIONS can never be non-empty "
            f"and the non-zero exit is unreachable")

    def test_fail_closed_prover_passes(self):
        """A passing prover with no test referencing it can regress silently."""
        r = _run("audit/prove_fail_closed.py", timeout=1800)
        assert r.returncode == 0, r.stdout[-2000:]

    def test_sensitivity_guard_proof_passes(self):
        """The one prover that was not wired in - the very pattern it documents."""
        r = _run("prove_sensitivity_guard.py", timeout=1800)
        assert r.returncode == 0, r.stdout[-2000:]
        assert "surviving mutations" in r.stdout and "control" in r.stdout

    def test_multidoc_guard_proof_passes(self):
        """Both CURRENT documents must be covered, and the 8/8 enforced rather than remembered.

        The reviewer found the residual-table prover had zero references from the suite while every
        other prover was wired in - so its proof was a claim, not a check.
        """
        r = _run("prove_multidoc_guard.py", timeout=1800)
        assert r.returncode == 0, r.stdout[-2000:]
        assert "8/8 mutations rejected" in r.stdout

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "BLOCKED BY DATA LOSS, not by a verification defect. summarize_drd2_benchmark.py reads "
            "phase-03.4/splits_duplicate_aware/manifest.json and phase-03.4/duplicates/duplicate_summary.json. "
            "Both were destroyed by the FsSnapshot parent-recording defect (fixed in 4882d1b), are git-ignored "
            "so untracked, and no script generates them. When those inputs are restored, remove this marker."
        ),
    )
    def test_the_two_repaired_scripts_are_proven_live(self):
        _require_db()
        r = _run("prove_exit_machinery_live.py")
        assert r.returncode == 0, r.stdout[-2000:]
        assert "4/4 broken claims detected" in r.stdout

    def test_the_data_loss_that_blocks_it_is_still_visible(self):
        """The blocker must stay documented rather than quietly skipped.

        If someone regenerates the inputs, this test fails, which is the signal to remove the xfail marker
        above. A blocker that disappears silently is a blocker that gets forgotten.
        """
        missing = [
            ROOT / "data" / "experiments" / "phase-03.4" / "splits_duplicate_aware" / "manifest.json",
            ROOT / "data" / "experiments" / "phase-03.4" / "duplicates" / "duplicate_summary.json",
        ]
        present = [str(p.relative_to(ROOT)) for p in missing if p.exists()]
        assert not present, (
            f"these previously-missing inputs now exist: {present}. Remove the xfail marker on "
            f"test_the_two_repaired_scripts_are_proven_live and re-run it.")


class TestEvidenceArtifactsAgreeWithTheRegistry:
    """A verifier that reproduces a withdrawn constant is green for the wrong reason.

    Every earlier guard here checked only that a script exited 0 and printed its verdict string. That
    is satisfiable by a script asserting the wrong number, provided its query reproduces it - which is
    exactly how `verify_residual_mixtures.py` kept generating 55/5 after 60/6 was established.
    """

    def test_residual_artifact_matches_the_registry(self):
        _require_db()
        import json

        import yaml

        r = _run("verify_residual_mixtures.py")
        assert r.returncode == 0, r.stdout[-1500:]

        art = QUAL / "residual_mixture_verification.json"
        assert art.exists(), "the verifier did not write its artifact"
        data = json.loads(art.read_text(encoding="utf-8"))

        reg = yaml.safe_load(
            (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
            .read_text(encoding="utf-8"))

        def rm_of(cid):
            c = next(x for x in reg["candidates"] if x["candidate_id"] == cid)
            return c["measured_evidence"]["residual_mixture"]

        k = rm_of("kcnh2_ic50")
        assert data["kcnh2"]["rows"] == k["binding_rows_admitted"], (
            f"artifact {data['kcnh2']['rows']} != registry {k['binding_rows_admitted']}")
        assert data["kcnh2"]["assays"] == k["assays_involved"]

        o = rm_of("oprm1_ki")
        assert data["oprm1_excluded"]["rows"] == o["displacement_rows_excluded_as_other"]
        assert data["oprm1_excluded"]["assays"] == o["assays_involved_excluded"]
        assert data["oprm1_admitted_functional"]["rows"] == o["functional_rows_admitted"]
        assert data["oprm1_admitted_functional"]["assays"] == o["functional_assays_involved"]

        a = rm_of("ache_ic50")
        assert data["ache"]["rows"] == a["bche_rows_admitted"], (
            f"artifact says {data['ache']['rows']} BChE rows; registry says "
            f"{a['bche_rows_admitted']}")
        assert data["ache"]["assays"] == a["bche_assays_involved"], (
            f"artifact says {data['ache']['assays']} assays; registry says "
            f"{a['bche_assays_involved']}")

    def test_registry_percentage_agrees_with_its_own_row_count(self):
        """The registry stated 60 rows beside a string reading '55 / 7693 = 0.71 per cent'."""
        import yaml

        reg = yaml.safe_load(
            (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
            .read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "ache_ic50")
        rm = c["measured_evidence"]["residual_mixture"]

        rows = rm["bche_rows_admitted"]
        text = rm["percentage_denominator_explicit"]
        assert text.startswith(f"{rows} /"), (
            f"the stated percentage begins with a different row count than bche_rows_admitted "
            f"({rows}): {text!r}")
        assert abs(rm["share_of_cohort"] - rows / 7693) < 5e-4, (
            f"share_of_cohort {rm['share_of_cohort']} disagrees with {rows}/7693")


class TestNoScriptHardcodesAPath:
    """A fixed list of four script names cannot see a new absolute path in a fifth.

    That is exactly what happened: fixing one hardcoded path introduced another, in a script the
    portability test did not name.
    """

    def test_no_script_anywhere_hardcodes_a_windows_absolute_path(self):
        """Enumerate BOTH scripts/ and scripts/audit/, not a fixed list of names.

        A named list of four scripts could not see a fifth; the previous version of this test still
        missed scripts/audit/, where one absolute path survived from an earlier phase.
        """
        offenders = []
        for q in sorted(list(SCRIPTS.glob("*.py")) + list((SCRIPTS / "audit").glob("*.py"))):
            src = q.read_text(encoding="utf-8")
            if 'Path(r"' in src and ":\\" in src:
                offenders.append(str(q.relative_to(SCRIPTS)))
        assert not offenders, (
            f"these scripts hardcode an absolute Windows path, so they run on one machine only: "
            f"{offenders}")

    def test_no_script_assigns_the_database_url(self):
        """Enumerate scripts/ AND scripts/audit/.

        This function sat one above a path test that had just been widened to include audit/, and kept
        the narrow glob - so the same hole reopened in the sibling check.
        """
        offenders = []
        for q in sorted(list(SCRIPTS.glob("*.py")) + list((SCRIPTS / "audit").glob("*.py"))):
            if 'os.environ["NPN_DATABASE_URL"] =' in q.read_text(encoding="utf-8"):
                offenders.append(str(q.relative_to(SCRIPTS)))
        assert not offenders, (
            f"these scripts overwrite a caller-supplied NPN_DATABASE_URL: {offenders}")


class TestKcnh2DefinitionSensitivity:
    """The KCNH2 figure depends on which description patterns are used. Both numbers are asserted.

    The published 150/11 comes from the verifier's pattern set; a bare `%binding%` read gives 501/47. The
    report states both, so a reader can see the definition is load-bearing - and a paragraph explaining a
    sensitivity is exactly the kind of prose that drifts if nothing checks it.
    """

    def test_both_definitions_reproduce_and_the_report_states_them(self):
        _require_db()
        import os

        import psycopg

        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        S = "chembl-snapshot-20261201T075425Z"
        URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

        k = query.run_query("benchmarks/kcnh2_ic50/eligible_v3",
                            cohort_params(S, assay_context="functional_block")).frame
        ids = [str(x) for x in k["source_activity_id"]]

        def counts(patterns):
            ors = " OR ".join(["sa.description ILIKE %s"] * len(patterns))
            with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT DISTINCT a.source_activity_id, sa.assay_chembl_id"
                    " FROM npn.source_activity a"
                    " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
                    "   AND sa.assay_chembl_id=a.assay_chembl_id"
                    f" WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s) AND ({ors})",
                    (S, ids, *patterns))
                rows = cur.fetchall()
            return len({r[0] for r in rows}), len({r[1] for r in rows if r[1]})

        narrow = counts(["%specific binding%", "%dofetilide%"])
        broad = counts(["%binding%"])

        assert narrow == (150, 11), f"narrow pattern set gives {narrow}, expected (150, 11)"
        assert broad == (501, 47), f"bare %binding% gives {broad}, expected (501, 47)"

        # The report must state both, or the sensitivity is undisclosed.
        text = (ROOT / "docs" / "validation"
                / "phase-03.5.2-final-reconciliation.md").read_text(encoding="utf-8")
        assert "150 rows / 11 assays" in text, "the report no longer states the narrow figure"
        assert "501 / 47" in text, "the report no longer states the broad figure"

    def test_the_two_sets_are_not_nested_and_every_stated_count_holds(self):
        """Assert every restatement of each sensitivity figure, not one phrase per figure.

        The earlier version required eight specific phrases. The document states the figures three times
        each, so editing the "three corrections" table to 41 / 389 / 95 left every guard green - the same
        failure one level out. This parses each claim pattern wherever it appears and requires the number
        to equal the value computed from the data.
        """
        _require_db()
        import os
        import re

        import psycopg

        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        S = "chembl-snapshot-20261201T075425Z"
        URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

        k = query.run_query("benchmarks/kcnh2_ic50/eligible_v3",
                            cohort_params(S, assay_context="functional_block")).frame
        ids = [str(x) for x in k["source_activity_id"]]

        def id_set(patterns):
            ors = " OR ".join(["sa.description ILIKE %s"] * len(patterns))
            with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT DISTINCT a.source_activity_id FROM npn.source_activity a"
                    " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
                    "   AND sa.assay_chembl_id=a.assay_chembl_id"
                    f" WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s) AND ({ors})",
                    (S, ids, *patterns))
                return {r[0] for r in cur.fetchall()}

        narrow = id_set(["%specific binding%", "%dofetilide%"])
        broad = id_set(["%binding%"])
        specific_only = id_set(["%specific binding%"])

        shared = len(narrow & broad)
        narrow_only = len(narrow - broad)
        broad_only = len(broad - narrow)
        ratio = len(broad) / len(narrow)
        alone = len(specific_only)
        added = len(narrow) - len(specific_only)

        # The data first: these are the numbers the document is allowed to state.
        assert (len(narrow), len(broad)) == (150, 501)
        assert shared == 111 and narrow_only == 39 and broad_only == 390
        assert abs(ratio - 3.3) < 0.05
        assert alone == 90 and added == 60
        assert not (narrow <= broad), "the narrow set must not be nested in the broad set"

        text = (ROOT / "docs" / "validation"
                / "phase-03.5.2-final-reconciliation.md").read_text(encoding="utf-8")
        flat = " ".join(text.split())

        # Every restatement must carry the computed value. Each pattern is searched everywhere it occurs.
        # Each figure is restated in more than one passage and in more than one wording. A pattern that
        # matches only the section-5 phrasing leaves the other passages unchecked - which is what the
        # reviewer demonstrated by editing the corrections table to 41 / 389 / 95 and staying green.
        # Every wording the document uses, for every figure. Verified cell-by-cell: each figure appears
        # in three passages, and a pattern that matches only one leaves the others unchecked. The matrix
        # in scripts/prove_sensitivity_guard.py edits one token in one passage at a time and requires a
        # failure for each.
        # One shared implementation with scripts/prove_sensitivity_guard.py. The prover mutates the
        # document and calls this same function, so a passing proof means the guard the project runs
        # rejects those mutations - not that some second copy of the comparison does.
        from np_core.validation.claim_figures import (
            REQUIRED_LABELS,
            find_violations,
            flatten,
            missing_labels,
        )

        expected = {
            "shared rows": shared,
            "narrow-only": narrow_only,
            "broad-only": broad_only,
            "ratio": round(ratio, 1),
            "single-pattern rows": alone,
            "rows added by the second pattern": added,
        }

        flat = flatten(text)

        absent = missing_labels(flat)
        assert not absent, f"the document no longer states these figures at all: {absent}"

        violations = find_violations(flat, expected)
        assert not violations, (
            "restatements disagree with the data: "
            + "; ".join(f"{label} reads {tok}, data gives {want}"
                        for label, tok, want in violations))

        # And the two counts stated with their assay figures.
        for phrase in ("150 rows / 11 assays", "501 / 47"):
            assert phrase in flat, f"the report no longer states {phrase!r}"


class TestAcheInterpretationIsMeasured:
    """'rather than AChE' implied an exclusivity the descriptions do not support."""

    def test_dual_named_assay_split_is_recorded(self):
        reg = yaml.safe_load(
            (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
            .read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "ache_ic50")
        rm = c["measured_evidence"]["residual_mixture"]
        assert "bche_rows_in_dual_named_assays" in rm, (
            "the ACHE finding must state how many of its rows sit in assays naming both enzymes")
        assert rm["bche_rows_in_dual_named_assays"] >= 1, (
            "the measured split must be positive; a zero here would mean the finding was never "
            "re-examined")
        note = (rm.get("residual_mixture_note") or "").lower()
        # The claim to exclude is EXCLUSIVITY, not the word: the note phrases its own correction
        # using "rather than", and a substring check cannot tell an assertion from a retraction.
        assert "not exclusive" in note or "overstate" in note or "not exclusive" in (
            rm.get("assessment") or "").lower(), (
            "the note must state that the BChE designation is not exclusive for those rows")
        assert rm.get("witness_in_dual_named_assay") is not None, (
            "the note must state whether the cited witness sits in a dual-named assay")

    def test_no_ache_field_asserts_enzyme_exclusivity(self):
        """Search EVERY string in the block, at any depth.

        `description` carried "rather than acetylcholinesterase" long after `residual_mixture_note`
        was corrected, because the guard scanned two named keys. A later version scanned only
        top-level strings, so a claim nested inside `published_versions_of_this_figure[]` or
        `bche_assay_breakdown[]` would still pass. Flatten the whole structure and scan every value;
        and match on the CLAIM, not on two wordings.
        """
        import yaml

        reg = yaml.safe_load(
            (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
            .read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "ache_ic50")
        rm = c["measured_evidence"]["residual_mixture"]

        # Any assertion that BChE is exclusive of AChE, however worded.
        import re

        exclusivity = re.compile(
            r"rather\s+than\s+(acetylcholinesterase|ache)"
            r"|instead\s+of\s+(acetylcholinesterase|ache)"
            r"|exclusively\s+(bche|butyrylcholinesterase)"
            r"|only\s+(bche|butyrylcholinesterase)",
            re.I)

        offenders = [t[:120] for t in _flatten_strings(rm) if exclusivity.search(t)]
        assert not offenders, (
            f"the ACHE residual_mixture block still asserts enzyme exclusivity at some depth: "
            f"{offenders}")

    def test_the_exclusivity_guard_scans_nested_fields(self):
        """Prove the flatten covers a nested list, not just the top level."""
        import yaml

        reg = yaml.safe_load(
            (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
            .read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "ache_ic50")
        rm = c["measured_evidence"]["residual_mixture"]

        # The nested structure must EXIST, or the nested-scan claim is untestable. The previous
        # version ended in `or True`, so deleting bche_assay_breakdown entirely still passed - the
        # fourth `or True` in this phase, inside the test named for nested scanning.
        breakdown = rm.get("bche_assay_breakdown")
        assert isinstance(breakdown, (list, tuple)), (
            f"bche_assay_breakdown is {type(breakdown).__name__}; the nested walk cannot be "
            f"exercised on a structure that is not nested")
        assert len(breakdown) == rm["bche_assays_involved"], (
            f"breakdown has {len(breakdown)} entries; bche_assays_involved says "
            f"{rm['bche_assays_involved']}")
        assert all(isinstance(x, dict) and "assay" in x for x in breakdown), (
            "each breakdown entry must be a dict naming its assay")

        # And the walk must actually reach one of them.
        def strings(node):
            if isinstance(node, str):
                yield node
            elif isinstance(node, dict):
                for k, v in node.items():
                    yield str(k)
                    yield from _flatten_strings(v)
            elif isinstance(node, (list, tuple)):
                for v in node:
                    yield from _flatten_strings(v)

        flat = list(_flatten_strings(breakdown))
        assert any(x["assay"] in flat for x in breakdown), (
            "the flatten does not reach nested assay identifiers")


    def test_recorded_split_matches_the_data(self):
        """Recompute from the cohort's FULL assay list, with no pipeline pre-filter.

        Two earlier versions of this test were wrong in the same way: they filtered descriptions
        with the pipeline's own keywords, so they could not see an assay the pipeline missed, and
        their BChE pattern matched "bche" but not "BuChE". A test that shares the implementation's
        blind spot confirms the bug instead of finding it.
        """
        _require_db()
        import re

        import psycopg

        from np_core.benchmarks.patterns import cohort_params
        from np_core.db import query

        S = "chembl-snapshot-20261201T075425Z"
        reg = yaml.safe_load(
            (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
            .read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "ache_ic50")
        rm = c["measured_evidence"]["residual_mixture"]

        ache = query.run_query(c["canonical_query"], cohort_params(S, assay_context=None)).frame
        ids = [str(x) for x in ache["source_activity_id"]]
        # Every assay in the cohort - no description filter at all.
        with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT sa.assay_chembl_id, count(DISTINCT a.source_activity_id),"
                "       min(sa.description)"
                " FROM npn.source_activity a"
                " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
                "   AND sa.assay_chembl_id=a.assay_chembl_id"
                " WHERE a.snapshot_id=%s AND a.source_activity_id = ANY(%s)"
                " GROUP BY 1", (S, ids))
            rows = cur.fetchall()

        ache_pat = re.compile(
            r"acetylcholinesterase|acetylcholine\s+esterase|acetyl/butyrylcholin|\bache\b"
            r"|true\s+cholinesterase", re.I)
        bche_pat = re.compile(
            r"butyrylcholinesterase|butyrylcholine|butyrylcholin|\bbche\b|\bbuche\b"
            r"|pseudo\s*cholinesterase", re.I)

        bche_rows = sum(n for _a, n, d in rows if bche_pat.search(d or ""))
        dual_rows = sum(n for _a, n, d in rows
                        if bche_pat.search(d or "") and ache_pat.search(d or ""))

        assert bche_rows == rm["bche_rows_admitted"], (
            f"registry says {rm['bche_rows_admitted']} BChE rows; recomputed {bche_rows}")
        assert dual_rows == rm["bche_rows_in_dual_named_assays"], (
            f"registry says {rm['bche_rows_in_dual_named_assays']} dual-named rows; "
            f"recomputed {dual_rows}")

    def test_witness_dual_named_flag_matches_the_data(self):
        """The witness claim was recorded backwards once; assert it against the snapshot."""
        _require_db()
        import psycopg

        S = "chembl-snapshot-20261201T075425Z"
        reg = yaml.safe_load(
            (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
            .read_text(encoding="utf-8"))
        c = next(x for x in reg["candidates"] if x["candidate_id"] == "ache_ic50")
        rm = c["measured_evidence"]["residual_mixture"]

        assay = rm["witness_assay_chembl_id"]
        with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT description FROM npn.source_assay"
                " WHERE snapshot_id=%s AND assay_chembl_id=%s", (S, assay))
            d = (cur.fetchone()[0] or "").lower()

        dual = (("acetylcholin" in d or "acetyl/butyrylcholin" in d)
                and ("bche" in d or "butyrylcholin" in d or "butyrylcholine" in d))
        assert dual == rm["witness_in_dual_named_assay"], (
            f"registry says witness dual-named={rm['witness_in_dual_named_assay']}, measured {dual} "
            f"for {assay}")

