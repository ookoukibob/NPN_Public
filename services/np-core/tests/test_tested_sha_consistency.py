"""§3D: the JSON, the report's final-run table, and the PR body must name the SAME tested code SHA.

The previous guard only checked that `commit` was SHA-shaped. A record could point at one commit while the
report claimed another and the PR body a third - all three individually "valid".
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REC = ROOT / "docs" / "validation" / "phase-03.5.2-final-reconciliation.md"
RUN = ROOT / "data" / "experiments" / "phase-03.5" / "qualification" / "final_test_run.json"

# The PR body is not on disk. When the CI/local runner has it, set NPN_PR_BODY_FILE to its path; otherwise
# this check reports that it could not be verified rather than passing silently.
PR_BODY_ENV = "NPN_PR_BODY_FILE"


def _record_sha() -> str:
    assert RUN.exists(), (
        "final_test_run.json is missing. It is now tracked in Git, so absence is a defect, not a skip.")
    d = json.loads(RUN.read_text(encoding="utf-8"))
    sha = str(d.get("commit", ""))
    assert re.fullmatch(r"[0-9a-f]{7,40}", sha), f"commit {sha!r} is not a SHA"
    return sha


def _report_sha() -> str | None:
    """The tested-code SHA named in the report's final-run section."""
    text = REC.read_text(encoding="utf-8")
    section = re.search(r"## 7\. Tests — final run(.*?)(?=\n## )", text, re.S)
    assert section, "the report has no final-run section"
    body = section.group(1)

    m = re.search(r"[Tt]ested code commit \*\*`([0-9a-f]{7,40})`\*\*", body)
    if m:
        return m.group(1)
    m = re.search(r"applies to commit \*\*`([0-9a-f]{7,40})`\*\*", body)
    return m.group(1) if m else None


class TestTestedShaIsConsistent:

    def test_report_names_a_tested_code_sha(self):
        sha = _report_sha()
        assert sha, "the report's final-run section names no tested code SHA"

    def test_report_and_record_agree(self):
        rec = _record_sha()
        rep = _report_sha()
        assert rep, "the report names no tested code SHA"
        assert rec.startswith(rep) or rep.startswith(rec), (
            f"the run record names {rec} but the report's final-run table names {rep}")

    def test_pr_body_agrees_when_available(self):
        import os

        path = os.environ.get(PR_BODY_ENV)
        if not path or not Path(path).exists():
            pytest.skip(f"{PR_BODY_ENV} is not set; the PR body cannot be checked from a checkout")
        body = Path(path).read_text(encoding="utf-8")
        rec = _record_sha()
        m = re.search(r"Tested code commit[^`]*`([0-9a-f]{7,40})`", body)
        assert m, "the PR body names no tested code commit"
        assert rec.startswith(m.group(1)) or m.group(1).startswith(rec), (
            f"the PR body names {m.group(1)} but the run record names {rec}")

    def test_record_names_the_metadata_a_reader_needs(self):
        d = json.loads(RUN.read_text(encoding="utf-8"))
        for key in ("commit", "passed", "skipped", "failed", "command",
                    "python_version", "postgresql_version", "schema_version", "chembl_snapshot"):
            assert key in d, f"the run record omits {key!r}"

    def test_record_claims_strict_local_mode(self):
        d = json.loads(RUN.read_text(encoding="utf-8"))
        env = d.get("environment", {})
        assert env.get("NPN_REQUIRE_DATABASE_TESTS") == "1", (
            "the record must state strict database mode")
        assert env.get("local") is True

    def test_record_contains_no_credentials(self):
        raw = RUN.read_text(encoding="utf-8")
        for forbidden in ("password=", "@127.0.0.1:5433/npn?password", "PGPASSWORD", "secret"):
            assert forbidden not in raw, f"the run record contains {forbidden!r}"
        # A bare connection string with a user but no password is acceptable; a password field is not.
        assert not re.search(r"postgresql://[^/]*:[^@/]+@", raw), (
            "the run record embeds a password in a connection URI")

    def test_run_record_is_tracked_by_git(self):
        import subprocess

        r = subprocess.run(["git", "ls-files", "--error-unmatch",
                            "data/experiments/phase-03.5/qualification/final_test_run.json"],
                           capture_output=True, text=True, cwd=str(ROOT), check=False)
        assert r.returncode == 0, (
            "final_test_run.json is not tracked by Git; the record a test depends on must be committed")
