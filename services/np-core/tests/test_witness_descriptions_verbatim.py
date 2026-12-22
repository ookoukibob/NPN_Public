"""Guard that every witness description is verbatim source text.

The review found two witness descriptions were quotations that exist in ZERO assay descriptions: the
ACHE one paraphrased its source, and the KCNH2 one wrote "the membranes" where the source says "the
membrane suspension". A fabricated quotation is worse than a summary because it looks like evidence.

No test guarded this, so both survived a review that explicitly checked for it. This test reads each
`*_description*` field in the registry, resolves its witness activity, and requires the text to appear
in the source description.
"""
from __future__ import annotations

import os

import pytest
import yaml

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml"
SNAP = "chembl-snapshot-20261201T075425Z"
URL = os.environ.get("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")
REQUIRE_DB = os.environ.get("NPN_REQUIRE_DATABASE_TESTS") == "1"

# (description field, witness-id field) pairs used across the registry.
PAIRS = [
    ("witness_assay_description_verbatim", "witness_source_activity_id"),
    ("witness_excluded_description", "witness_excluded_source_activity_id"),
    ("witness_admitted_description", "witness_admitted_source_activity_id"),
    ("witness_assay_description", "witness_source_activity_id"),
]


def _require_db():
    try:
        import psycopg

        with psycopg.connect(URL, connect_timeout=5) as c, c.cursor() as cur:
            cur.execute("SELECT count(*) FROM npn.source_activity WHERE snapshot_id=%s", (SNAP,))
            if cur.fetchone()[0] == 0:
                raise RuntimeError("evidence store not imported")
    except Exception as exc:  # noqa: BLE001
        if REQUIRE_DB:
            pytest.fail(f"database required but unavailable: {exc}")
        pytest.skip(f"database unavailable: {type(exc).__name__}")


def _registry():
    return yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))


def _cases():
    out = []
    for c in _registry()["candidates"]:
        rm = (c.get("measured_evidence") or {}).get("residual_mixture") or {}
        for desc_key, id_key in PAIRS:
            desc, aid = rm.get(desc_key), rm.get(id_key)
            if desc and aid:
                out.append((c["candidate_id"], desc_key, aid, desc))
    return out


CASES = _cases()


def test_there_is_at_least_one_witness_to_check():
    """A parametrised test over an empty list silently proves nothing."""
    assert CASES, "no witness description found in the registry - the guard would be vacuous"


@pytest.mark.parametrize("cid,key,aid,quoted", CASES,
                         ids=[f"{c}-{k}" for c, k, _a, _d in CASES])
def test_witness_description_is_verbatim(cid, key, aid, quoted):
    """The quoted description must appear in the source text, not be a paraphrase."""
    _require_db()
    import psycopg

    with psycopg.connect(URL, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT sa.description FROM npn.source_activity a"
            " JOIN npn.source_assay sa ON sa.snapshot_id=a.snapshot_id"
            "   AND sa.assay_chembl_id=a.assay_chembl_id"
            " WHERE a.snapshot_id=%s AND a.source_activity_id=%s", (SNAP, aid))
        row = cur.fetchone()
    assert row, f"{cid}/{key}: witness activity {aid} does not resolve"

    real = row[0]
    # Do NOT strip quotation marks. Stripping them makes the test structurally incapable of
    # reporting a quote-wrapped description, which is one of the defects it exists to catch.
    probe = quoted.strip()

    # Allow an ellipsis to mark an excerpt, but require every fragment to be verbatim.
    fragments = [f.strip() for f in probe.split("...") if f.strip()]
    missing = [f for f in fragments if f not in real]
    assert not missing, (
        f"{cid}/{key}: quoted text is not in the source description for {aid}. "
        f"Missing fragment: {missing[0][:120]!r}. A paraphrase in quotation marks reads as "
        f"evidence but is not.")
