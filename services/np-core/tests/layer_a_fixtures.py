"""Layer A fixture bundle and helpers (OFFLINE ONLY).

The fixture files are a small subset copied from the tracked candidate artifact and the frozen
cache for test reproducibility on a machine without the full cache. They are TEST FIXTURES, not
population artifacts; the full frozen artifacts live under ``data/`` and are verified separately.

This module deliberately does not import or open SQLite or PostgreSQL.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "layer_a"
FULL_CANDIDATE = Path(__file__).resolve().parents[3] / "data" / "candidates" / "cns_chembl_candidate_20261215" / "cns_chembl_candidate_20261215.activities.parquet"
FULL_CANDIDATE_MANIFEST = FULL_CANDIDATE.with_name("cns_chembl_candidate_20261215.manifest.json")
FULL_CACHE = Path(__file__).resolve().parents[3] / "data" / "cache" / "chembl_activities"
FULL_CACHE_MANIFEST = Path(__file__).resolve().parents[3] / "data" / "source_snapshots" / "chembl_snapshot_20261201T075425Z.cache_manifest.json"

EXPECTED_CANDIDATE_SHA256 = "ec990d62415955b2a6a87de0ff220a4d71eefd03ddd72987d144c2ba359ef9b1"
EXPECTED_CACHE_SHA256 = "2f0e0cf3349c50d9d12ce531ff07d309fe4ecb719edca5e3c069f5af97f85762"


def load_fixture_pages() -> list[dict[str, Any]]:
    p1 = json.loads((FIXTURE_DIR / "cache_page_1.json").read_text(encoding="utf-8"))
    p2 = json.loads((FIXTURE_DIR / "cache_page_2.json").read_text(encoding="utf-8"))
    return list(p1.get("activities") or []) + list(p2.get("activities") or [])


def fixture_records() -> list[dict[str, Any]]:
    """All fixture activity payloads, in file order (page 1 then page 2)."""
    return load_fixture_pages()


def fixture_molecule_records() -> list[dict[str, Any]]:
    """Molecule records with all observed variants from the fixture (no first-seen selection)."""
    recs: dict[str, dict[str, Any]] = {}
    for a in fixture_records():
        mid = a.get("molecule_chembl_id")
        if not mid:
            continue
        mid = str(mid)
        rec = recs.setdefault(mid, {"molecule_id": mid, "structure_variants": [], "parent_variants": []})
        sv = a.get("canonical_smiles")
        pv = a.get("parent_molecule_chembl_id")
        if not any(sv == x or (sv is None and x is None) for x in rec["structure_variants"]):
            rec["structure_variants"].append(sv)
        if not any(pv == x or (pv is None and x is None) for x in rec["parent_variants"]):
            rec["parent_variants"].append(pv)
    out = []
    for mid in sorted(recs):
        rec = recs[mid]
        svs = sorted(rec["structure_variants"], key=lambda v: "<null>" if v is None else str(v))
        pvs = sorted(rec["parent_variants"], key=lambda v: "<null>" if v is None else str(v))
        out.append({
            "molecule_id": mid,
            "raw_canonical_smiles": None if len(svs) > 1 else svs[0],
            "parent_molecule_id": None if len(pvs) > 1 else pvs[0],
            "structure_variants": svs,
            "parent_variants": pvs,
        })
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_fixture_store():
    """Build a RawEvidenceStore entirely from the tracked fixture files."""
    import sys

    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo / "services" / "np-core"))
    from np_core.layer_a.evidence import RawEvidenceStore

    # The store expects a directory of cache JSON pages. We cannot point it at FIXTURE_DIR
    # directly because the candidate_subset.* files are there too; copy to a tmp subdir is avoided
    # by passing a directory that contains only page JSONs. Store built from in-memory pages is
    # tested via a tiny temp directory created by the caller. Here we support the fixture dir by
    # loading pages through a helper that lists only cache_page_*.json.
    return FIXTURE_DIR


def write_fixture_cache_dir(tmp_path: Path) -> Path:
    """Copy the fixture cache pages into a temp cache directory and return it."""
    cache = tmp_path / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("cache_page_1.json", "cache_page_2.json"):
        (cache / name).write_bytes((FIXTURE_DIR / name).read_bytes())
    return cache


def fixture_candidate_manifest_payload() -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / "candidate_subset.manifest.json").read_text(encoding="utf-8"))
