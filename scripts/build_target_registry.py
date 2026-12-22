"""Build the machine-readable CNS target registry from curated seeds + live identity resolution.

Why a build step instead of a checked-in JSON with hand-typed accessions:
    an accession typed by hand is unverifiable. Here every identifier comes from
    UniProt (reviewed/Swiss-Prot, human) and ChEMBL, and the exact response is
    cached under ``data/cache/`` so the registry can be rebuilt offline and
    audited later.

Usage
-----
    python scripts/build_target_registry.py [--refresh] [--limit N]

Output
------
    data/targets/cns_targets.json        the registry
    data/targets/cns_targets.provenance.json   per-target resolution evidence
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.targets.seed_cns import SEED  # noqa: E402
from np_core.targets.taxonomy import validate_family  # noqa: E402

CACHE = ROOT / "data" / "cache"
OUT = ROOT / "data" / "targets"
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"
CHEMBL_TARGET = "https://www.ebi.ac.uk/chembl/api/data/target.json"

SESSION = requests.Session()
SESSION.headers.update(
    {"User-Agent": "np-core-registry-builder/0.1 (research; non-commercial)"}
)


def _get(url: str, params: dict | None = None, *, cache_key: str, refresh: bool,
         tries: int = 4, timeout: int = 45) -> dict[str, Any] | None:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{cache_key}.json"
    if path.exists() and not refresh:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    last: Exception | None = None
    for attempt in range(tries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                payload = r.json()
                path.write_text(json.dumps(payload), encoding="utf-8")
                return payload
            if r.status_code in (429, 500, 502, 503, 504):
                last = RuntimeError(f"HTTP {r.status_code}")
            else:
                print(f"    HTTP {r.status_code} for {cache_key}", file=sys.stderr)
                return None
        except Exception as exc:  # network flake
            last = exc
        time.sleep(1.5 * (attempt + 1))
    print(f"    giving up on {cache_key}: {last}", file=sys.stderr)
    return None


def resolve_uniprot(gene: str, *, refresh: bool) -> dict[str, Any] | None:
    """Reviewed human entry for a gene symbol, via UniProtKB search."""
    query = f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true"
    payload = _get(
        UNIPROT_SEARCH,
        {
            "query": query,
            "format": "json",
            "size": 5,
            "fields": "accession,id,protein_name,gene_names,length,sequence,xref_pdb,xref_chembl",
        },
        cache_key=f"uniprot_{gene}",
        refresh=refresh,
    )
    if not payload:
        return None
    results = payload.get("results") or []
    if not results:
        return None
    # Prefer exact gene match, then longest reviewed isoform (canonical).
    best = None
    for entry in results:
        genes = {
            g.get("geneName", {}).get("value", "").upper()
            for g in entry.get("genes", [])
        }
        score = 2 if gene.upper() in genes else 0
        length = entry.get("sequence", {}).get("length", 0)
        key = (score, length)
        if best is None or key > best[0]:
            best = (key, entry)
    entry = best[1]
    accession = entry.get("primaryAccession")
    pdb_ids: list[str] = []
    chembl_xref: str | None = None
    for xref in entry.get("uniProtKBCrossReferences", []):
        db = xref.get("database")
        if db == "PDB":
            pdb_ids.append(xref.get("id", ""))
        elif db == "ChEMBL":
            chembl_xref = xref.get("id")
    protein_name = (
        entry.get("proteinDescription", {})
        .get("recommendedName", {})
        .get("fullName", {})
        .get("value")
    )
    return {
        "accession": accession,
        "entry_name": entry.get("uniProtkbId"),
        "protein_name": protein_name,
        "sequence_length": entry.get("sequence", {}).get("length"),
        "sequence": entry.get("sequence", {}).get("value"),
        "pdb_ids": sorted(set(p for p in pdb_ids if p)),
        "chembl_xref": chembl_xref,
        "reviewed": True,
        "query": query,
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def resolve_chembl_target(gene: str, *, refresh: bool) -> dict[str, Any] | None:
    """Single-protein human ChEMBL target for a gene symbol."""
    payload = _get(
        CHEMBL_TARGET,
        {
            "target_components__target_component_synonyms__component_synonym__iexact": gene,
            "target_components__target_component_synonyms__syn_type": "GENE_SYMBOL",
            "organism": "Homo sapiens",
            "target_type": "SINGLE PROTEIN",
            "limit": 5,
            "format": "json",
        },
        cache_key=f"chembl_target_{gene}",
        refresh=refresh,
    )
    if not payload:
        return None
    targets = payload.get("targets") or []
    if not targets:
        return None
    t = targets[0]
    return {
        "chembl_target_id": t.get("target_chembl_id"),
        "pref_name": t.get("pref_name"),
        "target_type": t.get("target_type"),
        "organism": t.get("organism"),
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="ignore the response cache")
    ap.add_argument("--limit", type=int, default=None, help="build only the first N seeds (smoke test)")
    ap.add_argument("--no-chembl", action="store_true")
    args = ap.parse_args()

    seeds = SEED[: args.limit] if args.limit else SEED
    records: list[dict[str, Any]] = []
    provenance: dict[str, Any] = {}
    unresolved: list[str] = []

    for i, seed in enumerate(seeds, 1):
        gene = seed["gene"]
        ok, msg = validate_family(seed["family"], seed["subfamily"])
        if not ok:
            print(f"[{i}/{len(seeds)}] {gene}: taxonomy error: {msg}", file=sys.stderr)
            continue
        print(f"[{i}/{len(seeds)}] {gene}", flush=True)
        uni = resolve_uniprot(gene, refresh=args.refresh)
        chembl = None if args.no_chembl else resolve_chembl_target(gene, refresh=args.refresh)
        if uni is None:
            unresolved.append(gene)

        target_id = f"TGT_{gene}_HUMAN"
        records.append(
            {
                "target_id": target_id,
                "gene_symbol": gene,
                "protein_name": uni["protein_name"] if uni and uni.get("protein_name") else seed["name"],
                "family": seed["family"],
                "subfamily": seed["subfamily"],
                "organism": "Homo sapiens",
                "taxid": 9606,
                "uniprot_id": uni["accession"] if uni else None,
                "chembl_target_id": (chembl or {}).get("chembl_target_id") if chembl else None,
                "target_class": seed.get("target_class"),
                "cns_role": seed.get("cns_role", "primary"),
                "systems": list(seed.get("systems", [])),
                "reference_ligands": list(seed.get("ligands", [])),
                "sequence_length": uni.get("sequence_length") if uni else None,
                "pdb_structures": uni.get("pdb_ids", [])[:20] if uni else [],
                "notes": seed.get("notes"),
                "provenance": {
                    "curation": "editorial (family/subfamily/systems/reference ligands)",
                    "identity": "uniprot" if uni else "unresolved",
                    "chembl": "chembl" if chembl else "unresolved",
                },
            }
        )
        provenance[target_id] = {
            "gene_symbol": gene,
            "uniprot": uni,
            "chembl_target": chembl,
        }
        time.sleep(0.15)

    OUT.mkdir(parents=True, exist_ok=True)
    registry = {
        "version": "cns-targets-v1",
        "schema_version": 1,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "curation_source": "services/np-core/np_core/targets/seed_cns.py",
        "identifier_sources": ["UniProtKB (reviewed, Homo sapiens)", "ChEMBL target endpoint"],
        "target_count": len(records),
        "unresolved": unresolved,
        "targets": records,
    }
    (OUT / "cns_targets.json").write_text(
        json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT / "cns_targets.provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fam: dict[str, int] = {}
    for r in records:
        fam[r["family"]] = fam.get(r["family"], 0) + 1
    print(f"\nregistry: {len(records)} targets -> {OUT/'cns_targets.json'}")
    print("families:", fam)
    print("with UniProt:", sum(1 for r in records if r["uniprot_id"]))
    print("with ChEMBL:", sum(1 for r in records if r["chembl_target_id"]))
    if unresolved:
        print(f"unresolved ({len(unresolved)}):", ", ".join(unresolved))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
