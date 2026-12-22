"""Bind the completeness VERDICT into the snapshot integrity attestation (D-36).

The previous aggregate hashed the page listing plus the numeric claims, so an independent reviewer
could edit `completeness.status`, `completeness.reasons` and `integrity.corrupt_files` and the hash
stayed `b25f37f5...`. A hash that does not change when the verdict changes cannot attest the verdict.

This writes a NEW, versioned attestation alongside the existing one. It does not modify the snapshot,
its pages, or the historical hashes - the historical record stays intact and the new attestation is
additive.

    python scripts/audit/attest_snapshot.py --snapshot data/experiments/phase-03.3.10/chembl_snapshot
    python scripts/audit/attest_snapshot.py --snapshot ... --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATTESTATION_VERSION = "integrity-attestation-2.0.0"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _canonical(obj) -> str:
    """Canonical JSON: sorted keys, no insignificant whitespace, stable across platforms."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def build_attestation_payload(manifest: dict, page_hashes: dict[str, str]) -> dict:
    """The exact content the attestation binds.

    Circularity is avoided by construction: the payload is assembled from inputs only, never from
    the digest fields of the manifest it will be written into.
    """
    integrity = manifest.get("integrity") or {}
    comp = manifest.get("completeness") or {}
    totals = manifest.get("totals") or {}
    per_target = manifest.get("per_target") or {}

    return {
        "attestation_version": ATTESTATION_VERSION,
        "snapshot_id": manifest.get("snapshot_id"),
        "source": manifest.get("source"),
        "standard_types": manifest.get("standard_types"),
        # --- scope -----------------------------------------------------------------
        "declared_scope": {
            "n_targets": len(per_target),
            "declared_total": totals.get("declared_all_targets"),
            "cached_entries": totals.get("cached_entries"),
            "distinct_activity_ids": totals.get("distinct_activity_ids"),
        },
        # --- raw page identity ------------------------------------------------------
        "pages": {
            "n_files": len(page_hashes),
            "per_file_sha256": dict(sorted(page_hashes.items())),
            "listing_sha256": hashlib.sha256(
                "\n".join(f"{n}:{d}" for n, d in sorted(page_hashes.items())).encode()
            ).hexdigest(),
        },
        # --- per-target claims ------------------------------------------------------
        "per_target": {
            t: {
                "declared": r.get("declared_total"),
                "cached": r.get("cached_entries"),
                "balance": r.get("balance",
                                 (r.get("cached_entries") or 0) - (r.get("declared_total") or 0)),
                "ladder_gaps": len(r.get("ladder_gaps") or []),
                "declared_conflict": bool(r.get("declared_conflict")),
            }
            for t, r in sorted(per_target.items())
        },
        # --- integrity findings -----------------------------------------------------
        "integrity": {
            "corrupt_files": sorted(integrity.get("corrupt_files") or []),
            "unparsable_names": sorted(integrity.get("unparsable_names") or []),
            "empty_pages": integrity.get("empty_pages"),
            "duplicate_file_contents": {
                k: sorted(v) for k, v in sorted((integrity.get("duplicate_file_contents") or {}).items())
            },
            "activity_ids_in_multiple_files": integrity.get("activity_ids_in_multiple_files"),
            "targets_with_declared_conflicts": sorted(
                integrity.get("targets_with_declared_conflicts") or []
            ),
        },
        # --- THE VERDICT, bound -----------------------------------------------------
        "completeness": {
            "status": comp.get("status"),
            "reasons": list(comp.get("reasons") or []),
        },
    }


def compute(snapshot: Path) -> tuple[dict, str]:
    manifest = json.loads((snapshot / "snapshot_manifest.json").read_text(encoding="utf-8"))
    pages = snapshot / "pages"
    page_hashes = {p.name: sha256_file(p) for p in sorted(pages.glob("chembl_act_*.json"))}
    payload = build_attestation_payload(manifest, page_hashes)
    digest = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
    return payload, digest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    snapshot = (ROOT / args.snapshot).resolve() if not Path(args.snapshot).is_absolute() else Path(args.snapshot)
    payload, digest = compute(snapshot)

    if args.verify:
        path = snapshot / "integrity_attestation.json"
        if not path.exists():
            print("NO ATTESTATION PRESENT", file=sys.stderr)
            return 2
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("attestation_sha256") != digest:
            print("ATTESTATION MISMATCH", file=sys.stderr)
            print(f"  stored  : {stored.get('attestation_sha256')}")
            print(f"  computed: {digest}", file=sys.stderr)
            return 1
        print(f"attestation VERIFIED: {digest}")
        print(f"  status bound: {payload['completeness']['status']}")
        print(f"  reasons bound: {len(payload['completeness']['reasons'])}")
        return 0

    out = {
        "attestation_version": ATTESTATION_VERSION,
        "attestation_sha256": digest,
        "attestation_method": 'sha256(canonical_json(payload)); verdict is INSIDE the payload',
        "supersedes_note": (
            "The historical aggregate b25f37f5... bound pages plus numeric claims but NOT the "
            "completeness verdict; editing completeness.status left it unchanged. This attestation "
            "is additive and does not modify the snapshot or its historical hashes."
        ),
        "payload": payload,
    }
    (snapshot / "integrity_attestation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"attestation written: {digest}")
    print(f"  status: {payload['completeness']['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
