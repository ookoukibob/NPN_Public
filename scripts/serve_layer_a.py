#!/usr/bin/env python3
"""Serve the isolated Layer A app offline using a validated prebuilt identity index.

Usage:
    python scripts/serve_layer_a.py \
        --built-index data/layer_a_identity_index/identity_index.parquet \
        --built-index-manifest data/layer_a_identity_index/identity_index.manifest.json \
        --port 8017

The service validates the persisted index (SHA256, schema, versions, RDKit version, and source
provenance against the frozen cache/candidate) before serving and fails closed on any mismatch.
No database or network connection is made by Layer A itself; uvicorn listens on 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "np-core"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--built-index", type=Path, required=True)
    ap.add_argument("--built-index-manifest", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8017)
    args = ap.parse_args()

    from np_core.layer_a.service import LayerAService, app, init_app

    service = LayerAService.open(
        built_index_path=args.built_index,
        built_index_manifest=args.built_index_manifest,
    )
    init_app(service)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
