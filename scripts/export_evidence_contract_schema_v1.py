"""Export the Evidence Contract v1 JSON Schema from the Pydantic models.

The committed schema is generated from the typed models so the machine-readable contract and the
executable validator cannot drift silently. Tests assert the committed file matches the models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.evidence_contract import (  # noqa: E402
    CONTRACT_VERSION,
    ComputationalInferenceRecord,
    EvidenceRecord,
)

DEFAULT_OUTPUT = ROOT / "schemas" / "evidence-contract-v1.schema.json"


def build_schema() -> dict:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://npn.local/schemas/evidence-contract-v1.schema.json",
        "title": "NPN Evidence Contract v1",
        "description": (
            "Machine-readable contract for one experimental evidence record. Layers 0-3 are "
            "nested objects; Layer 4 computational inference is a separate record type and is "
            "always null on an experimental record. training_qualification is always NOT_QUALIFIED."
        ),
        "contract_version": CONTRACT_VERSION,
        "$defs": {
            "EvidenceRecord": EvidenceRecord.model_json_schema(),
            "ComputationalInferenceRecord": ComputationalInferenceRecord.model_json_schema(),
        },
        "oneOf": [
            {"$ref": "#/$defs/EvidenceRecord"},
            {"$ref": "#/$defs/ComputationalInferenceRecord"},
        ],
    }


def main() -> int:
    schema = build_schema()
    DEFAULT_OUTPUT.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {DEFAULT_OUTPUT} ({DEFAULT_OUTPUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
