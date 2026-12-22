"""np-core — CNS neuropharmacology intelligence core.

Layer discipline (mirrors the provenance discipline of the parent project):

    chem      pure structure handling; no I/O, no network, no model state
    targets   the machine-readable CNS target registry (identity only)
    evidence  the evidence data model + scoring dimensions
    store     persistence (SQLite) and provenance round-tripping
    data      external ingestion (ChEMBL / UniProt), dataset versioning
    models    model adapters, registry, ensemble, applicability domain
    bench     splits, metrics, calibration, leakage audits
    api       FastAPI transport layer; no science lives here
"""

__version__ = "0.1.0"

#: Bumped whenever a persisted artifact layout changes incompatibly.
SCHEMA_VERSION = 1
