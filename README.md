# NeuropharmacologyNext

NeuropharmacologyNext (NPN) is an experimental software project for exploring CNS pharmacology evidence. It brings together compound and molecular-identity data, target information, pharmacological observations, provenance, and computational analysis in a structured workflow.

> **Status: Preview — stage-specific public snapshot.**
> This repository is a curated public-facing snapshot of selected NPN materials at a particular stage of development. It is intended for project preview and reference only; it is not the primary development repository, a complete standalone release, or a continuously synchronized mirror. Active development, experiments, and quality control take place separately, so this snapshot may be incomplete or behind the current development state.
>
> NPN remains under active development. Features, data structures, APIs, and analysis workflows may change.

## Repository structure

```text
.
├── apps/
│   └── web/             # Web console
├── services/
│   └── np-core/         # Python backend, domain logic, SQL migrations and tests
├── data/
│   ├── candidates/      # Versioned candidate evidence populations and manifests
│   ├── datasets/        # Curated dataset artifacts
│   ├── targets/         # Target registry and source provenance
│   ├── benchmarks/      # Benchmark, calibration and evaluation data
│   ├── source_snapshots/# Source snapshot metadata
│   └── upstream/        # Vendored-source inventory and metadata
├── benchmarks/         # Benchmark definitions and evaluation outputs
├── schemas/            # Data and evidence contract schemas
├── scripts/            # Data-building, verification and audit utilities
├── upstream/           # Selected third-party source snapshot
└── licenses/           # Third-party license texts
```

The repository also contains project configuration and CI workflows at the root and under `.github/`.

## Governance and data semantics

Candidate datasets and their verification contract are documented in
[docs/governance/DATA_SEMANTICS_AND_QUALIFICATION.md](docs/governance/DATA_SEMANTICS_AND_QUALIFICATION.md).
Verify a candidate artifact with an explicit dataset id, for example:

```bash
python scripts/verify_candidate_artifact.py --dataset-id cns_chembl_candidate_vnext_r1_20261227
```

The verifier checks the full chain Parquet -> pointer -> manifest -> version declaration
and fails closed on any mismatch.

## Licensing

Original NPN software is licensed under Apache-2.0. Some vendored source and data files have separate licenses and attribution requirements; see [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and [DATA_LICENSES.md](DATA_LICENSES.md).
