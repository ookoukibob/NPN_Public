"""`chem` — pure molecular structure handling.

Guiding rule inherited from the parent project: **nothing is silently changed**.
Every transformation applied to an input structure is recorded as an explicit
`TransformEvent`; the original text is kept verbatim alongside every derived
representation. A compound whose structure cannot be parsed is reported as an
error, never coerced into a nearby molecule.
"""

from .descriptors import (
    DESCRIPTOR_NAMES,
    DESCRIPTOR_SET_VERSION,
    FINGERPRINTS,
    MACCS_N_BITS,
    cns_drug_likeness,
    compute_descriptors,
    compute_fingerprints,
    descriptor_vector,
    fingerprint_matrix,
    maccs_keys,
    morgan_fingerprint_bits,
)
from .errors import ChemError, ChemErrorCode
from .scaffold import generic_murcko_scaffold, murcko_scaffold, scaffold_groups, scaffold_summary
from .similarity import (
    bulk_tanimoto,
    bulk_tanimoto_matrix,
    enrichment_factor,
    nearest_neighbors,
    sphere_exclusion_similarity,
    tanimoto,
)
from .standardize import (
    ParseResult,
    StandardizedStructure,
    TransformEvent,
    parse_structure,
    standardize,
    try_parse,
)

__all__ = [
    "ChemError",
    "ChemErrorCode",
    "ParseResult",
    "StandardizedStructure",
    "TransformEvent",
    "parse_structure",
    "standardize",
    "try_parse",
    "DESCRIPTOR_NAMES",
    "DESCRIPTOR_SET_VERSION",
    "FINGERPRINTS",
    "MACCS_N_BITS",
    "cns_drug_likeness",
    "compute_descriptors",
    "compute_fingerprints",
    "descriptor_vector",
    "fingerprint_matrix",
    "maccs_keys",
    "morgan_fingerprint_bits",
    "tanimoto",
    "bulk_tanimoto",
    "bulk_tanimoto_matrix",
    "nearest_neighbors",
    "sphere_exclusion_similarity",
    "enrichment_factor",
    "murcko_scaffold",
    "generic_murcko_scaffold",
    "scaffold_groups",
    "scaffold_summary",
]
