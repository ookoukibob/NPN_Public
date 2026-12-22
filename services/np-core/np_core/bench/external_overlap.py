"""Training-set identity index — one implementation of the leakage gate.

Every external-validation number in this repository depends on one question: *is this
external compound already in training?* If two scripts answer that question differently,
two documents report two different "usable" row counts and a reader cannot tell which one
the metric was computed on.

This module exists so there is exactly one answer. It provides:

* :func:`build_training_index` — the four identity sets for the training compounds, each
  computed through RDKit and **symmetrically** with the external side.
* :func:`exclusion_mask` — the per-row keep mask and per-level exclusion counts.

Why symmetry matters
--------------------
An earlier version compared the external *canonical tautomer* against the internal
*canonical SMILES*. That is a one-sided test: it catches an external compound whose
tautomer preference happens to match the internal record's writing, and misses the case
where both sides have a non-canonical tautomer written differently. Under-detection in a
leakage gate is the dangerous direction, so both sides are now passed through the same
RDKit pipeline.

The training index is expensive (one pass over ~52 000 structures) and deterministic, so it
is cached to ``data/cache/training_identity_index.json``. The cache is keyed by the hash of
the training compound keys and the identity-level tuple; a changed dataset invalidates it
automatically rather than silently reusing a stale index.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .structure_audit import IDENTITY_LEVELS, _identity_maps

__all__ = [
    "EXCLUSION_ORDER",
    "IDENTITY_LEVELS",
    "IDENTITY_SCHEME_VERSION",
    "LEVEL_TO_IDENTITY",
    "build_training_index",
    "exclusion_mask",
    "index_fingerprint",
]

#: Which identity level a row was excluded under, in the order they are tested. The order
#: matters for the reported counts: a row matching at several levels is counted once, under
#: the strictest level, so the counts partition the excluded rows exactly.
EXCLUSION_ORDER = ("exact", "skeleton", "desalted", "tautomer")

#: Maps the short report names above onto the RDKit identity levels used by
#: :mod:`np_core.bench.structure_audit`. Kept as one table so the two vocabularies cannot
#: drift apart — they already did once, and the resulting `KeyError` was the cheap version
#: of the bug.
LEVEL_TO_IDENTITY = {
    "exact": "exact_inchikey",
    "skeleton": "skeleton_key",
    "desalted": "desalted_smiles",
    "tautomer": "tautomer",
}


#: Version of the identity-derivation scheme. **Bump this whenever `_identity_maps` changes
#: what any level means** — it is part of the cache key, so a stale index is rebuilt rather
#: than silently reused. v2: the desalted level uncharges after fragment selection (v1 left
#: the charge, so a salt never matched its free acid).
IDENTITY_SCHEME_VERSION = "v2"


def index_fingerprint(compound_keys: Iterable[str]) -> str:
    """Stable hash of the training compound set *and* the identity scheme, used as the key."""
    h = hashlib.sha256()
    h.update(IDENTITY_SCHEME_VERSION.encode("utf-8"))
    h.update(b"\n")
    for key in sorted(str(k) for k in compound_keys):
        h.update(key.encode("utf-8"))
        h.update(b"\n")
    h.update("|".join(IDENTITY_LEVELS).encode("utf-8"))
    return h.hexdigest()


def _strip_ik(key: str) -> str:
    return str(key).replace("IK:", "").strip()


def build_training_index(
    internal: pd.DataFrame,
    *,
    cache_path: Path | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Build (or load) the four identity sets describing the training compounds.

    Parameters
    ----------
    internal:
        Training activities frame; needs ``compound_key`` and ``canonical_smiles``.
    cache_path:
        Where to persist the result. Without it the index is rebuilt every call.
    """
    keys = internal["compound_key"].astype(str)
    fingerprint = index_fingerprint(keys.unique())

    if cache_path is not None and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if cached and cached.get("fingerprint") == fingerprint:
            if verbose:
                print(f"  training identity index: cache hit ({cache_path.name})")
            return cached

    # One row per compound: the identity of a compound does not depend on how many
    # measurements it has.
    per_compound = (
        internal[["compound_key", "canonical_smiles"]]
        .drop_duplicates(subset=["compound_key"])
        .reset_index(drop=True)
    )
    smiles = per_compound["canonical_smiles"].astype(str).tolist()
    if verbose:
        print(f"  training identity index: computing over {len(smiles):,} compounds…", flush=True)
    maps = _identity_maps(smiles)

    sets: dict[str, list[str]] = {}
    for level in IDENTITY_LEVELS:
        values = [_strip_ik(v) if level == "exact_inchikey" else str(v) for v in maps[level]]
        sets[level] = sorted({v for v in values if v and v.lower() != "nan"})

    payload = {
        "fingerprint": fingerprint,
        "n_compounds": int(len(per_compound)),
        "identity_levels": list(IDENTITY_LEVELS),
        "set_sizes": {k: len(v) for k, v in sets.items()},
        "sets": sets,
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        if verbose:
            print(f"  training identity index: wrote {cache_path.name}")

    return payload


def exclusion_mask(
    external: pd.DataFrame,
    index: dict[str, Any],
    *,
    identity_maps: dict[str, list[str]] | None = None,
    verbose: bool = False,
) -> tuple[np.ndarray, dict[str, int], dict[str, Any]]:
    """Return ``(keep_mask, excluded_counts, diagnostics)`` for the external rows.

    A row is kept only if it matches the training set at **none** of the four levels. The
    counts partition the excluded rows: each excluded row is attributed to the first
    (strictest) level it matches, so ``sum(counts.values()) == (~keep).sum()`` holds by
    construction and the numbers add up on the page.

    ``diagnostics`` carries the declared-versus-derived InChIKey conflict count, which is
    reported rather than absorbed: see the note at the exact level below.
    """
    if identity_maps is None:
        if verbose:
            print(
                f"  external identity index: computing over "
                f"{external['canonical_smiles'].nunique():,} compounds…",
                flush=True,
            )
        identity_maps = _identity_maps(external["canonical_smiles"].astype(str).tolist())

    lookup = {level: set(index["sets"][identity]) for level, identity in LEVEL_TO_IDENTITY.items()}

    # ---- exact level: match on BOTH declared and derived keys ----------------
    #
    # **Finding A4.** The source declares an InChIKey per row, and the structure yields
    # another. They are different facts and the gate consults both, because a row is a
    # training compound if *either* identifies it.
    #
    # This matters more than it sounds: measured on PDSP, **39.8 % of rows** have a declared
    # key that disagrees with the derived one — and the disagreement is systematic, not
    # random. 100 % of declared keys are stereo-less (`...UHFFFAOYSA-...`) while the derived
    # keys carry a stereo block, so the source is internally inconsistent about
    # stereochemistry. A gate that consulted only one of the two would either miss genuine
    # duplicates (if it trusted the stereo-less declared key) or invent distinctions the
    # source never made (if it trusted only the derived key).
    #
    # The conflict is counted and reported separately, so it is visible rather than absorbed.
    computed_exact = [str(v).strip().upper() for v in identity_maps["exact_inchikey"]]
    if "inchikey_declared" in external.columns:
        declared_exact = [
            _strip_ik(v).upper() for v in external["inchikey_declared"].astype(str).tolist()
        ]
    else:
        # Fall back to compound_key for frames built before the declared key was carried.
        # Recorded as a limitation rather than treated as equivalent.
        declared_exact = [_strip_ik(v).upper() for v in external["compound_key"].astype(str).tolist()]

    conflicts = [
        bool(d) and bool(c) and d != c and d not in ("NONE", "NAN")
        for c, d in zip(computed_exact, declared_exact)
    ]

    skeleton_values = [str(v).split("-")[0] for v in identity_maps["skeleton_key"]]
    desalted_values = [str(v) for v in identity_maps["desalted_smiles"]]
    tautomer_values = [str(v) for v in identity_maps["tautomer"]]

    candidates = {
        "exact": list(zip(computed_exact, declared_exact)),
        "skeleton": skeleton_values,
        "desalted": desalted_values,
        "tautomer": tautomer_values,
    }

    keep = np.ones(len(external), dtype=bool)
    counts = {level: 0 for level in EXCLUSION_ORDER}
    for level in EXCLUSION_ORDER:
        pool = lookup[level]
        for i, value in enumerate(candidates[level]):
            if not keep[i]:
                continue
            hit = any(v in pool for v in value) if level == "exact" else value in pool
            if hit:
                keep[i] = False
                counts[level] += 1

    diagnostics = {
        "n_rows": int(len(external)),
        "inchikey_conflicts": int(sum(conflicts)),
        "inchikey_conflict_fraction": round(float(np.mean(conflicts)), 4) if len(external) else 0.0,
        "declared_key_used": "inchikey_declared" in external.columns,
    }
    return keep, counts, diagnostics
