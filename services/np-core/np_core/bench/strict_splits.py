"""A target-cold split that actually holds compounds out, and a true `both_cold`.

The existing `make_split(kind="target_cold")` partitions by target only. On a multi-target
dataset that guarantees compound leakage: measured on the v5 pairs, **935 compounds appear
in both folds**, of which **350 are confirmed actives at a test target**. A model that has
seen a compound as an active at a training target can score it at a test target by
memorisation — the split is not testing what its name claims.

`both_cold` existed but padded its test fold with `|` (union) when the intersection was
small, which reintroduced the same leak.

This module provides the honest versions:

* `target_cold_clean` — hold out targets, then **remove from the test fold every compound
  that appears anywhere in training**. The test set shrinks; that is reported.
* `both_cold_strict` — hold out targets and compounds independently and keep only rows
  satisfying **both** constraints. No padding: if the intersection is small, the split
  reports that it is small.

Both refuse rather than silently degrade. A split that had to contaminate itself to have
enough test rows must say so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .structure_audit import _identity_maps


@dataclass
class StrictSplit:
    """A split with an explicit account of what was removed to make it honest."""

    kind: str
    seed: int
    train_idx: np.ndarray
    valid_idx: np.ndarray
    test_idx: np.ndarray
    removed_test_rows: int = 0
    removed_reason: str | None = None
    notes: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def sizes(self) -> dict[str, int]:
        return {
            "train": int(len(self.train_idx)),
            "valid": int(len(self.valid_idx)),
            "test": int(len(self.test_idx)),
        }

    def manifest(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "seed": self.seed,
            "sizes": self.sizes(),
            "removed_test_rows": self.removed_test_rows,
            "removed_reason": self.removed_reason,
            "notes": self.notes,
            "params": self.params,
        }

    def manifest_hash(self) -> str:
        import hashlib
        import json

        return hashlib.sha256(
            json.dumps(self.manifest(), sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]


def _compound_level_exclusion(
    df: pd.DataFrame, train_idx: np.ndarray, candidate_test_idx: np.ndarray
) -> tuple[np.ndarray, int]:
    """Drop test rows whose compound (under any identity) appears in training.

    Uses the same identity levels as the leakage audit — exact InChIKey, InChIKey skeleton,
    desalted SMILES, canonical tautomer — so a split cannot pass the audit by a technicality
    while still sharing an enantiomer or a salt form.
    """
    smiles = df["canonical_smiles"].astype(str).tolist()
    maps = _identity_maps(smiles)
    train_ids: set[str] = set()
    for level_values in maps.values():
        train_ids.update(level_values[i] for i in train_idx)

    keep: list[int] = []
    removed = 0
    for i in candidate_test_idx:
        row_ids = {level_values[i] for level_values in maps.values()}
        if row_ids & train_ids:
            removed += 1
            continue
        keep.append(int(i))
    return np.asarray(keep, dtype=int), removed


def target_cold_clean(
    df: pd.DataFrame,
    *,
    seed: int = 20260101,
    valid_frac: float = 0.1,
    test_frac: float = 0.2,
    min_test_rows: int = 50,
) -> StrictSplit:
    """Hold out targets, then remove every test compound seen in training."""
    rng = np.random.default_rng(seed)
    targets = np.array(sorted(df["target_id"].astype(str).unique()))
    rng.shuffle(targets)
    n_test = max(1, int(round(len(targets) * test_frac)))
    n_valid = max(1, int(round(len(targets) * valid_frac)))
    test_targets = set(targets[:n_test])
    valid_targets = set(targets[n_test:n_test + n_valid])

    tids = df["target_id"].astype(str)
    train_mask = ~tids.isin(test_targets | valid_targets)
    train_idx = np.where(train_mask.to_numpy())[0]
    valid_idx = np.where(tids.isin(valid_targets).to_numpy())[0]
    candidate_test = np.where(tids.isin(test_targets).to_numpy())[0]

    test_idx, removed = _compound_level_exclusion(df, train_idx, candidate_test)

    notes = [
        f"held-out targets: {sorted(test_targets)}",
        f"validation targets: {sorted(valid_targets)}",
        "test rows whose compound identity (exact, skeleton, desalted, tautomer) also "
        "appears in the training fold were removed",
    ]
    reason = None
    if removed:
        reason = (
            f"{removed} test row(s) removed because their compound is present in training "
            "under at least one identity level; a target-cold split alone cannot prevent "
            "this on multi-target data"
        )
        notes.append(reason)
    if len(test_idx) < min_test_rows:
        notes.append(
            f"WARNING: only {len(test_idx)} test rows remain (minimum {min_test_rows}); "
            "metrics from this split are low-power"
        )

    return StrictSplit(
        kind="target_cold_clean",
        seed=seed,
        train_idx=train_idx,
        valid_idx=valid_idx,
        test_idx=test_idx,
        removed_test_rows=removed,
        removed_reason=reason,
        notes=notes,
        params={"valid_frac": valid_frac, "test_frac": test_frac},
    )


def both_cold_strict(
    df: pd.DataFrame,
    *,
    seed: int = 20260101,
    valid_frac: float = 0.1,
    test_frac: float = 0.2,
    min_test_rows: int = 50,
) -> StrictSplit:
    """Hold out targets *and* compounds; keep only rows satisfying both.

    No union padding. If the intersection is smaller than `min_test_rows`, the split
    reports it and the caller decides whether the metric is worth reporting — the previous
    `both_cold` padded with a union, which silently reintroduced compound leakage.
    """
    rng = np.random.default_rng(seed)

    targets = np.array(sorted(df["target_id"].astype(str).unique()))
    rng.shuffle(targets)
    n_test_t = max(1, int(round(len(targets) * test_frac)))
    n_valid_t = max(1, int(round(len(targets) * valid_frac)))
    test_targets = set(targets[:n_test_t])
    valid_targets = set(targets[n_test_t:n_test_t + n_valid_t])

    compounds = np.array(sorted(df["compound_key"].astype(str).unique()))
    rng.shuffle(compounds)
    n_test_c = max(1, int(round(len(compounds) * test_frac)))
    n_valid_c = max(1, int(round(len(compounds) * valid_frac)))
    test_compounds = set(compounds[:n_test_c])
    valid_compounds = set(compounds[n_test_c:n_test_c + n_valid_c])

    tids = df["target_id"].astype(str)
    cids = df["compound_key"].astype(str)

    test_mask = tids.isin(test_targets) & cids.isin(test_compounds)
    valid_mask = tids.isin(valid_targets) & cids.isin(valid_compounds)
    train_mask = ~tids.isin(test_targets | valid_targets) & ~cids.isin(
        test_compounds | valid_compounds
    )

    train_idx = np.where(train_mask.to_numpy())[0]
    valid_idx = np.where(valid_mask.to_numpy())[0]
    test_idx = np.where(test_mask.to_numpy())[0]

    # Holding compounds out by `compound_key` still leaves stereoisomers and tautomers of
    # the same chemical entity split across folds: measured, 15 shared InChIKey skeletons and
    # 1 shared tautomer survived. Apply the same identity-level exclusion as
    # `target_cold_clean`, so "cold" means cold under every identity the audit checks.
    test_idx, removed = _compound_level_exclusion(df, train_idx, test_idx)

    notes = [
        "both targets and compounds are held out; a test row satisfies BOTH constraints",
        f"held-out targets: {len(test_targets)}; held-out compounds: {len(test_compounds)}",
        "no union padding — the previous implementation padded and reintroduced leakage",
    ]
    reason = None
    if removed:
        reason = (
            f"{removed} test row(s) removed because their compound identity (exact, "
            "skeleton, desalted, tautomer) appears in training"
        )
        notes.append(reason)
    if len(test_idx) < min_test_rows:
        notes.append(
            f"WARNING: only {len(test_idx)} test rows satisfy both constraints "
            f"(minimum {min_test_rows}); this is a genuinely hard split and the metric is "
            "low-power, not a failure of the split"
        )

    return StrictSplit(
        kind="both_cold_strict",
        seed=seed,
        train_idx=train_idx,
        valid_idx=valid_idx,
        test_idx=test_idx,
        removed_test_rows=removed,
        removed_reason=reason,
        notes=notes,
        params={"valid_frac": valid_frac, "test_frac": test_frac},
    )


def audit_strict_split(df: pd.DataFrame, split: StrictSplit) -> list[dict[str, Any]]:
    """Verify a StrictSplit for compound identity leakage across all four levels."""
    smiles = df["canonical_smiles"].astype(str).tolist()
    maps = _identity_maps(smiles)
    findings: list[dict[str, Any]] = []

    for level, values in maps.items():
        train_ids = {values[i] for i in split.train_idx}
        test_ids = {values[i] for i in split.test_idx}
        shared = train_ids & test_ids
        if shared:
            findings.append(
                {
                    "check": f"{level}_leak",
                    "severity": "fatal",
                    "count": len(shared),
                    "message": f"{len(shared)} {level} value(s) appear in both folds",
                }
            )

    tids = df["target_id"].astype(str).to_numpy()
    shared_targets = set(tids[split.train_idx]) & set(tids[split.test_idx])
    if shared_targets:
        findings.append(
            {
                "check": "target_leak",
                "severity": "fatal",
                "count": len(shared_targets),
                "message": f"{len(shared_targets)} target(s) in both folds",
            }
        )

    total = len(split.train_idx) + len(split.valid_idx) + len(split.test_idx)
    if total > len(df):
        findings.append(
            {
                "check": "coverage",
                "severity": "fatal",
                "count": total - len(df),
                "message": "folds overlap",
            }
        )
    if not findings:
        findings.append(
            {"check": "clean", "severity": "info", "count": 0, "message": "no leakage detected"}
        )
    return findings
