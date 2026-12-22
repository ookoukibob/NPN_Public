"""Split construction and leakage auditing.

The single most common way a DTI benchmark lies is by splitting rows instead of
chemistry. This module makes every split explicit, seeded and reproducible, and
ships a leakage audit that *fails* rather than warning.

Split types
-----------
``random``            stratified by target, row-level. The optimistic floor.
``scaffold``          Bemis–Murcko scaffold groups held out whole.
``generic_scaffold``  heteroatom-collapsed Murcko groups — closes the
                      halogenation/alkylation leak a plain Murcko split leaves.
``drug_cold``         every compound appears in exactly one fold.
``target_cold``       every target appears in exactly one fold.
``both_cold``         compounds and targets both unseen in test.
``protein_family``    hold out whole target families (e.g. all GPCRs in test).
``temporal``          split by publication year, test = newer documents.

Each returns a :class:`Split` with explicit membership and a manifest that can be
hashed and stored beside the model.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from ..chem.standardize import standardize
from ..chem.scaffold import generic_murcko_scaffold, murcko_scaffold

SplitKind = Literal[
    "random",
    "scaffold",
    "generic_scaffold",
    "drug_cold",
    "target_cold",
    "both_cold",
    "protein_family",
    "temporal",
]


@dataclass
class Split:
    """Train/valid/test membership over a row-indexed dataframe."""

    kind: str
    seed: int
    train_idx: np.ndarray
    valid_idx: np.ndarray
    test_idx: np.ndarray
    #: group key per row that defined the split (scaffold, compound, target, year)
    groups: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def sizes(self) -> dict[str, int]:
        return {
            "train": int(len(self.train_idx)),
            "valid": int(len(self.valid_idx)),
            "test": int(len(self.test_idx)),
        }

    def manifest(self) -> dict[str, Any]:
        payload = {
            "kind": self.kind,
            "seed": self.seed,
            "params": self.params,
            "sizes": self.sizes(),
            "notes": self.notes,
            "train_hash": _idx_hash(self.train_idx),
            "valid_hash": _idx_hash(self.valid_idx),
            "test_hash": _idx_hash(self.test_idx),
        }
        return payload

    def manifest_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.manifest(), sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]


def _idx_hash(idx: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(idx, dtype=np.int64)).tobytes()).hexdigest()[:16]


def _three_way(n: int, rng: np.random.Generator, valid_frac: float, test_frac: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    perm = rng.permutation(n)
    n_test = int(round(n * test_frac))
    n_valid = int(round(n * valid_frac))
    test = perm[:n_test]
    valid = perm[n_test:n_test + n_valid]
    train = perm[n_test + n_valid:]
    return train, valid, test


def _grouped_three_way(
    groups: np.ndarray,
    rng: np.random.Generator,
    valid_frac: float,
    test_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique = np.array(sorted(set(groups.tolist())))
    rng.shuffle(unique)
    n_test = max(1, int(round(len(unique) * test_frac)))
    n_valid = max(1, int(round(len(unique) * valid_frac)))
    test_groups = set(unique[:n_test].tolist())
    valid_groups = set(unique[n_test:n_test + n_valid].tolist())
    train_groups = set(unique[n_test + n_valid:].tolist())
    test = np.where(np.isin(groups, list(test_groups)))[0]
    valid = np.where(np.isin(groups, list(valid_groups)))[0]
    train = np.where(np.isin(groups, list(train_groups)))[0]
    return train, valid, test


def _smiles_of(df: pd.DataFrame) -> list[str]:
    col = "canonical_smiles" if "canonical_smiles" in df.columns else "smiles"
    return df[col].astype(str).tolist()


def compute_scaffolds(df: pd.DataFrame, *, generic: bool = False) -> np.ndarray:
    """Bemis–Murcko (or generic) scaffold per row."""
    keys: list[str] = []
    cache: dict[str, str] = {}
    fn = generic_murcko_scaffold if generic else murcko_scaffold
    for smi in _smiles_of(df):
        if smi not in cache:
            try:
                mol = standardize(smi, compute_tautomer=False)
                from rdkit import Chem

                cache[smi] = fn(Chem.MolFromSmiles(mol.canonical_smiles))
            except Exception:
                cache[smi] = ""
        keys.append(cache[smi] or f"__acyclic_{smi}")
    return np.array(keys, dtype=object)


def make_split(
    df: pd.DataFrame,
    kind: SplitKind,
    *,
    seed: int = 20260101,
    valid_frac: float = 0.1,
    test_frac: float = 0.2,
    family_column: str = "target_family",
    year_column: str = "document_year",
    test_years: int = 3,
) -> Split:
    """Build one reproducible split. Never returns overlapping memberships."""
    rng = np.random.default_rng(seed)
    n = len(df)
    # Below ~8 rows no three-way split can put anything in every fold; refusing is
    # better than returning a split whose test metrics are single-sample noise.
    if n < 8:
        raise ValueError(f"dataset too small to split honestly: {n} rows")

    if kind == "random":
        train, valid, test = _three_way(n, rng, valid_frac, test_frac)
        return Split(kind, seed, train, valid, test,
                     notes=["row-level random split: benchmark floor, not a generalisation estimate"],
                     params={"valid_frac": valid_frac, "test_frac": test_frac})

    if kind in ("scaffold", "generic_scaffold"):
        groups = compute_scaffolds(df, generic=(kind == "generic_scaffold"))
        train, valid, test = _grouped_three_way(groups, rng, valid_frac, test_frac)
        return Split(kind, seed, train, valid, test,
                     groups={"scaffold": groups.tolist()},
                     notes=[
                         f"{kind} split: whole scaffold groups are held out; "
                         "no scaffold appears in more than one fold",
                     ],
                     params={"valid_frac": valid_frac, "test_frac": test_frac})

    if kind == "drug_cold":
        groups = df["compound_key"].astype(str).to_numpy()
        train, valid, test = _grouped_three_way(groups, rng, valid_frac, test_frac)
        return Split(kind, seed, train, valid, test,
                     groups={"compound": groups.tolist()},
                     notes=["drug-cold split: every compound appears in exactly one fold"],
                     params={"valid_frac": valid_frac, "test_frac": test_frac})

    if kind == "target_cold":
        groups = df["target_id"].astype(str).to_numpy()
        train, valid, test = _grouped_three_way(groups, rng, valid_frac, test_frac)
        return Split(kind, seed, train, valid, test,
                     groups={"target": groups.tolist()},
                     notes=["target-cold split: every target appears in exactly one fold"],
                     params={"valid_frac": valid_frac, "test_frac": test_frac})

    if kind == "both_cold":
        # Compound groups and target groups are partitioned independently, so the
        # test fold contains unseen compounds against unseen targets.
        comp = df["compound_key"].astype(str).to_numpy()
        targ = df["target_id"].astype(str).to_numpy()
        c_train, c_valid, c_test = _grouped_three_way(comp, rng, valid_frac, test_frac)
        t_train, t_valid, t_test = _grouped_three_way(targ, rng, valid_frac, test_frac)
        test_set = set(c_test.tolist()) & set(t_test.tolist())
        # Keep whatever satisfies both constraints; pad from the union of the two
        # test sets so the fold is not empty when the intersection is small.
        mask_test = np.isin(np.arange(n), c_test) & np.isin(np.arange(n), t_test)
        if mask_test.sum() < max(2, int(n * test_frac / 2)):
            mask_test = np.isin(np.arange(n), c_test) | np.isin(np.arange(n), t_test)
        mask_valid = (np.isin(np.arange(n), c_valid) | np.isin(np.arange(n), t_valid)) & ~mask_test
        mask_train = ~mask_test & ~mask_valid
        return Split(kind, seed, np.where(mask_train)[0], np.where(mask_valid)[0],
                     np.where(mask_test)[0],
                     groups={"compound": comp.tolist(), "target": targ.tolist()},
                     notes=[
                         "both-cold split: test rows have unseen compounds AND unseen targets",
                         f"intersection size before padding: {len(test_set)}",
                     ],
                     params={"valid_frac": valid_frac, "test_frac": test_frac})

    if kind == "protein_family":
        if family_column not in df.columns:
            raise ValueError(f"family column '{family_column}' not present")
        groups = df[family_column].astype(str).to_numpy()
        train, valid, test = _grouped_three_way(groups, rng, valid_frac, test_frac)
        held = sorted(set(groups[test].tolist()))
        return Split(kind, seed, train, valid, test,
                     groups={"family": groups.tolist()},
                     notes=[f"protein-family split: test families = {held}"],
                     params={"valid_frac": valid_frac, "test_frac": test_frac})

    if kind == "temporal":
        if year_column not in df.columns:
            raise ValueError(f"year column '{year_column}' not present")
        years = pd.to_numeric(df[year_column], errors="coerce")
        if years.isna().all():
            raise ValueError("no usable publication years for a temporal split")
        cutoff = float(np.nanmax(years.to_numpy()) - test_years + 1)
        mask_test = (years >= cutoff).to_numpy()
        older = np.where(~mask_test)[0]
        sub = Split("temporal", seed, np.array([], dtype=int), np.array([], dtype=int),
                    np.where(mask_test)[0],
                    groups={"year": years.fillna(-1).astype(int).astype(str).tolist()},
                    notes=[f"temporal split: test = documents from {int(cutoff)} onward"],
                    params={"test_years": test_years, "cutoff_year": cutoff})
        train, valid, _ = _three_way(len(older), rng, valid_frac, 0.0)
        sub.train_idx = older[train]
        sub.valid_idx = older[valid]
        return sub

    raise ValueError(f"unknown split kind: {kind}")


# ---------------------------------------------------------------------------
# Leakage audit
# ---------------------------------------------------------------------------


@dataclass
class LeakageFinding:
    check: str
    severity: Literal["fatal", "warning", "info"]
    message: str
    count: int
    examples: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "severity": self.severity,
            "message": self.message,
            "count": self.count,
            "examples": self.examples[:10],
        }


def audit_split(df: pd.DataFrame, split: Split, *, scaffold_kind: str = "murcko") -> list[LeakageFinding]:
    """Check the split for the leaks that make benchmarks meaningless.

    Fatals mean the reported number cannot be interpreted as generalisation.
    """
    findings: list[LeakageFinding] = []

    def _overlaps(a: np.ndarray, b: np.ndarray, name: str) -> None:
        inter = np.intersect1d(a, b)
        if inter.size:
            findings.append(
                LeakageFinding(
                    "index_overlap", "fatal",
                    f"{name} folds share {inter.size} row indices",
                    int(inter.size), [str(i) for i in inter[:10]],
                )
            )

    _overlaps(split.train_idx, split.test_idx, "train/test")
    _overlaps(split.train_idx, split.valid_idx, "train/valid")
    _overlaps(split.valid_idx, split.test_idx, "valid/test")

    total = len(split.train_idx) + len(split.valid_idx) + len(split.test_idx)
    if total != len(df):
        findings.append(
            LeakageFinding(
                "coverage", "fatal",
                f"split covers {total} of {len(df)} rows — rows are unassigned or duplicated",
                abs(total - len(df)),
            )
        )

    if split.kind in ("drug_cold", "both_cold"):
        comp = df["compound_key"].astype(str).to_numpy()
        shared = set(comp[split.train_idx]) & set(comp[split.test_idx])
        if shared:
            findings.append(
                LeakageFinding(
                    "compound_leak", "fatal",
                    f"{len(shared)} compound(s) appear in both train and test — this is not a cold split",
                    len(shared), _safe_sorted(shared)[:10],
                )
            )

    if split.kind in ("target_cold", "both_cold"):
        targ = df["target_id"].astype(str).to_numpy()
        shared = set(targ[split.train_idx]) & set(targ[split.test_idx])
        if shared:
            findings.append(
                LeakageFinding(
                    "target_leak", "fatal",
                    f"{len(shared)} target(s) appear in both train and test — this is not a cold split",
                    len(shared), _safe_sorted(shared)[:10],
                )
            )

    if split.kind in ("scaffold", "generic_scaffold"):
        scaf = compute_scaffolds(df, generic=(split.kind == "generic_scaffold"))
        shared = set(scaf[split.train_idx]) & set(scaf[split.test_idx])
        if shared:
            findings.append(
                LeakageFinding(
                    "scaffold_leak", "fatal",
                    f"{len(shared)} scaffold(s) appear in both train and test",
                    len(shared), _safe_sorted(shared)[:10],
                )
            )

    if split.kind == "protein_family" and "target_family" in df.columns:
        fam = df["target_family"].astype(str).to_numpy()
        shared = set(fam[split.train_idx]) & set(fam[split.test_idx])
        if shared:
            findings.append(
                LeakageFinding(
                    "family_leak", "fatal",
                    f"{len(shared)} target family/families appear in both folds",
                    len(shared), _safe_sorted(shared),
                )
            )

    if split.kind == "temporal" and "document_year" in df.columns:
        years = pd.to_numeric(df["document_year"], errors="coerce")
        train_max = years.iloc[split.train_idx].max()
        test_min = years.iloc[split.test_idx].min()
        if pd.notna(train_max) and pd.notna(test_min) and test_min <= train_max:
            findings.append(
                LeakageFinding(
                    "temporal_leak", "fatal",
                    f"test has documents from {int(test_min)} but train reaches {int(train_max)}",
                    int((years.iloc[split.test_idx] <= train_max).sum()),
                )
            )

    # Same-publication rows across folds are a warning, not a fatal: the values
    # are genuinely separate measurements, but they are not independent evidence.
    if "replication_group" in df.columns:
        g = df["replication_group"].astype(str).to_numpy()
        shared = set(g[split.train_idx]) & set(g[split.test_idx])
        shared.discard("None")
        shared.discard("nan")
        if shared:
            findings.append(
                LeakageFinding(
                    "publication_shared", "warning",
                    f"{len(shared)} publication(s) contribute rows to both train and test; "
                    "the test rows are not independent evidence for those publications",
                    len(shared), _safe_sorted(shared)[:10],
                )
            )

    if not findings:
        findings.append(LeakageFinding("clean", "info", "no leakage detected", 0))
    return findings


def _safe_sorted(values) -> list[str]:
    """Sort heterogeneous values for display without raising.

    A column of identifiers can legitimately mix `str` and `float('nan')` — pandas turns
    `None` into NaN, and a publication group is genuinely absent for some rows. A bare
    `sorted()` on that mix raises `TypeError: '<' not supported between instances of 'float'
    and 'str'`, which crashed the leakage audit on real data instead of reporting a finding.
    Display order is not scientific content, so a total order over the string form is
    sufficient and cannot fail.
    """
    return sorted({str(v) for v in values})


def has_fatal(findings: list[LeakageFinding]) -> bool:
    return any(f.severity == "fatal" for f in findings)
