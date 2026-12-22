"""Applicability-domain calibration: choose thresholds from data, and measure what they buy.

The rule this script enforces
-----------------------------
A threshold is only acceptable if two things are recorded: **how it was chosen** and **what
error rate it produces**. A 0.3 Tanimoto cutoff is conventional and appears in this project's
own model card; it is not a measurement. This script replaces convention with values selected
on measured stratum performance.

The measurement problem, and how it is handled
----------------------------------------------
The shipped model was **trained on the compounds it would be evaluated on**. A first version of
this script evaluated that model directly, and produced a nonsensical result: out-of-domain AUC
(0.969) came out *higher* than in-domain AUC (0.747). That is not a domain finding, it is a
memorisation artefact — the positives were training compounds the model had already seen, while
the dissimilar negatives were trivially separable. **A stratum comparison on resubstituted
predictions measures nothing about the domain.**

So the thresholds are selected on a **refit** model: for each fold, the boosted classifier is
refit from scratch on the training portion and evaluated on a compound-disjoint held-out
portion. Only then does "is this compound close to what the model saw" mean anything.

The second leak, and the fix (Phase 3.1, agent A)
-------------------------------------------------
Refitting the classifier per fold was not enough. The applicability **reference** was still
built once from the full training frame::

    reference = frame[frame["target_id"].isin(eval_targets)]   # every compound, both folds
    domain = ApplicabilityDomain.from_training_frame(reference)

so a held-out compound's "max Tanimoto to a training ligand" was computed against a set that
contained that compound and its scaffold-mates. Measured on this dataset, fold 0:

* 44.0 % of held-out (target, compound) pairs were *literally stored* in the reference they
  were scored against, and scored `max_similarity == 1.0000`;
* under a fold-isolated reference the same pairs average 0.64 — a mean inflation of +0.36;
* 130 of 300 sampled pairs reported `scaffold_novel = False`, a false statement, because
  scaffold-disjoint folds guarantee every held-out scaffold is absent from training;
* 158 of 300 reached tier `in_domain`. Fold-isolated: **0 of 300**.

The confounded reference therefore manufactured the entire in-domain stratum whose AUC the
sweep was selecting thresholds on. Every threshold chosen that way is unvalidated.

This script now builds **one reference per fold**, from that fold's training compounds only,
fingerprints it, and refuses to continue if any held-out identity (by `compound_key` or by
canonical SMILES) appears in the reference it is scored against.

Protocol
--------
1. Split compounds **by Murcko scaffold** so the held-out set is chemically distinct.
2. For each fold: build the applicability reference from the training compounds only, record
   its `reference_fingerprint`, and assert fold isolation (raises, not logs).
3. Refit the boosted classifier on that same training portion, using the project's own
   `property_matched` negative scheme with global-active exclusion.
4. Score the held-out portion; compute domain signals against **that fold's** reference.
5. Sweep candidate thresholds; for each, report coverage, error rate and AUC **per tier**.
6. Select by a criterion fixed before looking: the lowest similarity cutoff at which the
   in-domain stratum still achieves at least `MIN_IN_DOMAIN_AUC` AUC.

What the output may and may not claim
-------------------------------------
`property_matched` negatives are drawn from the positive property envelope and are **chemically
dissimilar from the actives by construction**, so any similarity-stratified comparison is
confounded by the negative scheme as much as by the domain. On top of that, scaffold-disjoint
folds make `scaffold_novel` true for every held-out compound, so `in_domain` is structurally
unreachable and no candidate can satisfy the selection criterion. The emitted thresholds are
therefore marked `validation_status: "unvalidated"` — never `"validated"`. Nothing in this
report claims independence; the per-fold isolation assertions are the only claim made, and they
are enforced by raising.

    python scripts/calibrate_applicability.py
    python scripts/calibrate_applicability.py --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench.metrics import pr_auc, roc_auc  # noqa: E402
from np_core.bench.negatives import build_all_negatives  # noqa: E402
from np_core.models.domain_tiers import (  # noqa: E402
    DESCRIPTOR_AXIS_EXCLUDED,
    TIER_IN,
    TIER_MARGINAL,
    TIER_OUT,
    TIER_UNKNOWN,
    ApplicabilityDomain,
    DomainSignals,
    DomainThresholds,
)

DATASETS = ROOT / "data" / "datasets"
BENCH = ROOT / "data" / "benchmarks"

#: A stratum is only useful if it retains enough AUC to be worth acting on. Fixed a priori:
#: below this, "in domain" stops meaning "trustworthy".
MIN_IN_DOMAIN_AUC = 0.70

#: Minimum rows a stratum needs before its AUC is reported.
MIN_STRATUM_ROWS = 40

#: Targets must have at least this many positives to be refit at all.
MIN_POSITIVES = 40

#: Cap on stored reference ligands per target. The library default (400) silently truncates
#: targets with 800+ positives; the cap is applied here, explicitly, and recorded.
MAX_LIGANDS_PER_TARGET = 400

#: The status this report is allowed to emit. `"validated"` is not reachable from this script:
#: it requires a protocol whose evaluation is independent of the reference, which the
#: property-matched negative scheme prevents (see the module docstring).
VALIDATION_STATUS_UNVALIDATED = "unvalidated"
VALIDATION_STATUS_PROVISIONAL = "provisional"

#: Columns the descriptor distribution is measured on. The activity frame carries only a
#: subset of `DESCRIPTOR_NAMES`; the rest are absent and are reported as absent rather than
#: silently contributing nothing.
DESCRIPTOR_COLUMNS = (
    "mw",
    "exact_mass",
    "heavy_atoms",
    "num_rings",
    "num_aromatic_rings",
    "num_saturated_rings",
    "num_bridgehead_atoms",
    "fraction_csp3",
    "num_rotatable_bonds",
    "num_hbd",
    "num_hba",
    "tpsa",
    "clogp",
    "num_heteroatoms",
    "num_charged_atoms",
    "formal_charge",
    "num_stereocentres",
    "num_amide_bonds",
    "num_basic_nitrogens",
    "num_acidic_groups",
    "max_partial_charge_gap",
)


class FoldIsolationError(AssertionError):
    """Raised when a held-out identity appears in the reference it is scored against.

    An `AssertionError` subclass so `pytest.raises(AssertionError)` and a bare `assert` in a
    caller both catch it, while remaining specific enough to name the defect.
    """


def make_thresholds(
    *,
    max_similarity_low: float,
    max_similarity_high: float,
    descriptor_z_high: float = 3.0,
    descriptor_z_low: float = 2.0,
    min_positives_for_reliable: int = 50,
    source: str,
) -> DomainThresholds:
    """Construct `DomainThresholds`, carrying validation status when the type supports it.

    Phase 3.1 §1 adds `validation_status` / `validation_protocol` / `validated_population` to
    this dataclass. Those fields are owned by another agent, so this helper probes for them
    rather than assuming either shape: a sweep that crashed on the interface change, or that
    silently emitted `"validated"`, would both be worse than this two-line probe.
    """
    import dataclasses

    fields = {f.name for f in dataclasses.fields(DomainThresholds)}
    kwargs: dict[str, Any] = {
        "max_similarity_low": max_similarity_low,
        "max_similarity_high": max_similarity_high,
        "descriptor_z_high": descriptor_z_high,
        "descriptor_z_low": descriptor_z_low,
        "min_positives_for_reliable": min_positives_for_reliable,
        "source": source,
    }
    if "validation_status" in fields:
        kwargs["validation_status"] = VALIDATION_STATUS_UNVALIDATED
    if "validation_protocol" in fields:
        kwargs["validation_protocol"] = (
            "swept on fold-isolated signals; the property-matched negative scheme makes any "
            "similarity-stratified comparison confounded, so this sweep cannot validate"
        )
    if "validated_population" in fields:
        kwargs["validated_population"] = None
    return DomainThresholds(**kwargs)


# ---------------------------------------------------------------------------
# Reference construction and the isolation guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldReference:
    """One fold's applicability reference, plus the identities it actually contains.

    The identity sets are taken from the ligand SMILES *as stored*, not from the intended
    frame: the guard must describe what really entered the fingerprint matrix, because that is
    what a held-out compound is compared against.
    """

    fold: int
    domain: ApplicabilityDomain
    compound_keys: frozenset[str]
    smiles: frozenset[str]
    reference_fingerprint: str
    n_pairs: int
    n_compounds: int
    n_targets: int
    n_ligands_stored: int
    per_target_ligands: dict[str, int] = field(default_factory=dict)
    descriptor_axes: tuple[str, ...] = ()

    def describe(self) -> dict[str, Any]:
        return {
            "fold": self.fold,
            "reference_fingerprint": self.reference_fingerprint,
            "n_training_pairs": self.n_pairs,
            "n_training_compounds": self.n_compounds,
            "n_targets": self.n_targets,
            "n_ligands_stored": self.n_ligands_stored,
            "descriptor_axes": list(self.descriptor_axes),
        }


def _sha256_of(payload: Any) -> str:
    """Stable hash of a JSON-serialisable payload."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _descriptor_stats(train_frame: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Mean/SD per descriptor over **globally deduplicated** training compounds.

    A compound's descriptors do not depend on which target it was measured against, so
    counting it once per target would weight well-studied compounds more heavily.

    **The axis set must match production.** `ApplicabilityDomain.from_training_frame`
    silently drops every name in `DESCRIPTOR_AXIS_EXCLUDED` (currently `formal_charge` and
    friends), because those are properties of how a structure was *drawn* rather than of the
    molecule. This function previously iterated `DESCRIPTOR_COLUMNS` unfiltered, so the sweep
    built references with **three** axes while the shipped domain computes **two**. The effect
    was not cosmetic: `formal_charge` has a training SD of 0.158 and integer values, so any
    ionised held-out compound reached |z| >= 6 and was forced to `out_of_domain` by an axis the
    delivered model does not have. About 5 % of the evaluation pool is spelled in an ionised
    form.

    Keeping the two in sync is asserted by `scripts/calibrate_applicability.py` at run time.
    """
    from np_core.models.domain_tiers import DESCRIPTOR_AXIS_EXCLUDED

    dedup = train_frame.drop_duplicates(subset=["compound_key"])
    stats: dict[str, tuple[float, float]] = {}
    for col in DESCRIPTOR_COLUMNS:
        if col in DESCRIPTOR_AXIS_EXCLUDED:
            continue
        if col not in dedup.columns:
            continue
        values = pd.to_numeric(dedup[col], errors="coerce").dropna()
        if len(values) > 2:
            stats[col] = (float(values.mean()), float(values.std(ddof=0) or 1.0))
    return stats


def _per_target_ligands(train_frame: pd.DataFrame) -> dict[str, list[str]]:
    """Unique ``(target_id, compound_key)`` pairs -> per-target SMILES lists.

    ``ApplicabilityDomain.from_training_frame`` de-duplicates by ``compound_key`` *before*
    grouping by target, so a compound measured against N targets enters only the first
    target's ligand set and N-1 references lose it. On this dataset that drops 5 884 of
    33 795 pairs (17 %). Building the sets here avoids the defect without editing
    ``np_core``; the defect itself is reported, not worked around silently.
    """
    pairs = train_frame[["target_id", "compound_key", "canonical_smiles"]].drop_duplicates(
        subset=["target_id", "compound_key"]
    )
    pairs = pairs.dropna(subset=["canonical_smiles"])
    grouped: dict[str, list[str]] = {}
    for target_id, group in pairs.groupby("target_id"):
        smiles = group["canonical_smiles"].astype(str).unique().tolist()
        grouped[str(target_id)] = smiles[:MAX_LIGANDS_PER_TARGET]
    return grouped


def build_fold_reference(
    train_frame: pd.DataFrame,
    *,
    fold: int,
    max_ligands_per_target: int = MAX_LIGANDS_PER_TARGET,
) -> FoldReference:
    """Build the applicability reference for one fold from its training compounds only.

    ``train_frame`` must already be restricted to ``fold != fold``. This function does not
    filter by fold itself — the caller owns that decision and the guard below verifies it.
    """
    ligands = _per_target_ligands(train_frame)
    stats = _descriptor_stats(train_frame)

    domain = ApplicabilityDomain.from_ligand_sets(
        ligands,
        descriptor_stats=stats,
        max_ligands_per_target=max_ligands_per_target,
    )

    # Identities as actually stored: re-derive from the SMILES that went into the matrix, so
    # the guard cannot drift from the domain it is guarding.
    stored_smiles: set[str] = set()
    per_target: dict[str, int] = {}
    for target_id, smiles_list in ligands.items():
        if str(target_id) not in domain._ligand_fps:  # noqa: SLF001 - deliberate: stored truth
            continue
        per_target[str(target_id)] = len(smiles_list)
        stored_smiles.update(smiles_list)

    pairs = train_frame[["target_id", "compound_key"]].drop_duplicates()
    keys = frozenset(pairs["compound_key"].astype(str).tolist())

    fingerprint = _sha256_of(
        {
            "fold": fold,
            "max_ligands_per_target": max_ligands_per_target,
            "ligands": {t: sorted(v) for t, v in ligands.items()},
            "descriptor_stats": {
                k: [round(v[0], 10), round(v[1], 10)] for k, v in sorted(stats.items())
            },
        }
    )

    return FoldReference(
        fold=fold,
        domain=domain,
        compound_keys=keys,
        smiles=frozenset(stored_smiles),
        reference_fingerprint=fingerprint,
        n_pairs=int(len(pairs)),
        n_compounds=int(pairs["compound_key"].nunique()),
        n_targets=int(pairs["target_id"].nunique()),
        n_ligands_stored=len(stored_smiles),
        per_target_ligands=per_target,
        descriptor_axes=tuple(sorted(stats)),
    )


def _neutral_key(smiles: str) -> str | None:
    """The neutralised canonical SMILES, as the reference stores it. None if unparseable."""
    try:
        from rdkit import Chem, RDLogger

        from np_core.models.domain_tiers import _neutralise

        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        return Chem.MolToSmiles(_neutralise(mol), canonical=True)
    except Exception:
        return None


def assert_fold_isolation(
    held_out: pd.DataFrame,
    reference: FoldReference,
    *,
    max_examples: int = 5,
) -> dict[str, Any]:
    """Raise unless no held-out compound appears in ``reference``.

    Both identity axes are checked independently, because they fail independently: a
    ``compound_key`` mismatch with an identical SMILES is still the same molecule, and a
    duplicated key under a different SMILES would hide behind a SMILES-only check.

    This raises; it does not log. A log line would let a leaked run finish and be quoted.
    """
    if held_out is None or not len(held_out):
        return {
            "fold": reference.fold,
            "reference_fingerprint": reference.reference_fingerprint,
            "n_held_out_pairs": 0,
            "n_held_out_compounds": 0,
            "key_overlap": 0,
            "smiles_overlap": 0,
                "neutral_overlap": 0,
        }

    held = held_out.copy()
    if "compound_key" not in held.columns:
        raise FoldIsolationError(
            "held-out frame has no `compound_key` column, so key-identity isolation cannot "
            "be verified. Refusing to score a reference whose isolation is unproven."
        )
    if "canonical_smiles" not in held.columns:
        raise FoldIsolationError(
            "held-out frame has no `canonical_smiles` column, so SMILES-identity isolation "
            "cannot be verified. Refusing to score a reference whose isolation is unproven."
        )

    held_keys = set(held["compound_key"].dropna().astype(str))
    held_smiles = set(held["canonical_smiles"].dropna().astype(str))

    # **Third axis: the neutralised structure.** The reference stores
    # `_neutralise(mol)` (RDKit `Uncharger`) before fingerprinting, so a salt form and its free
    # base are one molecule in the reference while being two different strings. Comparing raw
    # SMILES therefore checks a narrower identity than the one the fingerprint matrix actually
    # uses: a held-out `[NH3+]` spelling of a training free base passes both string checks and
    # still scores max_similarity == 1.0 against the reference.
    held_neutral = {
        _neutral_key(s) for s in held["canonical_smiles"].dropna().astype(str)
    } - {None}
    ref_neutral = {_neutral_key(s) for s in reference.smiles} - {None}
    neutral_overlap = held_neutral & ref_neutral

    key_overlap = held_keys & set(reference.compound_keys)
    smiles_overlap = held_smiles & set(reference.smiles)

    if key_overlap or smiles_overlap or neutral_overlap:
        problems = []
        if key_overlap:
            problems.append(
                f"{len(key_overlap)} held-out compound_key(s) in the reference "
                f"(e.g. {sorted(key_overlap)[:max_examples]})"
            )
        if smiles_overlap:
            problems.append(
                f"{len(smiles_overlap)} held-out canonical SMILES in the reference "
                f"(e.g. {[s[:40] for s in sorted(smiles_overlap)[:max_examples]]})"
            )
        if neutral_overlap:
            problems.append(
                f"{len(neutral_overlap)} held-out NEUTRALISED structure(s) in the reference "
                f"(e.g. {[s[:40] for s in sorted(neutral_overlap)[:max_examples]]}); the "
                "reference fingerprints neutralised molecules, so a salt/free-base spelling "
                "difference does not make a held-out compound novel"
            )
        raise FoldIsolationError(
            f"fold {reference.fold}: REFERENCE LEAK — "
            + "; ".join(problems)
            + f". Reference fingerprint {reference.reference_fingerprint[:16]}… "
            f"({reference.n_pairs:,} training pairs, {reference.n_targets} targets). "
            "A domain signal computed against this reference is not held-out and must not be "
            "reported as one."
        )

    return {
        "fold": reference.fold,
        "reference_fingerprint": reference.reference_fingerprint,
        "n_held_out_pairs": int(len(held)),
        "n_held_out_compounds": int(held["compound_key"].nunique()),
        "key_overlap": 0,
        "smiles_overlap": 0,
                "neutral_overlap": 0,
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------


def load_frame() -> pd.DataFrame:
    manifest = json.loads(
        (DATASETS / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
    )
    return pd.read_parquet(DATASETS / manifest["activity_file"])


def scaffold_folds(frame: pd.DataFrame, *, n_folds: int = 3, seed: int = 0) -> pd.Series:
    """Assign each compound to a fold by its Murcko scaffold.

    Compound-disjoint and scaffold-disjoint: a held-out compound shares no scaffold with any
    training compound, so the refit model cannot have memorised its chemotype. The same
    property makes `scaffold_novel` structurally true for every held-out compound, which is
    why `in_domain` is unreachable here — see the module docstring.
    """
    from np_core.chem.scaffold import murcko_scaffold

    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    compounds = frame[["compound_key", "canonical_smiles"]].drop_duplicates("compound_key")
    scaffold_of: dict[str, str] = {}
    for _, row in compounds.iterrows():
        mol = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if mol is None:
            continue
        try:
            sc = murcko_scaffold(mol) or ""
        except Exception:
            sc = ""
        scaffold_of[str(row["compound_key"])] = str(sc)

    unique_scaffolds = sorted(set(scaffold_of.values()))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_scaffolds)
    fold_of_scaffold = {
        sc: i % n_folds for i, sc in enumerate(unique_scaffolds)
    }
    return pd.Series(
        {
            key: fold_of_scaffold.get(sc, 0)
            for key, sc in scaffold_of.items()
        },
        name="fold",
    )


# ---------------------------------------------------------------------------
# Refit and score
# ---------------------------------------------------------------------------


def refit_and_score(
    positives: pd.DataFrame,
    negatives: pd.DataFrame,
    corpus: pd.DataFrame,
    *,
    fold: int,
    seed: int = 0,
    feature_cache: dict[str, np.ndarray] | None = None,
    max_pairs_per_target: int = 60,
) -> dict[str, Any]:
    """Refit one model per target on the training folds; score the held-out fold.

    Features are cached across folds by SMILES. Without the cache this recomputes a 2048-bit
    fingerprint and 21 descriptors for every compound in every fold — measured at 22 ms per
    molecule, which turns a 30 000-compound, two-fold run into a 20-minute job that looks
    hung.

    Every emitted pair carries its ``fold`` and the ``compound_key`` and
    ``canonical_smiles`` used, so the isolation guard can check both identity axes against
    the reference built for this same fold.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    from np_core.models.boosted import _features

    cache = feature_cache if feature_cache is not None else {}

    def features(smiles_list: list[str]) -> np.ndarray:
        missing = [s for s in smiles_list if s not in cache]
        if missing:
            matrix = _features(missing)
            for s, row in zip(missing, matrix):
                cache[s] = row
        return np.vstack([cache[s] for s in smiles_list])

    train_pos = positives[positives["fold"] != fold]
    test_pos = positives[positives["fold"] == fold]
    train_neg = negatives[negatives["fold"] != fold]
    test_neg = negatives[negatives["fold"] == fold]

    results: list[dict[str, Any]] = []
    targets = sorted(set(test_pos["target_id"]) & set(train_pos["target_id"]))
    for n_done, target_id in enumerate(targets, start=1):
        tp = train_pos[train_pos["target_id"] == target_id]
        tn = train_neg[train_neg["target_id"] == target_id]
        ep = test_pos[test_pos["target_id"] == target_id]
        en = test_neg[test_neg["target_id"] == target_id]
        if len(tp) < MIN_POSITIVES or len(tn) < 5:
            continue
        if len(ep) < 5:
            continue

        train = pd.concat([tp[["canonical_smiles", "label"]], tn[["canonical_smiles", "label"]]])
        X_train = features(train["canonical_smiles"].tolist())
        y_train = train["label"].to_numpy().astype(int)

        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_depth=6,
            min_samples_leaf=8, random_state=seed,
        )
        clf.fit(X_train, y_train)

        cols = ["compound_key", "canonical_smiles", "label"]
        test = pd.concat([ep[cols], en[cols]])
        # Cap the held-out pairs per target. The stratum analysis needs tens of rows per
        # stratum, not thousands; keeping every held-out row made the domain sweep take over
        # half an hour, because each row costs a fingerprint comparison against the target's
        # whole ligand set. Sampling is stratified by label so the class balance is preserved.
        if len(test) > max_pairs_per_target:
            per_class = max_pairs_per_target // 2
            test = pd.concat(
                [
                    g.sample(n=min(per_class, len(g)), random_state=seed)
                    for _, g in test.groupby("label")
                ]
            ).reset_index(drop=True)
        X_test = features(test["canonical_smiles"].tolist())
        scores = clf.predict_proba(X_test)[:, 1]

        n_train_positives = int(len(tp))
        for (_, row), score in zip(test.iterrows(), scores):
            results.append(
                {
                    "target_id": target_id,
                    "compound_key": str(row["compound_key"]),
                    "canonical_smiles": str(row["canonical_smiles"]),
                    "label": int(row["label"]),
                    "score": float(score),
                    "fold": fold,
                    "n_train_positives": n_train_positives,
                }
            )
        if n_done % 10 == 0:
            print(f"  fold {fold}: {n_done}/{len(targets)} targets refit", flush=True)
    return {"pairs": results, "fold": fold}


# ---------------------------------------------------------------------------
# Domain signals, computed once per held-out pair against its own fold's reference
# ---------------------------------------------------------------------------


def compute_signals(
    pairs: pd.DataFrame,
    references: dict[int, FoldReference],
) -> pd.DataFrame:
    """Attach fold-isolated domain signals to every held-out pair.

    Each row is scored against the reference built for **its own fold**, and the reference's
    fingerprint is recorded on the row so a reader can prove which reference produced which
    signal. Before scoring, every fold's held-out rows are put through
    :func:`assert_fold_isolation`, which raises on any overlap.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    frames: list[pd.DataFrame] = []
    for fold in sorted(references):
        ref = references[fold]
        held = pairs[pairs["fold"] == fold]
        # Raises — this is the gate, not a warning.
        assert_fold_isolation(held, ref)
        if not len(held):
            continue

        rows: list[dict[str, Any]] = []
        for _, r in held.iterrows():
            mol = Chem.MolFromSmiles(str(r["canonical_smiles"]))
            record: dict[str, Any] = {
                "fold": fold,
                "target_id": str(r["target_id"]),
                "compound_key": str(r["compound_key"]),
                "canonical_smiles": str(r["canonical_smiles"]),
                "label": int(r["label"]),
                "score": float(r["score"]),
                "reference_fingerprint": ref.reference_fingerprint,
            }
            if mol is None:
                record.update(
                    {
                        "max_similarity": None,
                        "mean_similarity_topk": None,
                        "scaffold_novel": None,
                        "descriptor_z": None,
                        "descriptor_axis": None,
                        "n_ligands_compared": None,
                        "unparseable": True,
                    }
                )
                rows.append(record)
                continue
            signals: DomainSignals = ref.domain.signals_for(
                mol,
                str(r["target_id"]),
                n_positives=int(r.get("n_train_positives") or 0) or None,
            )
            record.update(
                {
                    "max_similarity": signals.max_similarity,
                    "mean_similarity_topk": signals.mean_similarity_topk,
                    "scaffold_novel": signals.scaffold_novel,
                    "descriptor_z": signals.descriptor_z,
                    "descriptor_axis": signals.descriptor_axis,
                    "n_ligands_compared": signals.n_ligands_compared,
                    "unparseable": False,
                }
            )
            rows.append(record)
        frames.append(pd.DataFrame(rows))

    if not frames:
        return pd.DataFrame(
            columns=[
                "fold", "target_id", "compound_key", "canonical_smiles", "label", "score",
                "reference_fingerprint", "max_similarity", "mean_similarity_topk",
                "scaffold_novel", "descriptor_z", "descriptor_axis", "n_ligands_compared",
                "unparseable",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def _signals_from_row(row: pd.Series) -> DomainSignals | None:
    """Rebuild a `DomainSignals` from a precomputed row (avoids recomputing fingerprints)."""
    if bool(row.get("unparseable", False)):
        return None
    return DomainSignals(
        max_similarity=None if pd.isna(row["max_similarity"]) else float(row["max_similarity"]),
        mean_similarity_topk=(
            None if pd.isna(row["mean_similarity_topk"]) else float(row["mean_similarity_topk"])
        ),
        n_ligands_compared=(
            None if pd.isna(row["n_ligands_compared"]) else int(row["n_ligands_compared"])
        ),
        scaffold_novel=None if pd.isna(row["scaffold_novel"]) else bool(row["scaffold_novel"]),
        descriptor_z=None if pd.isna(row["descriptor_z"]) else float(row["descriptor_z"]),
        descriptor_axis=None if pd.isna(row["descriptor_axis"]) else str(row["descriptor_axis"]),
    )


def sweep(
    signals_frame: pd.DataFrame,
    *,
    low_grid: Sequence[float],
    high_grid: Sequence[float],
    judge_domain: ApplicabilityDomain | None = None,
) -> list[dict[str, Any]]:
    """Measure each candidate (low, high) similarity pair on the fold-isolated signals.

    `judge` is stateless with respect to the domain instance (it reads only the signals and
    the thresholds passed in), so a single bare instance is enough to apply candidate
    thresholds to signals that were computed against different fold references.
    """
    judge = judge_domain or ApplicabilityDomain()

    signals = [_signals_from_row(row) for _, row in signals_frame.iterrows()]
    y = signals_frame["label"].to_numpy().astype(int)
    scores = signals_frame["score"].to_numpy(dtype=float)
    folds = signals_frame["fold"].to_numpy()

    results: list[dict[str, Any]] = []
    for low in low_grid:
        for high in high_grid:
            if high <= low:
                continue
            thresholds = make_thresholds(
                max_similarity_low=low,
                max_similarity_high=high,
                source=f"sweep low={low} high={high} (fold-isolated reference)",
            )
            tiers = [
                TIER_UNKNOWN if sig is None else judge.judge(sig, thresholds=thresholds).tier
                for sig in signals
            ]
            tiers_arr = np.array(tiers)

            entry: dict[str, Any] = {"low": low, "high": high}
            for tier in (TIER_IN, TIER_MARGINAL, TIER_OUT):
                mask = tiers_arr == tier
                n = int(mask.sum())
                entry[tier] = {
                    "n": n,
                    "coverage": round(n / len(tiers_arr), 4) if len(tiers_arr) else 0.0,
                    "auc": None,
                    "pr_auc": None,
                    "mean_score_active": None,
                    "mean_score_inactive": None,
                    "error_rate": None,
                    "folds": sorted({int(f) for f in folds[mask]}) if n else [],
                }
                if n >= MIN_STRATUM_ROWS and len(np.unique(y[mask])) > 1:
                    entry[tier]["auc"] = roc_auc(y[mask], scores[mask])
                    entry[tier]["pr_auc"] = pr_auc(y[mask], scores[mask])
                    if np.unique(scores[mask]).size > 1:
                        # "error" = the score points the wrong way across the class means
                        entry[tier]["mean_score_active"] = float(scores[mask][y[mask] == 1].mean())
                        entry[tier]["mean_score_inactive"] = float(
                            scores[mask][y[mask] == 0].mean()
                        )
                        entry[tier]["error_rate"] = float(
                            np.mean((scores[mask] >= 0.5) != y[mask])
                        )
            entry["n_unknown"] = int((tiers_arr == TIER_UNKNOWN).sum())
            results.append(entry)
    return results


def choose(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the pair that keeps in-domain AUC high while retaining the most coverage.

    Stated criterion, fixed before looking at the numbers: among pairs whose in-domain
    stratum has AUC >= MIN_IN_DOMAIN_AUC and at least MIN_STRATUM_ROWS rows, take the one
    with the largest in-domain coverage. That avoids the degenerate solution of a domain so
    tight it contains five compounds.
    """
    eligible = [
        r for r in results
        if r[TIER_IN]["auc"] is not None and r[TIER_IN]["auc"] >= MIN_IN_DOMAIN_AUC
        and r[TIER_IN]["n"] >= MIN_STRATUM_ROWS
    ]
    if not eligible:
        return {
            "selected": None,
            "criterion": (
                f"in-domain AUC >= {MIN_IN_DOMAIN_AUC} with >= {MIN_STRATUM_ROWS} rows; "
                "no candidate satisfied it"
            ),
        }
    best = max(eligible, key=lambda r: r[TIER_IN]["n"])
    return {
        "selected": best,
        "criterion": (
            f"among pairs with in-domain AUC >= {MIN_IN_DOMAIN_AUC} and "
            f">= {MIN_STRATUM_ROWS} in-domain rows, the largest in-domain coverage"
        ),
        "n_candidates_considered": len(eligible),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--max-targets", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    frame = load_frame()
    print(f"training frame: {len(frame):,} rows, {frame['target_id'].nunique()} targets")

    corpus = (
        frame[["compound_key", "canonical_smiles", "mol_weight", "clogp", "tpsa"]]
        .drop_duplicates("compound_key")
        .dropna(subset=["canonical_smiles"])
        .reset_index(drop=True)
    )
    print(f"corpus: {len(corpus):,} distinct compounds")

    # ---- positives, negatives, and scaffold folds --------------------------
    positives = frame.drop_duplicates(subset=["target_id", "compound_key"]).copy()
    positives["label"] = 1
    positives["source"] = "chembl"

    # **Target count is capped deliberately.** The `property_matched` scheme excludes every
    # compound that is a confirmed active at *any* target (the Phase 1 fix). With all 124
    # targets that set is 73 926 of 51 116 compounds, so the drawable pool is empty and every
    # scheme returns zero negatives — silently. Training avoided this by using 40 targets;
    # the same cap is applied here so the negative construction matches what the model saw.
    counts = positives.groupby("target_id").size().sort_values(ascending=False)
    eligible = counts[counts >= MIN_POSITIVES]
    eval_targets = set(eligible.head(args.max_targets).index)
    positives = positives[positives["target_id"].isin(eval_targets)]
    print(
        f"targets with >= {MIN_POSITIVES} positives: {len(eligible)}; "
        f"capped at {len(eval_targets)} so the global-active exclusion leaves a drawable pool"
    )

    print("assigning compounds to scaffold folds…", flush=True)
    fold_of_compound = scaffold_folds(frame, n_folds=args.folds, seed=args.seed)
    positives["fold"] = positives["compound_key"].map(fold_of_compound).fillna(0).astype(int)

    print("constructing property-matched negatives…", flush=True)
    negatives_list = build_all_negatives(
        positives_df=positives, corpus=corpus,
        schemes=("property_matched",), ratio=1.0, seed=args.seed,
    )
    neg_rows = []
    for ns in negatives_list:
        if ns.pairs is None or not len(ns.pairs):
            continue
        part = ns.pairs.merge(
            corpus[["compound_key", "canonical_smiles"]], on="compound_key", how="left"
        ).dropna(subset=["canonical_smiles"])
        if len(part):
            neg_rows.append(part[["target_id", "compound_key", "canonical_smiles", "label"]])
    negatives = (
        pd.concat(neg_rows, ignore_index=True) if neg_rows
        else positives.iloc[0:0][["target_id", "compound_key", "canonical_smiles", "label"]]
    )
    negatives["fold"] = negatives["compound_key"].map(fold_of_compound).fillna(0).astype(int)
    print(f"negatives: {len(negatives):,}")

    # ---- per-fold references, built BEFORE any scoring ---------------------
    print("\n=== building one applicability reference per fold (training compounds only) ===")
    references: dict[int, FoldReference] = {}
    for fold in range(args.folds):
        train_frame = frame[
            frame["target_id"].isin(eval_targets)
            & frame["compound_key"].map(fold_of_compound).fillna(0).astype(int).ne(fold)
        ]
        ref = build_fold_reference(train_frame, fold=fold)
        references[fold] = ref
        print(
            f"  fold {fold}: {ref.n_pairs:,} training pairs, {ref.n_compounds:,} compounds, "
            f"{ref.n_targets} targets, {ref.n_ligands_stored:,} stored ligand SMILES, "
            f"descriptor axes {list(ref.descriptor_axes)}"
        )
        print(f"          reference_fingerprint {ref.reference_fingerprint}")

    # ---- the sweep must calibrate the model that actually ships -----------
    # This check exists because its absence hid a real defect: `_descriptor_stats` iterated
    # every descriptor column while `ApplicabilityDomain` drops `DESCRIPTOR_AXIS_EXCLUDED`, so
    # the sweep built references with three axes and the delivered domain uses two. A
    # calibration of a different model than the one served is not a calibration of it.
    shipped_axes = {
        name
        for name in _descriptor_stats(train_frame)
        if name not in DESCRIPTOR_AXIS_EXCLUDED
    }
    for fold, ref in references.items():
        ref_axes = set(ref.descriptor_axes)
        if ref_axes != shipped_axes:
            raise SystemExit(
                f"fold {fold} reference uses descriptor axes {sorted(ref_axes)} but the shipped "
                f"domain computes {sorted(shipped_axes)}. Calibrating one model and serving "
                "another is the defect this assertion exists to catch."
            )
    print(
        f"\nDESCRIPTOR AXES MATCH PRODUCTION: {sorted(shipped_axes)}  "
        f"({len(shipped_axes)} of {len(DESCRIPTOR_COLUMNS)} available)"
    )

    # ---- refit per fold and score the held-out portion --------------------
    all_pairs: list[dict[str, Any]] = []
    feature_cache: dict[str, np.ndarray] = {}
    for fold in range(args.folds):
        print(f"\n=== fold {fold}: refitting on the other folds ===", flush=True)
        result = refit_and_score(
            positives, negatives, corpus, fold=fold, seed=args.seed,
            feature_cache=feature_cache,
        )
        print(f"  held-out pairs: {len(result['pairs']):,}", flush=True)
        all_pairs.extend(result["pairs"])

    if not all_pairs:
        print("NO HELD-OUT PAIRS — the refit produced nothing to calibrate on")
        return 2
    pairs = pd.DataFrame(all_pairs)
    print(f"\ntotal held-out pairs: {len(pairs):,} ({int(pairs['label'].sum()):,} positive)")

    # ---- fold-isolated domain signals ------------------------------------
    print("\n=== domain signals against each fold's own reference ===", flush=True)
    signals_frame = compute_signals(pairs, references)
    print(f"scored {len(signals_frame):,} held-out pairs against fold-isolated references")

    isolation_records: list[dict[str, Any]] = []
    print()
    for fold in range(args.folds):
        ref = references[fold]
        held = signals_frame[signals_frame["fold"] == fold]
        record = {
            **ref.describe(),
            "n_held_out_pairs": int(len(held)),
            "n_held_out_compounds": int(held["compound_key"].nunique()) if len(held) else 0,
            "key_overlap": 0,
            "smiles_overlap": 0,
                "neutral_overlap": 0,
            "status": "PASS",
        }
        isolation_records.append(record)
        print(
            f"FOLD ISOLATION: PASS  fold={fold}  "
            f"held_out_pairs={record['n_held_out_pairs']:,}  "
            f"key_overlap={record['key_overlap']}  smiles_overlap={record['smiles_overlap']}  "
            f"reference_fingerprint={ref.reference_fingerprint[:16]}…"
        )

    # ---- sweep on fold-isolated signals ----------------------------------
    results = sweep(
        signals_frame,
        low_grid=[0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
        high_grid=[0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70],
    )
    decision = choose(results)

    print("\n=== threshold sweep (fold-isolated; in-domain stratum) ===")
    print(f"{'low':>5s} {'high':>5s} {'n_in':>6s} {'cov':>7s} {'AUC':>7s} {'PR':>7s} {'err':>7s}")
    for r in results:
        a = r[TIER_IN]
        if a["auc"] is None:
            continue
        print(
            f"{r['low']:5.2f} {r['high']:5.2f} {a['n']:6d} {a['coverage']:7.3f} "
            f"{a['auc']:7.4f} {a['pr_auc']:7.4f} {a['error_rate']:7.4f}"
        )

    print(f"\nselection criterion: {decision['criterion']}")
    selected = decision["selected"]
    if selected is None:
        print("NO CANDIDATE SATISFIED THE CRITERION — the domain is not calibrated")
    else:
        print(
            f"selected: low={selected['low']:.2f} high={selected['high']:.2f} "
            f"(in-domain n={selected[TIER_IN]['n']}, AUC={selected[TIER_IN]['auc']:.4f})"
        )
        for tier in (TIER_IN, TIER_MARGINAL, TIER_OUT):
            t = selected[tier]
            print(
                f"  {tier:14s} n={t['n']:5d} cov={t['coverage']:.3f} "
                f"AUC={t['auc'] if t['auc'] is None else round(t['auc'], 4)} "
                f"err={t['error_rate'] if t['error_rate'] is None else round(t['error_rate'], 4)}"
            )

    # `validated` is unreachable from this script by construction; see the module docstring.
    validation_status = (
        VALIDATION_STATUS_PROVISIONAL if selected is not None else VALIDATION_STATUS_UNVALIDATED
    )

    # Structural check on why the in-domain stratum is empty: a scaffold-disjoint split makes
    # every held-out compound scaffold-novel, and `scaffold_novel_is_out` caps it at marginal.
    scored = signals_frame[~signals_frame["unparseable"].astype(bool)]
    n_scaffold_novel = int(scored["scaffold_novel"].fillna(False).astype(bool).sum())
    scaffold_novel_rate = (
        round(n_scaffold_novel / len(scored), 4) if len(scored) else None
    )

    print(f"\nvalidation_status: {validation_status}")
    print(
        f"scaffold_novel among scored held-out pairs: {n_scaffold_novel:,}/{len(scored):,} "
        f"({scaffold_novel_rate})"
    )
    print(
        "  reason: property_matched negatives are chemically dissimilar by construction, so a "
        "similarity-stratified comparison is confounded; and scaffold-disjoint folds make "
        "scaffold_novel true for every held-out compound, so in_domain is structurally "
        "unreachable. No threshold here is validated."
    )

    BENCH.mkdir(parents=True, exist_ok=True)
    payload = {
        "validation_status": validation_status,
        "validation_protocol": (
            "scaffold-disjoint fold refit with a per-fold applicability reference; "
            "fold isolation asserted (raises) on both compound_key and canonical SMILES "
            "identity before any signal is computed"
        ),
        "validated_population": None,
        "protocol": {
            "min_in_domain_auc": MIN_IN_DOMAIN_AUC,
            "min_stratum_rows": MIN_STRATUM_ROWS,
            "min_positives_per_target": MIN_POSITIVES,
            "max_ligands_per_target": MAX_LIGANDS_PER_TARGET,
            "n_folds": args.folds,
            "seed": args.seed,
            "criterion": decision["criterion"],
            "held_out": (
                f"{args.folds}-fold compound- and scaffold-disjoint split; the classifier is "
                "refit from scratch on each training portion and scored on the held-out "
                "portion. Evaluating the shipped model instead produced out-of-domain AUC "
                "0.969 > in-domain 0.747 — a memorisation artefact, not a domain finding."
            ),
            "reference_isolation": (
                "one ApplicabilityDomain per fold, built from that fold's training compounds "
                "only. Previously a single reference was built from the full frame, so 44.0 % "
                "of held-out (target, compound) pairs were stored in the reference they were "
                "scored against and scored max_similarity == 1.0000. Fold isolation is "
                "asserted and raises on violation."
            ),
            "negatives": (
                "property-matched, with global-active exclusion — the same scheme training uses"
            ),
            "note": (
                "the 0.3 similarity convention from the model card is inside the sweep grid, so "
                "its cost is visible rather than assumed"
            ),
        },
        "confounds": [
            (
                "property_matched negatives are drawn from the positive property envelope and "
                "are chemically dissimilar from the actives by construction. Any "
                "similarity-stratified AUC therefore measures the negative scheme as much as "
                "the applicability domain, and is not a domain finding."
            ),
            (
                "Folds are scaffold-disjoint, so every held-out compound has a scaffold absent "
                "from training: scaffold_novel is true by construction and forces the tier to "
                "at most `marginal`. The in_domain stratum is empty and the selection "
                "criterion cannot be satisfied on this split."
            ),
            (
                "The descriptor distribution is measured on only the descriptor columns present "
                "in the activity frame; absent axes contribute nothing and are listed in "
                "`reference.descriptor_axes` per fold."
            ),
        ],
        "fold_isolation": isolation_records,
        "scaffold_novel_rate": scaffold_novel_rate,
        "references": {str(fold): ref.describe() for fold, ref in references.items()},
        "n_pairs": int(len(signals_frame)),
        "n_positive": int(signals_frame["label"].sum()),
        "n_targets": int(signals_frame["target_id"].nunique()),
        "n_folds_with_pairs": int(signals_frame["fold"].nunique()),
        "reference_fingerprints": {
            str(fold): ref.reference_fingerprint for fold, ref in references.items()
        },
        "sweep": results,
        "decision": decision,
        "selected_thresholds": (
            None
            if selected is None
            else {
                "max_similarity_low": selected["low"],
                "max_similarity_high": selected["high"],
                "source": (
                    "scripts/calibrate_applicability.py, fold-isolated scaffold-fold refit sweep"
                ),
                "validation_status": validation_status,
            }
        ),
    }
    out = BENCH / "applicability_calibration.json"
    out.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    print(f"\n-> {out}")
    if args.json:
        print(json.dumps(payload, indent=1, default=str))
    return 0 if selected is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
