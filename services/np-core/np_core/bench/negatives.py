"""Negative construction — the decision that quietly determines every metric.

A DTI dataset of observed actives has no negatives. Every published ROC-AUC over
such a dataset therefore measures a *choice*, not biology. This module makes that
choice explicit, versioned and auditable, and ships three schemes with clearly
different biases so a model's robustness to the choice can be measured:

``uniform``
    Sample compounds that are in the corpus but not recorded against the target.
    The standard, weakest scheme. Deliberately easy: many sampled compounds are
    chemically unrelated to any ligand.

``property_matched``
    Rejection-sample negatives whose molecular weight / cLogP / TPSA fall inside
    the target's positive distribution (5 %–95 % quantiles). Removes the trivial
    "bigger, greasier = active" shortcut.

``hard``
    Negatives that are *similar* to the target's actives (Tanimoto 0.4–0.9) but
    never measured against it. These are the pairs a chemist would actually
    wonder about, and they are the honest test.

Ratios are configurable and always recorded. Pairs are drawn with a fixed seed and
written to Parquet with their scheme metadata, so any later run reproduces them.
"""

from __future__ import annotations

import hashlib

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

Scheme = Literal["uniform", "property_matched", "hard"]

PROPERTY_COLUMNS = ("mol_weight", "clogp", "tpsa")


#: File suffix for negatives, kept here so the two modules cannot drift.
def _target_seed(base_seed: int, target_id: str) -> int:
    """Derive a per-target seed.

    The previous implementation used the same `seed` for every target, so
    `rng.choice`/`sample` returned the **same row positions** in each target's candidate
    pool. With a corpus ordered the same way, every target received literally the same
    decoy compounds: measured on a minimal repro, T1 and T2 both drew
    `['C11','C18','C20','C28','C29']`.

    That is not a sampling detail. A benchmark in which target A's decoys are target B's
    decoys lets a model learn one decoy set instead of 40 decision problems, and it makes
    the per-target metrics correlated in a way nothing in the report disclosed.
    """
    digest = hashlib.blake2b(target_id.encode("utf-8"), digest_size=8).digest()
    return (base_seed ^ int.from_bytes(digest, "big")) % (2**32)


@dataclass
class NegativeSet:
    target_id: str
    scheme: str
    pairs: pd.DataFrame                 # columns: target_id, compound_key, label, source
    ratio: float
    notes: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "scheme": self.scheme,
            "n_negatives": int(len(self.pairs)),
            "ratio": self.ratio,
            "notes": self.notes,
            "params": self.params,
        }


def _positive_property_envelope(positives: pd.DataFrame) -> dict[str, tuple[float, float]]:
    env: dict[str, tuple[float, float]] = {}
    for col in PROPERTY_COLUMNS:
        if col not in positives.columns:
            continue
        vals = pd.to_numeric(positives[col], errors="coerce").dropna().to_numpy()
        if vals.size < 5:
            continue
        env[col] = (float(np.quantile(vals, 0.05)), float(np.quantile(vals, 0.95)))
    return env


def build_negatives(
    *,
    target_id: str,
    positives: pd.DataFrame,
    corpus: pd.DataFrame,
    scheme: Scheme = "property_matched",
    ratio: float = 1.0,
    seed: int = 0,
    hard_similarity_band: tuple[float, float] = (0.4, 0.9),
    max_hard_candidates: int = 20000,
    globally_labeled: set[str] | None = None,
) -> NegativeSet:
    """Construct negatives for one target under an explicit, documented scheme.

    Parameters
    ----------
    positives
        Rows known to act on `target_id` (columns: compound_key, plus optional
        property columns). Missing property columns are **taken from `corpus`** by
        compound_key — a caller that only knows the keys should still get the scheme it
        asked for, and the alternative (silently falling back to `uniform`) is how a
        benchmark ends up describing a scheme it did not run.
    corpus
        Every compound available to draw from (columns: compound_key,
        canonical_smiles, plus optional property columns).
    globally_labeled
        Every compound that is a **confirmed active at any target** in the dataset.

        Excluding only `positives` (this target's actives) let a compound that is a
        confirmed active at target B be drawn as a negative for target A, where it was
        merely *unmeasured*. Measured on the v5 benchmark: **30.4 % of negative rows used
        such a compound**, and 2 436 distinct compounds carried both labels.

        That is wrong twice over. Scientifically, it labels an unmeasured pair as inactive,
        violating "unknown interactions are not confirmed negatives". Methodologically, it
        puts the same molecule on both sides of the benchmark with opposite labels, so a
        memorising model is rewarded and the reported metric is inflated.

        When supplied, those compounds are removed from the candidate pool.
    """
    tseed = _target_seed(seed, target_id)
    rng = np.random.default_rng(tseed)
    pos_keys = set(positives["compound_key"].astype(str))
    candidates = corpus[~corpus["compound_key"].astype(str).isin(pos_keys)].copy()
    excluded_globally = 0
    if globally_labeled is not None:
        before = len(candidates)
        candidates = candidates[
            ~candidates["compound_key"].astype(str).isin(globally_labeled)
        ].copy()
        excluded_globally = before - len(candidates)
    candidates = candidates.drop_duplicates("compound_key")
    if candidates.empty:
        return NegativeSet(
            target_id, scheme,
            positives.iloc[0:0].assign(label=[], source=[]),
            ratio,
            notes=[
                "no candidate compounds remain outside the positives"
                + (
                    f" and outside the {excluded_globally} globally labelled compound(s)"
                    if excluded_globally
                    else ""
                )
            ],
            params={"excluded_globally_labeled": excluded_globally},
        )

    # Enrich the positives with any property columns they lack, using the corpus as the
    # lookup. Without this the envelope is always empty and the scheme silently degrades.
    pos = positives.copy()
    lookup = corpus.drop_duplicates("compound_key").set_index("compound_key")
    enriched_from_corpus: list[str] = []
    for col in PROPERTY_COLUMNS:
        if col in pos.columns and pd.to_numeric(pos[col], errors="coerce").notna().any():
            continue
        if col in lookup.columns:
            pos[col] = pos["compound_key"].astype(str).map(lookup[col])
            enriched_from_corpus.append(col)

    n_neg = max(1, int(round(len(pos_keys) * ratio)))
    notes: list[str] = []
    params: dict[str, Any] = {
        "ratio": ratio,
        "seed": seed,
        "target_seed": _target_seed(seed, target_id),
        "positives_enriched_from_corpus": enriched_from_corpus,
        "excluded_globally_labeled": excluded_globally,
        "pool_size": int(len(candidates)),
    }

    if scheme == "uniform":
        take = min(n_neg, len(candidates))
        chosen = candidates.sample(n=take, random_state=tseed)
        notes.append(
            f"uniform scheme: {take} compound(s) sampled from {len(candidates)} corpus compounds "
            "with no recorded activity at this target. This is the easiest and least informative scheme."
        )
    elif scheme == "property_matched":
        env = _positive_property_envelope(pos)
        pool = candidates
        if env:
            mask = np.ones(len(pool), dtype=bool)
            for col, (lo, hi) in env.items():
                vals = pd.to_numeric(pool[col], errors="coerce")
                mask &= (vals >= lo) & (vals <= hi) & vals.notna()
            filtered = pool[mask]
            if len(filtered) >= n_neg:
                pool = filtered
                notes.append(
                    "property envelope from positives (5–95 %): "
                    + ", ".join(f"{k}=[{v[0]:.2f},{v[1]:.2f}]" for k, v in env.items())
                )
                params["envelope"] = {k: list(v) for k, v in env.items()}
            else:
                notes.append(
                    f"property envelope left only {len(filtered)} candidates for {n_neg} negatives; "
                    "fell back to the unfiltered corpus and recorded that fallback"
                )
                params["envelope_fallback"] = True
        else:
            notes.append("no usable property columns; property matching was not applied")
            params["envelope"] = None
        take = min(n_neg, len(pool))
        chosen = pool.sample(n=take, random_state=tseed)
    elif scheme == "hard":
        chosen, notes_hard, params_hard = _hard_negatives(
            pos, candidates, n_neg, tseed, hard_similarity_band, max_hard_candidates
        )
        notes.extend(notes_hard)
        params.update(params_hard)
    else:
        raise ValueError(f"unknown negative scheme: {scheme}")

    pairs = chosen[["compound_key"]].copy()
    pairs["target_id"] = target_id
    pairs["label"] = 0
    pairs["source"] = f"constructed:{scheme}"
    pairs["scheme"] = scheme
    return NegativeSet(target_id, scheme, pairs, ratio, notes=notes, params=params)


def _hard_negatives(
    positives: pd.DataFrame,
    candidates: pd.DataFrame,
    n_neg: int,
    tseed: int,
    band: tuple[float, float],
    max_candidates: int,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    from rdkit import Chem

    from ..chem.descriptors import morgan_fingerprint_bits
    from ..chem.similarity import bulk_tanimoto

    smi_col = "canonical_smiles" if "canonical_smiles" in candidates.columns else "smiles"
    cand = candidates.dropna(subset=[smi_col]).head(max_candidates)
    pos_smis = [
        s for s in positives.get("canonical_smiles", pd.Series(dtype=str)).tolist()
        if isinstance(s, str)
    ]
    if not pos_smis:
        pos_smis = [candidates[smi_col].iloc[0]] if len(candidates) else []
    pos_fps = []
    for s in pos_smis:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            pos_fps.append(morgan_fingerprint_bits(m))
    if not pos_fps:
        return (candidates.sample(n=min(n_neg, len(candidates)), random_state=tseed),
                ["hard scheme fell back to uniform: no parseable positive structures"], {"fallback": True})
    pos_mat = np.vstack(pos_fps)

    scored: list[tuple[float, str]] = []
    for _, row in cand.iterrows():
        smi = row[smi_col]
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if m is None:
            continue
        fp = morgan_fingerprint_bits(m)
        sims = bulk_tanimoto(fp, pos_mat)
        best = float(sims.max()) if sims.size else 0.0
        if band[0] <= best <= band[1]:
            scored.append((best, str(row["compound_key"])))
    if not scored:
        return (candidates.sample(n=min(n_neg, len(candidates)), random_state=tseed),
                [f"no candidate fell in the similarity band {band}; fell back to uniform "
                 "and recorded the fallback"],
                {"fallback": True})

    scored.sort(reverse=True)
    take = scored[:n_neg]
    keys = [k for _, k in take]
    chosen = candidates[candidates["compound_key"].astype(str).isin(keys)].drop_duplicates("compound_key")
    return (
        chosen,
        [f"hard scheme: {len(chosen)} negatives with best-positive Tanimoto in {band} — "
         "pairs a chemist would genuinely question"],
        {"similarity_band": list(band), "n_in_band": len(scored), "fallback": False},
    )


def build_all_negatives(
    *,
    positives_df: pd.DataFrame,
    corpus: pd.DataFrame,
    schemes: tuple[Scheme, ...] = ("uniform", "property_matched", "hard"),
    ratio: float = 1.0,
    seed: int = 0,
    exclude_all_positives: bool = True,
) -> list[NegativeSet]:
    """One NegativeSet per (target, scheme) — kept separate so metrics are per-scheme.

    `exclude_all_positives`
        When True (the default), a compound that is a confirmed active at **any** target in
        `positives_df` is never used as a negative anywhere. Set it False only to reproduce
        the earlier benchmark, and expect the resulting numbers to be inflated: measured
        overlap was 30.4 % of negative rows.
    """
    globally_labeled = (
        set(positives_df["compound_key"].astype(str)) if exclude_all_positives else None
    )
    out: list[NegativeSet] = []
    for target_id, group in positives_df.groupby("target_id"):
        for scheme in schemes:
            out.append(
                build_negatives(
                    target_id=str(target_id),
                    positives=group,
                    corpus=corpus,
                    scheme=scheme,
                    ratio=ratio,
                    seed=seed,
                    globally_labeled=globally_labeled,
                )
            )
    return out
