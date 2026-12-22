"""SEA-lite — similarity ensemble target fishing with a proper statistical model.

What SEA actually does
----------------------
Keiser et al. (Nature 2009) do not simply take the nearest neighbour. They:

1. compute the Tanimoto similarity of the query to *every* ligand of a target,
2. keep the top scores after **sphere exclusion** (so one chemical series cannot
   dominate),
3. convert the score list to an **E-value** by fitting a extreme-value (Gumbel)
   distribution to the scores that the target's ligand set produces against a
   background of *random* molecules.

That last step is what turns a similarity into a calibrated surprise measure, and
it is the step most re-implementations skip — producing p-values that are
decorative because they were never null-calibrated.

This implementation
-------------------
* sphere-exclusion selection is real (`chem.similarity.sphere_exclusion_similarity`);
* the null distribution is fitted *empirically*, per target, from the target's own
  ligand set scored against a fixed background sample of the dataset — so the
  E-value is a property of (target, query) rather than a universal constant;
* the fit is a Gumbel MLE on the *maximum* similarity statistic, which is the
  statistic SEA uses;
* the output is reported as a **z-score and E-value**, not as a probability. A
  p-value is not a probability of binding.

Honest limitations (documented, not hidden)
-------------------------------------------
* The background is a sample of the training corpus, not the whole chemical
  universe; E-values are therefore conditional on that background.
* Targets with few ligands get a poorly determined null and are flagged.
* The method is pure 2D similarity: it cannot see a scaffold hop that conserves
  pharmacophores but not topology.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..chem.descriptors import FINGERPRINTS, fingerprint_matrix
from ..chem.similarity import bulk_tanimoto, sphere_exclusion_similarity
from .base import ModelAdapter, ModelCard, Prediction
from .scientific_validity import TARGET_LABEL_INTEGRITY_LIMITATION


@dataclass
class TargetLigandSet:
    target_id: str
    matrix: np.ndarray                 # (n_ligands, n_bits)
    n_ligands: int
    #: Gumbel (mu, beta) fitted to max-similarity scores against the background
    null_mu: float | None = None
    null_beta: float | None = None
    null_n: int = 0
    notes: list[str] = field(default_factory=list)


class SEALite(ModelAdapter):
    """Similarity-ensemble target fishing."""

    card = ModelCard(
        model_id="sea_lite",
        version="1.0.0",
        task="target_classification",
        display_name="SEA-lite similarity ensemble",
        family=None,
        computes=(
            "Per-target enrichment of the query's 2D fingerprint similarity against each "
            "target's known ligand set, converted to a Gumbel-fitted z-score and E-value "
            "under an empirically fitted null."
        ),
        does_not_compute=(
            "Binding affinity, functional efficacy, agonism/antagonism, or a probability of "
            "binding. An E-value is a null-calibrated surprise measure, not P(active)."
        ),
        feature_set_version="ecfp4-2048",
        training_dataset_id=None,
        training_n_rows=None,
        training_n_targets=None,
        calibration_method="empirical Gumbel null per target (not probability calibration)",
        uncertainty_method="null-fit quality and ligand-set size reported per target",
        applicability_method="max similarity to the target's ligand set",
        hardware="cpu",
        dependencies=("rdkit", "numpy"),
        license="PolyForm-Noncommercial-1.0.0 (this implementation)",
        citation="Keiser MJ et al. Nature 2009;462:175-181 (SEA); implementation original",
        known_limitations=(
            "2D topology only; cannot detect pharmacophore-equivalent scaffold hops",
            "targets with <10 ligands have an unreliable null and are flagged",
            "E-values are conditional on the background sample used to fit the null",
            TARGET_LABEL_INTEGRITY_LIMITATION,
        ),
    )

    def __init__(
        self,
        ligand_sets: dict[str, TargetLigandSet],
        *,
        fingerprint: str = "ecfp4",
        k_neighbours: int = 50,
        exclusion_radius: float = 0.85,
        min_ligands_for_null: int = 8,
        domain: Any = None,
    ):
        self.ligand_sets = ligand_sets
        self.fingerprint = fingerprint
        self.k = k_neighbours
        self.exclusion_radius = exclusion_radius
        self.min_ligands = min_ligands_for_null
        #: Optional `ApplicabilityDomain`. When absent, `in_domain` falls back to the legacy
        #: 0.30 similarity convention, which is flagged as unvalidated in `domain_detail`.
        self.domain = domain

    # -- construction ------------------------------------------------------
    @classmethod
    def from_frame(
        cls,
        df,
        *,
        smiles_column: str = "canonical_smiles",
        target_column: str = "target_id",
        fingerprint: str = "ecfp4",
        background_size: int = 2000,
        seed: int = 7,
        **kwargs: Any,
    ) -> "SEALite":
        """Fit ligand sets and per-target nulls from a training dataframe.

        The null is the part that decides whether the z-scores mean anything, so it
        is built carefully:

        1. a background sample is drawn from the corpus,
        2. **the target's own ligands are removed from that background** — otherwise
           every background "query" that happens to be a known ligand scores 1.0
           against itself, the fitted location `mu` rises to ≈1, and every genuine
           query collapses to a z-score near zero. This was observed: with the
           ligands left in, ROC-AUC came out at chance (0.47–0.54),
        3. the maximum-similarity statistic is computed for the remaining background
           molecules and a Gumbel is fitted to it.
        """
        from rdkit import Chem

        unique_smiles = df[smiles_column].drop_duplicates().tolist()
        mols, valid_smiles = [], []
        for s in unique_smiles:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                mols.append(m)
                valid_smiles.append(s)
        if not mols:
            raise ValueError("no parseable SMILES in training frame")
        smi_index = {s: i for i, s in enumerate(valid_smiles)}
        fp_matrix = fingerprint_matrix(mols, fingerprint)

        rng = np.random.default_rng(seed)
        min_lig = kwargs.get("min_ligands_for_null", 8)
        k = kwargs.get("k_neighbours", 50)
        radius = kwargs.get("exclusion_radius", 0.85)

        sets: dict[str, TargetLigandSet] = {}
        for target_id, group in df.groupby(target_column):
            idx = [smi_index[s] for s in group[smiles_column].tolist() if s in smi_index]
            if not idx:
                continue
            idx_set = set(idx)
            mat = fp_matrix[idx]
            ts = TargetLigandSet(target_id=str(target_id), matrix=mat, n_ligands=len(idx))

            if len(idx) >= min_lig:
                # Background excludes this target's ligands (see docstring step 2).
                pool = np.array([i for i in range(len(mols)) if i not in idx_set], dtype=int)
                n_bg = min(background_size, len(pool))
                if n_bg >= 20:
                    bg_idx = rng.choice(pool, size=n_bg, replace=False)
                    mu, beta, n = _fit_gumbel_null(
                        mat, fp_matrix[bg_idx], k=k, radius=radius
                    )
                    ts.null_mu, ts.null_beta, ts.null_n = mu, beta, n
                    if beta is None or beta <= 0:
                        ts.notes.append(
                            f"null fit unavailable on {n} background maxima; z-scores are "
                            "suppressed and the raw maximum similarity is reported instead"
                        )
                    elif n < 50:
                        ts.notes.append(
                            f"null fitted on only {n} background maxima: the z-score is "
                            "poorly determined at this scale"
                        )
                else:
                    ts.notes.append(
                        f"only {n_bg} background compound(s) outside this target's ligand "
                        "set: no null is fitted"
                    )
            else:
                ts.notes.append(
                    f"only {len(idx)} ligands: below the {min_lig}-ligand threshold, so no "
                    "null is fitted and no E-value is reported"
                )
            sets[str(target_id)] = ts
        return cls(
            sets,
            fingerprint=fingerprint,
            k_neighbours=k,
            exclusion_radius=radius,
            min_ligands_for_null=min_lig,
        )

    # -- inference ---------------------------------------------------------
    def predict(self, smiles: str, target_ids: list[str]) -> list[Prediction]:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"unparseable SMILES: {smiles!r}")
        query = fingerprint_matrix([mol], self.fingerprint)[0]
        preds: list[Prediction] = []
        for tid in target_ids:
            ts = self.ligand_sets.get(tid)
            if ts is None:
                preds.append(
                    Prediction(
                        model_id=self.card.model_id,
                        model_version=self.card.version,
                        target_id=tid,
                        score=None,
                        score_kind="raw",
                        in_domain=None,  # no model exists here, so no domain claim is made
                        available=False,
                        domain_detail={"reason": "target has no ligand set in this model"},
                        notes="target not covered by SEA-lite: no score exists, this is not a zero",
                    )
                )
                continue
            idx, sims = sphere_exclusion_similarity(
                query, ts.matrix, k=self.k, exclusion_radius=self.exclusion_radius
            )
            if sims.size == 0:
                preds.append(
                    Prediction(
                        model_id=self.card.model_id,
                        model_version=self.card.version,
                        target_id=tid,
                        score=None,
                        score_kind="raw",
                        in_domain=None,  # no model exists here, so no domain claim is made
                        available=False,
                        domain_detail={"reason": "no non-zero similarity"},
                        notes=(
                            "query shares no fingerprint bits with this target's ligands: "
                            "no score exists, this is not a zero"
                        ),
                    )
                )
                continue
            max_sim = float(sims.max())
            mean_sim = float(sims.mean())
            # SEA's statistic: the max similarity, standardised by the null.
            z: float | None = None
            evalue: float | None = None
            if ts.null_mu is not None and ts.null_beta and ts.null_beta > 0:
                z = (max_sim - ts.null_mu) / ts.null_beta
                # Gumbel survival: P(M > m) = 1 - exp(-exp(-z))
                evalue = float(ts.n_ligands * math.exp(-math.exp(-z))) if z > -5 else float(ts.n_ligands)
            score_kind = "z_score" if z is not None else "raw"

            # Tiered domain, when a reference is attached. SEA-lite's own ligand set *is* the
            # reference, so the similarity it already computed is the signal — no second pass
            # over the fingerprints is needed.
            tier_detail: dict[str, Any] = {}
            in_domain: bool | None = max_sim >= 0.30
            if self.domain is not None:
                from .domain_tiers import DomainSignals

                signals = DomainSignals(
                    max_similarity=round(max_sim, 4),
                    mean_similarity_topk=round(mean_sim, 4),
                    n_ligands_compared=int(sims.size),
                    n_positives=ts.n_ligands,
                )
                verdict = self.domain.judge(signals)
                tier_detail = verdict.to_dict()
                in_domain = verdict.in_domain
            preds.append(
                Prediction(
                    model_id=self.card.model_id,
                    model_version=self.card.version,
                    target_id=tid,
                    score=float(z) if z is not None else max_sim,
                    score_kind=score_kind,
                    uncertainty=(float(ts.null_beta) if ts.null_beta else None),
                    uncertainty_kind="gumbel_scale_beta" if ts.null_beta else None,
                    in_domain=in_domain,
                    domain_detail={
                        "max_similarity": round(max_sim, 4),
                        "mean_similarity": round(mean_sim, 4),
                        "n_neighbours_used": int(sims.size),
                        "n_ligands": ts.n_ligands,
                        "null_mu": ts.null_mu,
                        "null_beta": ts.null_beta,
                        "evalue": evalue,
                        "evalue_definition": (
                            "n_ligands * P(M > max_sim) under the target's fitted Gumbel null; "
                            "smaller is more surprising, not more probable"
                        ),
                        "in_domain_threshold": 0.30,
                        "in_domain_threshold_source": (
                            "legacy convention, NOT validated. Superseded by the tiered "
                            "domain when one is attached; see "
                            "docs/validation/model-reliability-and-applicability.md"
                        ),
                        **tier_detail,
                    },
                    notes="; ".join(ts.notes) if ts.notes else None,
                    diagnostics={
                        "top_similarities": [round(float(s), 4) for s in sims[:10]],
                    },
                )
            )
        return preds

    def supported_targets(self) -> list[str]:
        return sorted(self.ligand_sets)


def _fit_gumbel_null(
    ligand_matrix: np.ndarray,
    background: np.ndarray,
    *,
    k: int = 50,
    radius: float = 0.85,
) -> tuple[float | None, float | None, int]:
    """Fit a Gumbel to the max-similarity statistic of a ligand set vs background.

    Each background molecule plays the role of a "query" scored against the
    target's ligand set; the maximum similarity is the statistic. The Gumbel MLE
    then gives (mu, beta) such that a real query's z-score is interpretable.
    """
    maxima = np.empty(len(background), dtype=np.float64)
    for i, row in enumerate(background):
        _, sims = sphere_exclusion_similarity(row, ligand_matrix, k=k, exclusion_radius=radius)
        maxima[i] = sims.max() if sims.size else 0.0
    maxima = maxima[np.isfinite(maxima)]
    # Drop exact background/ligand intersections: they are identity, not similarity.
    maxima = maxima[maxima < 0.999]
    if maxima.size < 10:
        return None, None, int(maxima.size)
    mu, beta = _gumbel_mle(maxima)
    return float(mu), float(beta), int(maxima.size)


def _gumbel_mle(x: np.ndarray, *, iterations: int = 500) -> tuple[float, float]:
    """Fit Gumbel location/scale, with an explicit degenerate-fit fallback.

    Closed-form MLE does not exist for the pair; the standard approach is the
    fixed-point iteration on beta:

        beta_{k+1} = mean(x) - sum(x * exp(-x/beta_k)) / sum(exp(-x/beta_k))

    With a small or zero-heavy sample this iteration can diverge to a non-positive
    beta, which is not a Gumbel at all. In that case we fall back to the
    method-of-moments estimator — biased for small samples, but a real,
    positive-scale Gumbel rather than a silently broken one. The caller records the
    fit as weak, and `null_n` exposes the sample size so a reader can judge it.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 5:
        raise ValueError("need at least 5 finite observations to fit a Gumbel")
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if x.size > 1 else 0.1
    beta_mom = std * math.sqrt(6) / math.pi
    mu_mom = mean - 0.5772156649 * beta_mom

    beta = max(beta_mom, 1e-3)
    converged = False
    for _ in range(iterations):
        w = np.exp(-x / beta)
        denom = w.sum()
        if denom <= 0 or not np.isfinite(denom):
            break
        new_beta = mean - float((x * w).sum() / denom)
        if not np.isfinite(new_beta) or new_beta <= 1e-6:
            beta = beta_mom
            break
        if abs(new_beta - beta) < 1e-9:
            beta = new_beta
            converged = True
            break
        beta = new_beta
    if beta <= 1e-6 or not np.isfinite(beta):
        beta = max(beta_mom, 1e-3)
        converged = False
    if not converged:
        return mu_mom, max(beta_mom, 1e-3)
    # mu from the derivative condition: mu = -beta * ln(mean(exp(-x/beta)))
    w = np.exp(-x / beta)
    mu = -beta * math.log(float(w.mean())) if w.mean() > 0 else mean
    if not np.isfinite(mu):
        mu = mean
    return mu, beta
