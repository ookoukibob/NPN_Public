"""Phase 3.7 review revision — AD evaluation with correct statistical units.

WHAT THIS FIXES, AND WHY EACH FIX CHANGES A NUMBER

1. STATISTICAL UNIT. The original report computed every metric over ASSAY ROWS while calling them molecules.
   A structure with nine assay rows weighed nine times. v1's numbers are retained verbatim as a historical
   comparison; v2 reports structure-level figures alongside them, with each InChIKey weighted once:
       MAE_structure = (1/N_struct) * sum_i ( (1/n_i) * sum_j |y_ij - yhat_ij| )
   Note this is NOT mean-pKi-then-error: averaging pKi first would hide disagreement between assays of the
   same structure.

2. BOOTSTRAP. v1 resampled in-domain and out-of-domain rows independently, destroying both the repeated-assay
   grouping and any scaffold correlation. v2 resamples CLUSTERS from the whole test set: one InChIKey per
   structure-disjoint cluster, one Murcko scaffold per scaffold-disjoint cluster, with InChIKey fallback for
   structures lacking a scaffold. In/out membership travels with the cluster.

3. TOP-K. v1 computed top3/top5 similarity but never used them for anything; only max_sim drove the analysis.
   v2 gives each metric its OWN training-only LOO distribution and its OWN q05 threshold, and reports the
   full comparison.

4. SERVING ESTIMATOR. v1 refit the estimator inside the evaluation. v2 loads the persisted artifact for the
   serving split and uses the refit only as a reproducibility check.

Everything here is deterministic given SEED.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
sys.path.insert(0, str(ROOT / "scripts"))

from np_core.bench.metrics import regression_metrics  # noqa: E402
from np_core.bench.splits import compute_scaffolds  # noqa: E402
from np_core.models.uncertainty import conformal_interval  # noqa: E402

from train_drd2_affinity_regressor import (  # noqa: E402
    N_BITS,
    SEED,
    featurize,
    fit_model,
    load_dataset,
    split_by,
    split_by_structure,
)

OUT = ROOT / "data" / "experiments" / "phase-03.7" / "applicability_domain"
ARTIFACT = ROOT / "data" / "models" / "drd2_ki_regressor.joblib"

#: The three similarity metrics, each with its own LOO distribution and threshold.
METRICS = ("max_sim", "top3_mean", "top5_mean")
K_FOR_METRIC = {"max_sim": 1, "top3_mean": 3, "top5_mean": 5}

#: Operating quantile. Fixed before any test label is read; the same quantile for all three metrics because
#: the rule is "5% of TRAINING structures are less similar than this to their nearest training neighbours",
#: which is a statement about training density, not a tuned knob.
OPERATING_Q = 0.05
SENSITIVITY_QS = (0.01, 0.05, 0.10)

N_BOOT = 2000


# --------------------------------------------------------------------------- fingerprints
def fp_matrix(smiles: list[str]) -> tuple[np.ndarray, list[int]]:
    """ECFP4 only — the model's own generator, no descriptors."""
    from rdkit import Chem

    from np_core.chem.descriptors import fingerprint_matrix

    mols, keep = [], []
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            mols.append(m)
            keep.append(i)
    if not mols:
        return np.zeros((0, N_BITS), dtype=np.uint8), []
    return fingerprint_matrix(mols, "ecfp4"), keep


def tanimoto_block(query: np.ndarray, ref: np.ndarray) -> np.ndarray:
    q = query.astype(np.float32)
    r = ref.astype(np.float32)
    inter = q @ r.T
    union = q.sum(axis=1, keepdims=True) + r.sum(axis=1)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def topk_scores(sim: np.ndarray, k: int, *, exclude_self: bool = False) -> np.ndarray:
    """Mean of the top-k similarities per query row. k=1 is the maximum itself.

    Two distinct semantics, kept apart on purpose:

      exclude_self=False  query-to-reference. Every column is a real reference, so k_eff = min(k, N).
      exclude_self=True   leave-one-out. Column i is query i itself and holds the -1 placeholder, so only
                          N-1 of the columns are usable and k_eff = min(k, N-1).

    Mixing them was a real defect: with N=2 and k=5 the LOO branch averaged the -1 placeholder into the score,
    and with N=1 it returned -1 as if that were a similarity.
    """
    n_cols = sim.shape[1]
    usable = n_cols - 1 if exclude_self else n_cols
    if usable < 1:
        # No real neighbour exists. Returning anything numeric here would be a fabrication.
        return np.full(sim.shape[0], np.nan)
    kk = min(k, usable)
    part = np.partition(sim, -kk, axis=1)[:, -kk:]

    if exclude_self:
        # Detect the mistake that actually matters: a caller asking for leave-one-out without clearing the
        # diagonal. A molecule has similarity 1.0 to itself, so an uncleared diagonal shows a 1.0 where the
        # self entry should be. The previous guard tested for a negative placeholder, which can never appear
        # in the selection (it is the smallest value and k_eff = N-1 excludes it by construction) — a check
        # that could not fire.
        diag = np.diag(sim)
        if np.any(diag >= 1.0 - 1e-9):
            raise ValueError(
                "exclude_self=True but row(s) still contain self-similarity 1.0 on the diagonal; the "
                "caller must clear it before selecting top-k neighbours")

    return part.mean(axis=1)


def loo_scores(ref_fp: np.ndarray, k: int) -> np.ndarray:
    """Training-only leave-one-out score for one metric, self excluded.

    The self-similarity is replaced by a -1 placeholder so that `_topk` below can select only the k largest
    REAL neighbours without dropping rows and breaking index alignment. `exclude_self=True` makes the
    selection use min(k, N-1) usable columns.

    N=0 and N=1 return NaN: with no other molecule there is no nearest-neighbour similarity to report, and a
    fabricated number would silently feed the threshold computation.
    """
    n = ref_fp.shape[0]
    if n < 2:
        return np.full(n, np.nan)

    sim = tanimoto_block(ref_fp, ref_fp)
    np.fill_diagonal(sim, -1.0)
    return topk_scores(sim, k, exclude_self=True)


# --------------------------------------------------------------------------- clustering
def build_clusters(df: pd.DataFrame, kind: str) -> tuple[np.ndarray, dict]:
    """Cluster label per row, plus a summary of how many rows needed a fallback.

    `kind='inchikey'`   : one cluster per structure (the structure-disjoint primary unit)
    `kind='scaffold'`   : one cluster per Murcko scaffold (the scaffold-disjoint primary unit).
                          Structures with an empty/unresolvable scaffold fall back to their InChIKey, one
                          cluster each — NOT all lumped into a single bucket, which would create an
                          artificially huge cluster spanning unrelated chemistry.

    The scaffold-disjoint split holds out whole scaffolds, so its clusters are coherent by construction:
    no scaffold straddles the train/test boundary.
    """
    if kind == "inchikey":
        labels = df["inchikey"].astype(str).to_numpy()
        return labels, {"kind": "inchikey", "n_fallback": 0, "fallback_rule": "none (all rows keyed by structure)"}

    scaffold = df["scaffold"].astype(str)
    empty = scaffold.str.strip().isin(("", "nan", "None"))
    labels = np.where(empty,
                      "IK:" + df["inchikey"].astype(str),
                      "SC:" + scaffold)
    return labels, {
        "kind": "scaffold",
        "n_fallback": int(empty.sum()),
        "fallback_rule": "structures with an empty Murcko scaffold are keyed by InChIKey, one cluster each",
        "n_rows": int(len(df)),
        "fallback_fraction": float(empty.mean()),
    }


# --------------------------------------------------------------------------- bootstrap

#: Acceptance rate at which the three metrics are compared descriptively. Fixed a priori.
DESCRIPTIVE_ACCEPTANCE = 0.85


def descriptive_matched_acceptance(
    scores: np.ndarray, inside_ref: np.ndarray, y: np.ndarray, pred: np.ndarray,
    keys: np.ndarray, half: float | None, target_acceptance: float = DESCRIPTIVE_ACCEPTANCE
) -> dict:
    """Compare metrics at a FIXED acceptance rate, using a cutoff read off the score distribution.

    NOT an operating threshold. The q05 quantile of the training LOO distribution is the operating point,
    because it is a statement about training density and is fixed before any test label is seen. This cutoff
    is a quantile of the TEST SCORES, chosen so that exactly `target_acceptance` of molecules fall above it,
    and it exists only to put three metrics on a common rejection budget for a descriptive comparison of
    ranking ability.

    The cutoff is computed from scores alone. Errors are used afterwards, to describe the strata the cutoff
    produces — never to choose it.
    """
    cutoff = float(np.quantile(scores, 1.0 - target_acceptance))
    inside = scores >= cutoff
    err = np.abs(y - pred)
    rej = ~inside

    row_in = regression_metrics(y[inside], pred[inside]) if int(inside.sum()) >= 2 else {}
    row_out = regression_metrics(y[rej], pred[rej]) if int(rej.sum()) >= 2 else {}

    per_struct = pd.DataFrame({"k": keys, "e": err, "in": inside}).groupby("k").agg(
        e=("e", "mean"), in_d=("in", "first"))

    n_rej = int(rej.sum())
    bad = err > 1.0
    caught = int((bad & rej).sum())

    out = {
        "descriptive_not_operating": True,
        "target_acceptance": target_acceptance,
        "cutoff_from": "quantile of this metric's TEST score distribution",
        "cutoff": cutoff,
        "actual_acceptance_row": float(inside.mean()),
        "actual_rejection_row": float(rej.mean()),
        "actual_acceptance_structure": float(per_struct["in_d"].mean()),
        "note": ("discrete score values can make the achieved rate differ slightly from the target; the "
                 "actual figure is reported rather than claiming an exact match"),
        "row_level": {
            "in_mae": row_in.get("mae"), "out_mae": row_out.get("mae"),
            "gap": (row_out.get("mae") - row_in.get("mae")
                    if row_in.get("mae") is not None and row_out.get("mae") is not None else None),
        },
        "structure_level": {
            "in_mae": float(per_struct.loc[per_struct["in_d"], "e"].mean()) if per_struct["in_d"].any() else None,
            "out_mae": (float(per_struct.loc[~per_struct["in_d"], "e"].mean())
                        if (~per_struct["in_d"]).any() else None),
        },
        "detector_row": {
            "n_bad": int(bad.sum()), "caught": caught,
            "recall": (caught / int(bad.sum())) if bad.sum() else None,
            "precision": (caught / n_rej) if n_rej else None,
            "good_refused_per_bad_caught": ((n_rej - caught) / caught) if caught else None,
        },
    }
    out["structure_level"]["gap"] = (
        out["structure_level"]["out_mae"] - out["structure_level"]["in_mae"]
        if out["structure_level"]["in_mae"] is not None
        and out["structure_level"]["out_mae"] is not None else None)
    return out


def draw_cluster_indices(
    clusters: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """One bootstrap replicate: row indices obtained by resampling whole clusters.

    Extracted so the grouping property can be tested directly. Returns the concatenated row indices of every
    drawn cluster, in draw order — a cluster drawn twice contributes its rows twice.

    Nothing here looks at labels or errors; it only knows which rows belong together.
    """
    uniq = np.unique(clusters)
    idx_by_cluster = {c: np.flatnonzero(clusters == c) for c in uniq}
    drawn = rng.choice(uniq, uniq.size, replace=True)
    return np.concatenate([idx_by_cluster[c] for c in drawn])


def cluster_bootstrap_gap(
    clusters: np.ndarray,
    in_domain: np.ndarray,
    err: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Cluster-aware 95% CI for MAE(out-of-domain) - MAE(in-domain).

    Resamples CLUSTERS with replacement from the whole test set, carrying every row of a drawn cluster and
    each row's own in/out label. Unlike v1 — which drew the two error arrays independently and so discarded
    both repeated-assay grouping and scaffold correlation — a replicate here keeps within-cluster agreement.

    Replicates that cannot populate both strata are counted as invalid, not silently used.
    """
    rng = np.random.default_rng(seed)

    gaps = []
    invalid = 0
    for _ in range(n_boot):
        rows = draw_cluster_indices(clusters, rng)
        m_in = in_domain[rows]
        e = err[rows]
        a, b = e[m_in], e[~m_in]
        if a.size < 2 or b.size < 2:
            invalid += 1
            continue
        gaps.append(b.mean() - a.mean())

    gaps = np.asarray(gaps, dtype=float)
    if gaps.size < 0.5 * n_boot:
        return {
            "cluster_kind": clusters.dtype if False else None,
            "n_boot": n_boot, "seed": seed,
            "n_valid": int(gaps.size), "n_invalid": invalid,
            "note": ("fewer than half the replicates populated both strata; the interval is not reliable "
                     "and must not be quoted as if it were"),
            "reliable": False,
        }

    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return {
        "n_boot": n_boot, "seed": seed,
        "n_valid": int(gaps.size), "n_invalid": int(invalid),
        "median_gap": float(np.median(gaps)),
        "ci95_low": float(lo), "ci95_high": float(hi),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "reliable": True,
    }


# --------------------------------------------------------------------------- units
def row_level(y: np.ndarray, pred: np.ndarray, mask: np.ndarray, half: float | None) -> dict:
    """Assay-row statistics: every observation counts, so a multi-assay structure weighs more."""
    err = np.abs(y - pred)
    n = int(mask.sum())
    if n < 2:
        return {"n_rows": n, "note": "too few rows"}
    m = regression_metrics(y[mask], pred[mask])
    out = {"n_rows": n, **{k: m.get(k) for k in ("mae", "rmse", "r2", "spearman")}}
    if half is not None:
        out["interval_coverage_90"] = float((err[mask] <= half).mean())
        out["interval_half_width_pKi"] = float(half)
        out["interval_full_width_pKi"] = float(2 * half)
    return out


def structure_level(y: np.ndarray, pred: np.ndarray, keys: np.ndarray, mask: np.ndarray,
                    half: float | None) -> dict:
    """Structure statistics: each InChIKey weighted once, whatever its assay count.

    The per-structure error is the mean absolute error over THAT structure's observations — not the error of
    a mean pKi, which would hide inter-assay disagreement.
    """
    err = np.abs(y - pred)
    sel = mask
    if int(sel.sum()) == 0:
        return {"n_structures": 0, "note": "no structures in this stratum"}

    frames = pd.DataFrame({"k": keys[sel], "err": err[sel]})
    per = frames.groupby("k")["err"].mean()

    out = {"n_structures": int(per.size), "n_rows": int(sel.sum())}
    if per.size < 2:
        out["note"] = "a single structure; MAE is that structure's own mean error, no dispersion possible"
        out["mae"] = float(per.iloc[0])
    else:
        out["mae"] = float(per.mean())
        out["median"] = float(per.median())
        out["p90"] = float(np.quantile(per, 0.90))
        # Structure-level Spearman/R2 need one prediction per structure; use each structure's mean.
        mean_y = pd.DataFrame({"k": keys[sel], "y": y[sel], "p": pred[sel]}).groupby("k").mean()
        m = regression_metrics(mean_y["y"].to_numpy(), mean_y["p"].to_numpy())
        out["r2_on_structure_means"] = m.get("r2")
        out["spearman_on_structure_means"] = m.get("spearman")
        out["metric_note"] = ("R2/Spearman use one mean pKi per structure, so they measure structure-level "
                              "agreement; the MAE above is the mean of per-structure MAEs, not the error of "
                              "those means")
    if half is not None:
        cov = pd.DataFrame({"k": keys[sel], "c": (err[sel] <= half)}).groupby("k")["c"].mean()
        out["mean_structure_coverage_90"] = float(cov.mean())
        out["n_structures_all_covered"] = int((cov == 1.0).sum())
        out["n_structures_none_covered"] = int((cov == 0.0).sum())
    return out


def detector(err: np.ndarray, rejected: np.ndarray, *, unit_keys: np.ndarray | None = None,
             level: str = "row") -> dict:
    """Precision/recall for flagging LARGE errors.

    level='row'  : an error observation is 'bad' at |err| > 1.0 pKi or in the top decile.
    level='structure' : a structure is 'bad' when its OWN MEAN absolute error exceeds 1.0 pKi. Denominators
                        are structures, never rows; the two must not be compared.
    """
    if level == "structure":
        if unit_keys is None:
            raise ValueError("structure-level detector needs unit_keys")
        frames = pd.DataFrame({"k": unit_keys, "e": err, "r": rejected})
        agg = frames.groupby("k").agg(err=("e", "mean"), rejected=("r", "first"))
        e, rej = agg["err"].to_numpy(), agg["rejected"].to_numpy()
        metric_name, threshold_basis = "structure_mean_error_gt_1_logunit", "per-structure mean"
        bad = e > 1.0
    else:
        e, rej = err, rejected
        metric_name, threshold_basis = "row_error_gt_1_logunit", "per-observation"
        bad = e > 1.0

    n_rej = int(rej.sum())
    caught = int((bad & rej).sum())
    n_bad = int(bad.sum())
    out = {
        "level": level, "definition": metric_name, "threshold_basis": threshold_basis,
        "n_units": int(e.size), "n_bad": n_bad, "n_rejected": n_rej, "n_caught": caught,
        "recall": (caught / n_bad) if n_bad else None,
        "precision": (caught / n_rej) if n_rej else None,
        "good_refused_per_bad_caught": ((n_rej - caught) / caught) if caught else None,
    }
    # Top-decile variant, same unit.
    q90 = np.quantile(e, 0.90)
    bad_dec = e >= q90
    caught_dec = int((bad_dec & rej).sum())
    out["top_decile"] = {
        "n_bad": int(bad_dec.sum()), "caught": caught_dec,
        "recall": (caught_dec / int(bad_dec.sum())) if bad_dec.sum() else None,
        "precision": (caught_dec / n_rej) if n_rej else None,
        "good_refused_per_bad_caught": (((n_rej - caught_dec) / caught_dec) if caught_dec else None),
    }
    return out


# --------------------------------------------------------------------------- one split
def evaluate_split(name: str, train: pd.DataFrame, cal: pd.DataFrame, test: pd.DataFrame,
                   y: np.ndarray, pred: np.ndarray, half: float | None,
                   primary_cluster: str, estimator_source: str) -> dict:
    ref = train.drop_duplicates(subset="inchikey")[["inchikey", "canonical_smiles", "scaffold"]].copy()
    ref_fp, keep_ref = fp_matrix(ref["canonical_smiles"].tolist())
    ref = ref.iloc[keep_ref].reset_index(drop=True)

    test_fp, keep_te = fp_matrix(test["canonical_smiles"].tolist())
    t = test.iloc[keep_te].reset_index(drop=True)
    y_u, pred_u = y[keep_te], pred[keep_te]
    err = np.abs(y_u - pred_u)
    keys = t["inchikey"].astype(str).to_numpy()
    scaffolds = t["scaffold"].astype(str).to_numpy()

    sim = tanimoto_block(test_fp, ref_fp)
    scores = {m: topk_scores(sim, K_FOR_METRIC[m]) for m in METRICS}

    # ---- per-metric thresholds from that metric's OWN training LOO distribution ----
    metric_results = {}
    for m in METRICS:
        loo = loo_scores(ref_fp, K_FOR_METRIC[m])
        thresholds = {f"q{int(q * 100):02d}": float(np.quantile(loo, q)) for q in SENSITIVITY_QS}
        thr_key = f"q{int(OPERATING_Q * 100):02d}"
        thr = thresholds[thr_key]
        inside = scores[m] >= thr
        rejected = ~inside

        cluster_labels, cluster_info = build_clusters(t, primary_cluster)
        gap_ci_rows = cluster_bootstrap_gap(cluster_labels, inside, err)

        # Structure-level gap CI uses structure-level errors with the same cluster resampling.
        per_struct = pd.DataFrame({"k": keys, "e": err, "in": inside}).groupby("k").agg(
            e=("e", "mean"), in_d=("in", "first"))
        sc_labels = pd.Series(cluster_labels).groupby(pd.Series(keys)).first().to_numpy()
        gap_ci_struct = cluster_bootstrap_gap(
            sc_labels, per_struct["in_d"].to_numpy(), per_struct["e"].to_numpy())

        metric_results[m] = {
            "loo_distribution": {
                "min": float(loo.min()), "q01": float(np.quantile(loo, 0.01)),
                "q05": float(np.quantile(loo, 0.05)), "median": float(np.median(loo)),
                "max": float(loo.max()),
            },
            "thresholds": thresholds,
            "operating": {"key": thr_key, "value": thr,
                          "rule": "fixed from this metric's training-only LOO before any test label"},
            "row_level": {
                "acceptance_rate": float(inside.mean()),
                "rejection_rate": float(rejected.mean()),
                "all": row_level(y_u, pred_u, np.ones(len(y_u), bool), half),
                "in_domain": row_level(y_u, pred_u, inside, half),
                "out_domain": row_level(y_u, pred_u, rejected, half),
            },
            "structure_level": {
                "acceptance_rate": float(
                    pd.DataFrame({"k": keys, "in": inside}).groupby("k")["in"].first().mean()),
                "all": structure_level(y_u, pred_u, keys, np.ones(len(y_u), bool), half),
                "in_domain": structure_level(y_u, pred_u, keys, inside, half),
                "out_domain": structure_level(y_u, pred_u, keys, rejected, half),
            },
            "detector_row": detector(err, rejected, level="row"),
            "detector_structure": detector(err, rejected, unit_keys=keys, level="structure"),
            "cluster_bootstrap_row_gap": {**gap_ci_rows, "cluster": cluster_info},
            "cluster_bootstrap_structure_gap": gap_ci_struct,
            "descriptive_matched_acceptance": descriptive_matched_acceptance(
                scores[m], inside, y_u, pred_u, keys, half),
            "error_relation": {
                "spearman_score_vs_abs_error": float(
                    __import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(scores[m], err).statistic),
                "r2_abs_error_on_score": float(np.corrcoef(scores[m], err)[0, 1] ** 2),
                "r2_note": ("square of the Pearson correlation between the similarity score and |error|; "
                            "reports shared variance, not a fitted model"),
            },
            "threshold_sweep": [
                {"threshold": float(thr_q), "acceptance_rate": float((scores[m] >= thr_q).mean()),
                 "in_domain_mae": (float(err[scores[m] >= thr_q].mean())
                                   if int((scores[m] >= thr_q).sum()) >= 2 else None),
                 "out_domain_mae": (float(err[scores[m] < thr_q].mean())
                                    if int((scores[m] < thr_q).sum()) >= 2 else None)}
                for thr_q in (0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
            ],
        }

    return {
        "split": name,
        "estimator_source": estimator_source,
        "reference": {
            "source": f"{name} train fold, deduplicated by InChIKey",
            "n_structures": int(len(ref)),
            "n_train_rows_before_dedup": int(len(train)),
            "calibration_and_test_excluded": True,
        },
        "test_population": {
            "n_rows": int(len(y_u)),
            "n_unique_structures": int(len(set(keys))),
            "n_unique_scaffolds": int(len(set(scaffolds))),
            "same_structure_multiple_rows": int((pd.Series(keys).value_counts() > 1).sum()),
        },
        "units": {
            "row_level": "one weight per assay observation",
            "structure_level": "one weight per InChIKey regardless of assay count",
            "warning": ("row-level and structure-level figures must not be compared to each other; they "
                        "answer different questions with different denominators"),
        },
        "primary_cluster": primary_cluster,
        "cluster_definition": build_clusters(t, primary_cluster)[1],
        "metrics": metric_results,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    df["scaffold"] = compute_scaffolds(df)
    print(f"eligible rows {len(df):,}  structures {df['inchikey'].nunique():,}")

    report = {
        "phase": "3.7-review-v2",
        "supersedes_note": ("a new versioned file; ad_evaluation.json (v1) is left untouched so the earlier "
                            "row-level figures remain comparable"),
        "target_id": "TGT_DRD2_HUMAN", "endpoint": "ki", "seed": SEED,
        "snapshot": "chembl-snapshot-20261201T075425Z",
        "fingerprint": f"ecfp4-{N_BITS} radius 2",
        "metrics_compared": list(METRICS),
        "operating_quantile": OPERATING_Q,
        "descriptive_acceptance_target": DESCRIPTIVE_ACCEPTANCE,
        "threshold_policy": (
            "The operating point is the q05 quantile of each metric's TRAINING-only LOO distribution, fixed "
            "before any test label is read. The matched-acceptance comparison additionally reported is "
            "DESCRIPTIVE ONLY: its cutoff is a quantile of that metric's TEST score distribution, chosen to "
            "hold acceptance near a common target so ranking ability can be compared at equal rejection cost. "
            "It is not a deployable threshold."),
        "evaluations": {},
    }

    # ---- structure-disjoint (reference evaluation; NOT the serving artifact) -------------------
    tr_s, ca_s, te_s = split_by_structure(df)
    x_tr, k_tr = featurize(tr_s["canonical_smiles"].tolist())
    y_tr = tr_s["pki"].to_numpy()[k_tr]
    x_ca, k_ca = featurize(ca_s["canonical_smiles"].tolist())
    y_ca = ca_s["pki"].to_numpy()[k_ca]
    x_te, k_te = featurize(te_s["canonical_smiles"].tolist())
    y_te = te_s["pki"].to_numpy()[k_te]

    m_s = fit_model(x_tr, y_tr)
    pred_s = m_s.predict(x_te)
    half_s = conformal_interval(y_ca, m_s.predict(x_ca), 0.0, alpha=0.10).value

    print("evaluating structure-disjoint ...")
    report["evaluations"]["structure_disjoint"] = evaluate_split(
        "structure_disjoint", tr_s, ca_s, te_s.iloc[k_te].reset_index(drop=True),
        y_te, pred_s, half_s, primary_cluster="inchikey",
        estimator_source="refit inside this script; no persisted artifact exists for this split")

    # ---- scaffold-disjoint: the SERVING configuration ------------------------------------------
    sc_tr, sc_ca, sc_te = split_by(df, "scaffold")
    xs_tr, ks_tr = featurize(sc_tr["canonical_smiles"].tolist())
    ys_tr = sc_tr["pki"].to_numpy()[ks_tr]
    xs_ca, ks_ca = featurize(sc_ca["canonical_smiles"].tolist())
    ys_ca = sc_ca["pki"].to_numpy()[ks_ca]
    xs_te, ks_te = featurize(sc_te["canonical_smiles"].tolist())
    ys_te = sc_te["pki"].to_numpy()[ks_te]

    m_sc = fit_model(xs_tr, ys_tr)
    pred_refit = m_sc.predict(xs_te)

    # Serving predictions from the PERSISTED artifact, with the refit as a reproducibility check.
    artifact_sha = None
    serving_check = {}
    if ARTIFACT.exists():
        from np_core.models.affinity import AffinityRegressor

        artifact_sha = hashlib.sha256(ARTIFACT.read_bytes()).hexdigest()
        reg = AffinityRegressor.load(ARTIFACT)
        tm = reg.models["TGT_DRD2_HUMAN"]
        pred_artifact = tm.model.predict(xs_te)
        max_delta = float(np.max(np.abs(pred_artifact - pred_refit)))
        serving_check = {
            "artifact_present": True,
            "artifact_sha256": artifact_sha,
            "artifact_sha256_expected": "cb2128d0d8e21338557446102f292cbc6f790a2bfe324f77d854947486759c65",
            "artifact_sha256_matches_expected": artifact_sha == (
                "cb2128d0d8e21338557446102f292cbc6f790a2bfe324f77d854947486759c65"),
            "serving_split_in_artifact": tm.serving_split,
            "calibration_residuals_count": int(tm.calibration_residuals.size),
            "train_n_in_artifact": tm.train_n,
            "max_abs_delta_artifact_vs_refit": max_delta,
            "identical_predictions": bool(max_delta == 0.0),
            "note": ("predictions computed from the persisted artifact; the refit exists only to show the "
                     "evaluation reproduces it. If the delta is non-zero the two are NOT identical and the "
                     "artifact must be treated as the authority."),
        }
        pred_serve = pred_artifact
        half_serve = tm.half_width()
        source = "persisted artifact (data/models/drd2_ki_regressor.joblib)"
    else:
        serving_check = {"artifact_present": False,
                         "note": "artifact absent; the refit is used and equality with serving is UNVERIFIED"}
        pred_serve = pred_refit
        half_serve = conformal_interval(ys_ca, m_sc.predict(xs_ca), 0.0, alpha=0.10).value
        source = "refit (artifact absent)"

    print("evaluating scaffold-disjoint (serving) ...")
    report["evaluations"]["scaffold_disjoint"] = evaluate_split(
        "scaffold_disjoint", sc_tr, sc_ca, sc_te.iloc[ks_te].reset_index(drop=True),
        ys_te, pred_serve, half_serve, primary_cluster="scaffold", estimator_source=source)
    report["serving_estimator_check"] = serving_check

    path = OUT / "ad_evaluation_review_v2.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten: {path}")
    if artifact_sha:
        print(f"artifact sha256: {artifact_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
