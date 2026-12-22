"""Phase 3.7 — Applicability Domain evaluation for the DRD2 Ki regressor.

DESIGN CONSTRAINTS, STATED BEFORE ANY NUMBER IS COMPUTED

1. The reference set is built from the SERVING TRAIN FOLD ONLY (sc_train), deduplicated by InChIKey.
   Calibration and test structures never enter it. Each split gets its OWN reference set built from its own
   train fold; the two are never mixed.

2. Every threshold is chosen using TRAINING DATA ONLY. Leave-one-out within sc_train gives the distribution of
   each molecule's nearest-neighbour similarity to *other* training molecules, with self-match excluded. A
   candidate threshold is fixed from that distribution BEFORE any test label is read.

3. Test labels are used once, at the end, to report stratified performance. No threshold is tuned on them.

4. Similarity never becomes a probability. The output is a classification ("inside the training
   distribution" / "outside it") with the raw similarity and threshold attached.

WHAT THIS SCRIPT DOES NOT DO
  * no retraining
  * no change to the split
  * no external validation claim
"""
from __future__ import annotations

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

from train_drd2_affinity_regressor import (  # noqa: E402
    N_BITS,
    SEED,
    load_dataset,
    split_by,
    split_by_structure,
)

OUT = ROOT / "data" / "experiments" / "phase-03.7" / "applicability_domain"

#: k values for the density method. Fixed a priori, not tuned: 1 (max similarity), 3 and 5 give a slightly
#: smoothed view of local density without pretending to estimate a full distribution.
K_VALUES = (1, 3, 5)

#: Candidate thresholds, fixed before looking at any test data. Chosen from the expected range of Tanimoto
#: similarity among drug-like molecules (`specific binding` sets typically sit 0.2-0.8); the TRAINING LOO
#: distribution decides which of them is defensible rather than the test result.
CANDIDATE_QUANTILES = (0.01, 0.05, 0.10)


def fp_matrix(smiles: list[str]) -> tuple[np.ndarray, list[int]]:
    """ECFP4 fingerprints only — the same generator the model uses, no descriptors."""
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
    """Tanimoto similarity between every query row and every reference row.

    Binary fingerprints, so the intersection is a dot product and the union is |a| + |b| - a.b.
    Computed as float32 to halve memory on a 7.8k x 7.8k block.
    """
    q = query.astype(np.float32)
    r = ref.astype(np.float32)
    inter = q @ r.T
    q_sum = q.sum(axis=1, keepdims=True)
    r_sum = r.sum(axis=1)[None, :]
    union = q_sum + r_sum - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, inter / union, 0.0)
    return sim


def topk_stats(sim: np.ndarray, ks=K_VALUES) -> dict[str, np.ndarray]:
    """Max similarity and top-k mean per query row, excluding nothing (caller handles self-exclusion)."""
    out = {}
    for k in ks:
        kk = min(k, sim.shape[1])
        part = np.partition(sim, -kk, axis=1)[:, -kk:]
        out[f"top{k}_mean"] = part.mean(axis=1)
        if k == 1:
            out["max_sim"] = part[:, -1]
    return out


def loo_train_similarity(ref_fp: np.ndarray) -> np.ndarray:
    """Nearest-neighbour similarity of each TRAINING molecule to the OTHERS, self excluded.

    This is the only statistic allowed to inform a threshold: it describes how similar training molecules are
    to each other, with no test information in it at all.
    """
    sim = tanimoto_block(ref_fp, ref_fp)
    np.fill_diagonal(sim, -1.0)          # exclude self-match
    return sim.max(axis=1)


def evaluate_split(
    name: str,
    train: pd.DataFrame,
    cal: pd.DataFrame,
    test: pd.DataFrame,
    pred_test: np.ndarray,
    y_test: np.ndarray,
    interval_half: float | None,
) -> dict:
    """One split's AD evaluation. Threshold comes from that split's OWN training fold."""
    # --- reference: serving train fold, deduplicated by InChIKey --------------------------------
    ref = train.drop_duplicates(subset="inchikey")[["inchikey", "canonical_smiles", "scaffold"]].copy()
    ref_fp, keep_ref = fp_matrix(ref["canonical_smiles"].tolist())
    ref = ref.iloc[keep_ref].reset_index(drop=True)

    # --- training-only LOO distribution -------------------------------------------------------
    loo = loo_train_similarity(ref_fp)
    thresholds = {f"q{int(q * 100)}": float(np.quantile(loo, q)) for q in CANDIDATE_QUANTILES}
    #: The operating threshold is the 5th percentile of the training LOO distribution: 5% of TRAINING
    #: molecules are less similar to their nearest training neighbour than this. Fixed here, before test.
    chosen_key = "q5"
    threshold = thresholds[chosen_key]

    # --- apply to test (labels not used to choose anything above) ------------------------------
    test_fp, keep_te = fp_matrix(test["canonical_smiles"].tolist())
    test_used = test.iloc[keep_te].reset_index(drop=True)
    y_used = y_test[keep_te]
    pred_used = pred_test[keep_te]

    sim = tanimoto_block(test_fp, ref_fp)
    stats = topk_stats(sim)

    # Nearest training neighbour's scaffold, for internal inspection only.
    nn_idx = sim.argmax(axis=1)
    nn_scaffold = ref["scaffold"].to_numpy()[nn_idx]
    same_scaffold_as_nn = (test_used["scaffold"].to_numpy() == nn_scaffold)

    in_domain = stats["max_sim"] >= threshold
    out_domain = ~in_domain

    def block(mask: np.ndarray, label: str) -> dict:
        n = int(mask.sum())
        if n < 2:
            return {"label": label, "n": n, "note": "too few rows for stable statistics"}
        m = regression_metrics(y_used[mask], pred_used[mask])
        entry = {"label": label, "n": n, **{k: m.get(k) for k in ("mae", "rmse", "r2", "spearman")}}
        if interval_half is not None:
            lo = pred_used[mask] - interval_half
            hi = pred_used[mask] + interval_half
            entry["interval_coverage_90"] = float(((y_used[mask] >= lo) & (y_used[mask] <= hi)).mean())
            entry["interval_n"] = n
        else:
            entry["interval_coverage_90"] = None
        return entry

    analysis = split_analysis(y_used, pred_used, stats["max_sim"], threshold, interval_half)

    return {
        "split": name,
        "analysis": analysis,
        "reference": {
            "source": f"{name} train fold, deduplicated by InChIKey",
            "n_structures": int(len(ref)),
            "n_train_rows_before_dedup": int(len(train)),
            "excluded_from_reference": "calibration and test structures",
        },
        "threshold_selection": {
            "method": "leave-one-out nearest-neighbour similarity within the training reference set",
            "self_match_excluded": True,
            "candidates": thresholds,
            "operating_threshold_key": chosen_key,
            "operating_threshold": threshold,
            "rule": ("5th percentile of the training LOO distribution: 5% of TRAINING molecules are less "
                     "similar to their nearest training neighbour than this value"),
            "chosen_before_test": True,
        },
        "loo_distribution": {
            "min": float(loo.min()), "q05": float(np.quantile(loo, 0.05)),
            "median": float(np.median(loo)), "max": float(loo.max()),
        },
        "test": {
            "n": int(len(test_used)),
            "acceptance_rate": float(in_domain.mean()),
            "rejection_rate": float(out_domain.mean()),
            "similarity": {
                "max_sim": {"median": float(np.median(stats["max_sim"])),
                            "min": float(stats["max_sim"].min())},
                "top3_mean_median": float(np.median(stats["top3_mean"])),
                "top5_mean_median": float(np.median(stats["top5_mean"])),
            },
            "nearest_neighbour_same_scaffold_rate": float(same_scaffold_as_nn.mean()),
        },
        "performance": {
            "all": block(np.ones(len(y_used), dtype=bool), "all test rows"),
            "in_domain": block(in_domain, "inside training distribution"),
            "out_domain": block(out_domain, "outside training distribution"),
        },
        # Sensitivity to the threshold: does the in/out contrast survive other defensible cut-offs?
        "threshold_sensitivity": {
            key: {
                "threshold": val,
                "acceptance_rate": float((stats["max_sim"] >= val).mean()),
                "in_domain_mae": (regression_metrics(y_used[stats["max_sim"] >= val],
                                                    pred_used[stats["max_sim"] >= val]).get("mae")
                                  if int((stats["max_sim"] >= val).sum()) >= 2 else None),
                "out_domain_mae": (regression_metrics(y_used[stats["max_sim"] < val],
                                                     pred_used[stats["max_sim"] < val]).get("mae")
                                   if int((stats["max_sim"] < val).sum()) >= 2 else None),
            }
            for key, val in thresholds.items()
        },
    }



def bootstrap_gap_ci(in_err: np.ndarray, out_err: np.ndarray, *, n_boot: int = 2000,
                     seed: int = SEED) -> dict:
    """95% bootstrap CI for (out-of-domain MAE - in-domain MAE).

    A 0.20 MAE gap measured on a 283-row tail is not self-evidently real. This says whether it could be
    sampling noise.
    """
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        a = rng.choice(in_err, in_err.size, replace=True)
        b = rng.choice(out_err, out_err.size, replace=True)
        boots[i] = b.mean() - a.mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"observed_gap": float(out_err.mean() - in_err.mean()),
            "ci95_low": float(lo), "ci95_high": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def detector_metrics(err: np.ndarray, rejected: np.ndarray) -> dict:
    """Treat the AD decision as a detector for LARGE errors.

    A gate that rejects 16.5% of molecules is only worth deploying if it catches a useful share of the bad
    predictions. Recall alone is not enough: how many GOOD predictions are refused per bad one caught?
    """
    n_rej = int(rejected.sum())
    out = {"rejected": n_rej}
    for label, bad in (("top_decile_error", err >= np.quantile(err, 0.90)),
                       ("error_gt_1_logunit", err > 1.0)):
        n_bad, caught = int(bad.sum()), int((bad & rejected).sum())
        out[label] = {
            "n_bad": n_bad, "caught": caught,
            "recall": (caught / n_bad) if n_bad else None,
            "precision": (caught / n_rej) if n_rej else None,
            "good_refused_per_bad_caught": ((n_rej - caught) / caught) if caught else None,
        }
    out["kept_error_median"] = float(np.median(err[~rejected]))
    out["rejected_error_median"] = float(np.median(err[rejected])) if n_rej else None
    return out


def threshold_sweep(sim: np.ndarray, y: np.ndarray, pred: np.ndarray,
                    grid=(0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)) -> list[dict]:
    """How the in/out contrast moves as the cut-off moves.

    If the gap only appears in a narrow window, the conclusion is a property of the chosen threshold rather
    than of the method.
    """
    err = np.abs(y - pred)
    rows = []
    for thr in grid:
        inside = sim >= thr
        n_in, n_out = int(inside.sum()), int((~inside).sum())
        if n_in < 5 or n_out < 5:
            rows.append({"threshold": float(thr), "acceptance_rate": float(inside.mean()),
                         "note": "one side has fewer than 5 rows"})
            continue
        rows.append({
            "threshold": float(thr),
            "acceptance_rate": float(inside.mean()),
            "in_domain_mae": float(err[inside].mean()),
            "out_domain_mae": float(err[~inside].mean()),
            "gap": float(err[~inside].mean() - err[inside].mean()),
        })
    return rows


def split_analysis(y: np.ndarray, pred: np.ndarray, sim: np.ndarray, threshold: float,
                   half_width: float | None) -> dict:
    """Everything the report needs for one split, computed from one prepared set of arrays."""
    err = np.abs(y - pred)
    inside = sim >= threshold
    out = {
        "threshold_sweep": threshold_sweep(sim, y, pred),
        "detector": detector_metrics(err, ~inside),
    }
    if int((~inside).sum()) >= 5 and int(inside.sum()) >= 5:
        out["gap_ci"] = bootstrap_gap_ci(err[inside], err[~inside])
    else:
        out["gap_ci"] = {"note": "one stratum has fewer than 5 rows; no CI computed"}

    if half_width is not None:
        covered = err <= half_width
        out["interval_comparison"] = {
            "half_width": float(half_width),
            "note": ("the conformal interval is a CONSTANT width for every molecule, so at serving time it "
                     "carries no per-molecule discrimination; covered/not-covered is only knowable after "
                     "the truth is seen. Reported for context, not as a rival gate."),
            "covered_n": int(covered.sum()),
            "covered_mae": float(err[covered].mean()) if covered.sum() else None,
            "uncovered_n": int((~covered).sum()),
            "uncovered_mae": float(err[~covered].mean()) if (~covered).sum() else None,
            "share_of_rejected_that_would_be_covered": (
                float(covered[~inside].mean()) if (~inside).sum() else None),
        }
        # Does AD still separate error INSIDE the interval's already-safe stratum?
        if covered.sum() >= 10:
            s_in = inside & covered
            if s_in.sum() >= 5 and (~inside & covered).sum() >= 5:
                out["interval_comparison"]["within_covered_ad_gap"] = float(
                    err[~inside & covered].mean() - err[s_in].mean())
            else:
                out["interval_comparison"]["within_covered_ad_gap"] = None

    from scipy.stats import spearmanr
    out["threshold_free"] = {
        "spearman_sim_vs_abs_error": float(spearmanr(sim, err).statistic),
        "r2_of_abs_error_on_sim": float(np.corrcoef(sim, err)[0, 1] ** 2),
        "note": ("a threshold-free measure of whether similarity carries information about error at all. "
                 "A near-zero value means any threshold is slicing noise."),
    }
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    df["scaffold"] = compute_scaffolds(df)
    print(f"eligible rows {len(df):,}  structures {df['inchikey'].nunique():,}")

    # ---- structure-disjoint WARNING: its own reference, its own test
    tr_s, ca_s, te_s = split_by_structure(df)
    from train_drd2_affinity_regressor import featurize, fit_model

    x_tr, k_tr = featurize(tr_s["canonical_smiles"].tolist())
    y_tr = tr_s["pki"].to_numpy()[k_tr]
    x_ca, k_ca = featurize(ca_s["canonical_smiles"].tolist())
    y_ca = ca_s["pki"].to_numpy()[k_ca]
    x_te, k_te = featurize(te_s["canonical_smiles"].tolist())
    y_te = te_s["pki"].to_numpy()[k_te]

    m_struct = fit_model(x_tr, y_tr)
    pred_te_struct = m_struct.predict(x_te)
    from np_core.models.uncertainty import conformal_interval

    half_struct = conformal_interval(y_ca, m_struct.predict(x_ca), 0.0, alpha=0.10).value

    print("evaluating structure-disjoint ...")
    sd = evaluate_split("structure_disjoint", tr_s, ca_s,
                        te_s.iloc[k_te].reset_index(drop=True),
                        pred_te_struct, y_te, half_struct)
    print(f"  acceptance {sd['test']['acceptance_rate']:.1%}  "
          f"in-domain MAE {sd['performance']['in_domain'].get('mae')}  "
          f"out-domain MAE {sd['performance']['out_domain'].get('mae')}")

    # ---- scaffold-disjoint: the SERVING configuration
    sc_tr, sc_ca, sc_te = split_by(df, "scaffold")
    xs_tr, ks_tr = featurize(sc_tr["canonical_smiles"].tolist())
    ys_tr = sc_tr["pki"].to_numpy()[ks_tr]
    xs_ca, ks_ca = featurize(sc_ca["canonical_smiles"].tolist())
    ys_ca = sc_ca["pki"].to_numpy()[ks_ca]
    xs_te, ks_te = featurize(sc_te["canonical_smiles"].tolist())
    ys_te = sc_te["pki"].to_numpy()[ks_te]

    m_scaf = fit_model(xs_tr, ys_tr)
    pred_te_scaf = m_scaf.predict(xs_te)
    half_scaf = conformal_interval(ys_ca, m_scaf.predict(xs_ca), 0.0, alpha=0.10).value

    print("evaluating scaffold-disjoint (serving) ...")
    sc = evaluate_split("scaffold_disjoint", sc_tr, sc_ca,
                        sc_te.iloc[ks_te].reset_index(drop=True),
                        pred_te_scaf, ys_te, half_scaf)
    print(f"  acceptance {sc['test']['acceptance_rate']:.1%}  "
          f"in-domain MAE {sc['performance']['in_domain'].get('mae')}  "
          f"out-domain MAE {sc['performance']['out_domain'].get('mae')}")

    report = {
        "phase": "3.7",
        "target_id": "TGT_DRD2_HUMAN",
        "endpoint": "ki",
        "snapshot": "chembl-snapshot-20261201T075425Z",
        "seed": SEED,
        "fingerprint": f"ecfp4-{N_BITS} (radius 2), the model's own generator",
        "methods": {
            "A_max_similarity": "max Tanimoto to the deduplicated training reference set",
            "B_knn_density": "mean Tanimoto over the top-k neighbours, k in {3,5}; k=1 is method A",
            "C_scaffold_novelty": "Murcko scaffold presence in training, reported descriptively only",
        },
        "threshold_policy": (
            "Training-only leave-one-out; the 5th percentile is the operating point, fixed before any test "
            "label is read. Sensitivity at the 1st and 10th percentiles is reported. Test labels are used "
            "only to score the resulting strata."),
        "evaluations": {"structure_disjoint": sd, "scaffold_disjoint": sc},
    }

    (OUT / "ad_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwritten: {OUT / 'ad_evaluation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
