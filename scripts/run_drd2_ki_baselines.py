"""Baselines for the DRD2 Ki benchmark, evaluated on all three splits.

Models, escalating only as far as the evidence supports:
  1. global training median          - the floor any model must beat
  2. Tanimoto nearest neighbour      - structure similarity, no fitting
  3. Ridge on Morgan fingerprints    - linear, interpretable
  4. Random Forest                   - non-linear, tree ensemble
  5. Extra Trees                     - as above, more randomised

Every fitted transformation is fitted on TRAIN ONLY. The test partition is untouched until the
configuration is fixed.

Two weightings are reported for every metric, because they answer different questions:
  measurement-weighted  what a row-level error looks like
  compound-balanced     what a per-molecule error looks like, so a prolific compound cannot dominate

A label-shuffling negative control runs through the identical pipeline. If it scores well, the
pipeline is leaking and the run is not reportable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
assert (ROOT / "services" / "np-core").is_dir()

DATA = ROOT / "data" / "experiments" / "phase-03.4" / "drd2_ki"
OUT = DATA / "baselines"
WARM_SEED = 20261203


def morgan(smiles: list[str], n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.DataStructs import ConvertToNumpyArray

    RDLogger.DisableLog("rdApp.*")
    feats = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    failed = 0
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            failed += 1
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        # ConvertToNumpyArray is the supported path. An earlier version decoded ToBitString() bytes
        # and subtracted ord('0'), which is fragile and slower; it produced correct bits here but by
        # accident of encoding rather than by contract.
        arr = np.zeros(n_bits, dtype=np.int8)
        ConvertToNumpyArray(fp, arr)
        feats[i] = arr
    return feats, failed


def metrics(y: np.ndarray, p: np.ndarray, compounds: np.ndarray) -> dict:
    from scipy.stats import spearmanr

    err = p - y
    out = {
        "n_observations": int(len(y)),
        "n_compounds": int(len(set(compounds))),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "median_abs_error": float(np.median(np.abs(err))),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)) if len(y) > 1 else None,
        "spearman": float(spearmanr(y, p).statistic) if len(y) > 1 else None,
        "frac_within_0_5": float(np.mean(np.abs(err) <= 0.5)),
        "frac_within_1_0": float(np.mean(np.abs(err) <= 1.0)),
    }

    # Compound-balanced: average per compound first, then score. Repeated measurements of one
    # compound become one contribution instead of many.
    df = pd.DataFrame({"y": y, "p": p, "c": compounds})
    per = df.groupby("c").agg(y=("y", "mean"), p=("p", "mean"))
    e2 = per["p"].to_numpy() - per["y"].to_numpy()
    out["compound_balanced"] = {
        "n_compounds": int(len(per)),
        "mae": float(np.mean(np.abs(e2))),
        "rmse": float(np.sqrt(np.mean(e2 ** 2))),
        "spearman": float(spearmanr(per["y"], per["p"]).statistic) if len(per) > 2 else None,
        "frac_within_1_0": float(np.mean(np.abs(e2) <= 1.0)),
    }
    return out


def bootstrap(y, p, compounds, n_boot: int = 200, seed: int = WARM_SEED) -> dict:
    """Compound-cluster bootstrap: resample COMPOUNDS, not rows.

    Row-level resampling would treat repeated measurements of one compound as independent evidence
    and produce intervals that are too narrow - the exact error this project has made before.
    """
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(compounds)))
    idx_by_c = {c: np.where(compounds == c)[0] for c in uniq}
    maes, rhos = [], []
    from scipy.stats import spearmanr

    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_c[c] for c in pick])
        yy, pp = y[idx], p[idx]
        maes.append(float(np.mean(np.abs(pp - yy))))
        if len(yy) > 2 and np.std(pp) > 0 and np.std(yy) > 0:
            rhos.append(float(spearmanr(yy, pp).statistic))
    return {
        "n_bootstrap": n_boot,
        "seed": seed,
        "unit": "compound",
        "mae_ci95": [float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))],
        "spearman_ci95": [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))]
        if rhos else None,
    }


def run_split(kind: str) -> dict:
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    df = pd.read_parquet(DATA / "splits" / kind / "assignments.parquet")
    df = df.dropna(subset=["pki", "canonical_smiles"]).reset_index(drop=True)
    print(f"\n=== {kind} ===")
    print(f"  rows: {len(df):,}  compounds: {df['compound_key'].nunique():,}")

    X, nfail = morgan(df["canonical_smiles"].tolist())
    if nfail:
        print(f"  WARNING: {nfail} fingerprints could not be generated")
    y = df["pki"].to_numpy(dtype=float)
    comp = df["compound_key"].to_numpy()
    part = df["partition"].to_numpy()

    tr = part == "train"
    va = part == "validation"
    te = part == "test"

    # Training weights: inverse to a compound's measurement count, so a compound measured 50 times
    # does not outweigh one measured twice. Normalised to mean 1.
    counts = pd.Series(comp[tr]).map(pd.Series(comp[tr]).value_counts()).to_numpy(dtype=float)
    w = 1.0 / counts
    w = w * (len(w) / w.sum())

    results = {}

    # 1. Global training median
    med = float(np.median(y[tr]))
    for name, mask in (("validation", va), ("test", te)):
        results[f"global_median|{name}"] = metrics(y[mask], np.full(mask.sum(), med), comp[mask])
    print(f"  global median (train): {med:.3f}")

    # 2. Tanimoto nearest neighbour from the training set.
    #
    # Dense pairwise_distances on 12k x 12k float32 Jaccard thrashed for over four hours of CPU time
    # without producing a result. Tanimoto for binary fingerprints is a simple intersection over
    # union, so it is computed in sparse blocks: intersect = A @ B.T, union = |A| + |B| - intersect.
    from scipy import sparse

    Xs = sparse.csr_matrix(X.astype(np.float32))
    tr_idx = np.where(tr)[0]
    Xtr = Xs[tr_idx]
    tr_norms = np.asarray(Xtr.sum(axis=1)).ravel()

    for name, mask in (("validation", va), ("test", te)):
        idx = np.where(mask)[0]
        Xq = Xs[idx]
        q_norms = np.asarray(Xq.sum(axis=1)).ravel()
        # Blocked so the dense intersection block stays small.
        best = np.empty(len(idx), dtype=np.int64)
        B = 512
        for start in range(0, len(idx), B):
            stop = min(start + B, len(idx))
            inter = (Xq[start:stop] @ Xtr.T).toarray()
            union = q_norms[start:stop, None] + tr_norms[None, :] - inter
            with np.errstate(divide="ignore", invalid="ignore"):
                sim = np.where(union > 0, inter / union, 0.0)
            best[start:stop] = np.argmax(sim, axis=1)
        nn = tr_idx[best]
        results[f"tanimoto_1nn|{name}"] = metrics(y[idx], y[nn], comp[idx])

    models = {
        "ridge": Ridge(alpha=1.0, random_state=WARM_SEED),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=WARM_SEED,
                                            n_jobs=-1, max_features=0.3),
        "extra_trees": ExtraTreesRegressor(n_estimators=300, random_state=WARM_SEED,
                                        n_jobs=-1, max_features=0.3),
    }
    for mname, model in models.items():
        model.fit(X[tr].astype(np.float32), y[tr])
        for name, mask in (("train", tr), ("validation", va), ("test", te)):
            pred = model.predict(X[mask].astype(np.float32))
            results[f"{mname}|{name}"] = metrics(y[mask], pred, comp[mask])
            if name == "test":
                results[f"{mname}|test"]["bootstrap"] = bootstrap(y[mask], pred, comp[mask])

    # Compound-balanced training variant for the strongest two families.
    for mname in ("random_forest", "extra_trees"):
        model = type(models[mname])(**models[mname].get_params())
        model.fit(X[tr].astype(np.float32), y[tr], sample_weight=w)
        pred = model.predict(X[te].astype(np.float32))
        results[f"{mname}_compound_weighted|test"] = metrics(y[te], pred, comp[te])

    # --- negative control: shuffle labels WITHIN the training set, keep grouping -------------
    rng = np.random.default_rng(WARM_SEED + 1)
    y_shuf = y.copy()
    y_shuf[tr] = rng.permutation(y[tr])
    ctrl = ExtraTreesRegressor(n_estimators=300, random_state=WARM_SEED, n_jobs=-1,
                              max_features=0.3)
    ctrl.fit(X[tr].astype(np.float32), y_shuf[tr])
    ctrl_pred = ctrl.predict(X[te].astype(np.float32))
    ctrl_m = metrics(y_shuf[te], ctrl_pred, comp[te])
    results["NEGATIVE_CONTROL_shuffled|test"] = ctrl_m
    print(f"  negative control (shuffled labels) test spearman: {ctrl_m['spearman']:+.4f}")
    print(f"  real extra_trees test spearman: "
          f"{results['extra_trees|test']['spearman']:+.4f}")

    return results


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for kind in ("compound_identity", "scaffold_disjoint", "document_holdout"):
        all_results[kind] = run_split(kind)

    (OUT / "metrics.json").write_text(
        json.dumps({"seed": WARM_SEED, "splits": all_results}, indent=2), encoding="utf-8")

    print()
    print("=== test-partition comparison (measurement-weighted) ===")
    print(f"{'split':20} {'model':34} {'MAE':>7} {'RMSE':>7} {'R2':>7} {'rho':>7} {'<=1.0':>7}")
    for kind, res in all_results.items():
        for key, m in res.items():
            if not key.endswith("|test"):
                continue
            print(f"{kind:20} {key.replace('|test',''):34} {m['mae']:7.3f} {m['rmse']:7.3f} "
                  f"{(m['r2'] if m['r2'] is not None else float('nan')):7.3f} "
                  f"{(m['spearman'] if m['spearman'] is not None else float('nan')):7.3f} "
                  f"{m['frac_within_1_0']:7.3f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
