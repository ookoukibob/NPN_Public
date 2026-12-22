"""Reusable per-target baseline evaluation.

One evaluator for every cohort. It reads the registry for the endpoint so it names the potency column
correctly (pki vs pic50), and otherwise knows nothing about the target.

Results are never pooled across targets. Each cohort is reported separately; a macro summary, if any,
is descriptive only and cannot be read as cross-target generalisation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
os.environ.setdefault("NPN_DATABASE_URL", "postgresql://npn@127.0.0.1:5433/npn")

BENCH = ROOT / "data" / "experiments" / "phase-03.5" / "benchmarks"
SEED = 20261205


def morgan(smiles, n_bits=2048, radius=2):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.DataStructs import ConvertToNumpyArray

    RDLogger.DisableLog("rdApp.*")
    X = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    bad = 0
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            bad += 1
            continue
        arr = np.zeros(n_bits, dtype=np.int8)
        ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits), arr)
        X[i] = arr
    return X, bad


def metrics(y, p, comp):
    from scipy.stats import spearmanr

    err = p - y
    out = {
        "n_observations": int(len(y)),
        "n_compounds": int(len(set(comp))),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "median_abs_error": float(np.median(np.abs(err))),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)) if len(y) > 1 else None,
        "spearman": float(spearmanr(y, p).statistic) if len(y) > 1 else None,
        "frac_within_0_5": float(np.mean(np.abs(err) <= 0.5)),
        "frac_within_1_0": float(np.mean(np.abs(err) <= 1.0)),
    }
    d = pd.DataFrame({"y": y, "p": p, "c": comp})
    per = d.groupby("c").agg(y=("y", "mean"), p=("p", "mean"))
    e2 = per["p"].to_numpy() - per["y"].to_numpy()
    out["compound_balanced"] = {
        "n_compounds": int(len(per)),
        "mae": float(np.mean(np.abs(e2))),
        "spearman": float(spearmanr(per["y"], per["p"]).statistic) if len(per) > 2 else None,
    }
    return out


def bootstrap(y, p, comp, n_boot=200, seed=SEED):
    """Compound-cluster bootstrap: resample COMPOUNDS, so repeated measurements are not treated
    as independent evidence."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(comp)))
    idx = {c: np.where(comp == c)[0] for c in uniq}
    maes, rhos = [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx[c] for c in pick])
        yy, pp = y[ii], p[ii]
        maes.append(float(np.mean(np.abs(pp - yy))))
        if len(yy) > 2 and np.std(pp) > 0 and np.std(yy) > 0:
            rhos.append(float(spearmanr(yy, pp).statistic))
    return {
        "n_bootstrap": n_boot, "seed": seed, "unit": "compound",
        "mae_ci95": [float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))],
        "spearman_ci95": [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))]
        if rhos else None,
    }


def evaluate(cohort: str, potency_col: str, split_kind: str) -> dict:
    from scipy import sparse
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    base = BENCH / cohort
    df = pd.read_parquet(base / "dataset.parquet")
    asg = pd.read_parquet(base / "splits" / split_kind / "assignments.parquet",
                          columns=["source_activity_id", "partition"])
    df = df.merge(asg, on="source_activity_id", how="left")
    df = df.dropna(subset=[potency_col, "canonical_smiles"]).reset_index(drop=True)

    X, bad = morgan(df["canonical_smiles"].tolist())
    y = df[potency_col].to_numpy(float)
    comp = df["compound_key"].astype(str).to_numpy()
    part = df["partition"].to_numpy()
    tr, va, te = part == "train", part == "validation", part == "test"

    res = {"potency_column": potency_col, "split_kind": split_kind,
           "fingerprint_failures": int(bad),
           "partition_rows": {p: int((part == p).sum()) for p in
                              ("train", "validation", "test")}}

    med = float(np.median(y[tr]))
    for name, mask in (("validation", va), ("test", te)):
        res[f"global_median|{name}"] = metrics(y[mask], np.full(int(mask.sum()), med), comp[mask])

    Xs = sparse.csr_matrix(X.astype(np.float32))
    tr_idx = np.where(tr)[0]
    Xtr = Xs[tr_idx]
    trn = np.asarray(Xtr.sum(axis=1)).ravel()
    for name, mask in (("test", te),):
        idx = np.where(mask)[0]
        Xq = Xs[idx]
        qn = np.asarray(Xq.sum(axis=1)).ravel()
        best = np.empty(len(idx), dtype=np.int64)
        for s in range(0, len(idx), 512):
            e = min(s + 512, len(idx))
            inter = (Xq[s:e] @ Xtr.T).toarray()
            union = qn[s:e, None] + trn[None, :] - inter
            with np.errstate(divide="ignore", invalid="ignore"):
                sim = np.where(union > 0, inter / union, 0.0)
            best[s:e] = np.argmax(sim, axis=1)
        res[f"tanimoto_1nn|{name}"] = metrics(y[idx], y[tr_idx[best]], comp[idx])

    models = {
        "ridge": Ridge(alpha=1.0, random_state=SEED),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1,
                                               max_features=0.3),
        "extra_trees": ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1,
                                           max_features=0.3),
    }
    for mname, model in models.items():
        model.fit(X[tr].astype(np.float32), y[tr])
        pred = model.predict(X[te].astype(np.float32))
        m = metrics(y[te], pred, comp[te])
        m["bootstrap"] = bootstrap(y[te], pred, comp[te])
        res[f"{mname}|test"] = m

    # Negative control: labels shuffled within train, grouping preserved.
    rng = np.random.default_rng(SEED + 1)
    ys = y.copy()
    ys[tr] = rng.permutation(y[tr])
    ctrl = ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, max_features=0.3)
    ctrl.fit(X[tr].astype(np.float32), ys[tr])
    res["NEGATIVE_CONTROL_shuffled|test"] = metrics(
        ys[te], ctrl.predict(X[te].astype(np.float32)), comp[te])
    return res


def main() -> int:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=None)
    args = ap.parse_args()

    reg = yaml.safe_load(
        (ROOT / "services" / "np-core" / "benchmarks" / "candidate_registry.yaml")
        .read_text(encoding="utf-8"))

    OUT = ROOT / "data" / "experiments" / "phase-03.5" / "baselines"
    OUT.mkdir(parents=True, exist_ok=True)

    allr = {}
    for c in reg["candidates"]:
        cid = c["candidate_id"]
        if args.candidate and cid != args.candidate:
            continue
        if c.get("status") not in ("ready", "exploratory"):
            continue
        potency_col = "pki" if c["endpoint"].lower() == "ki" else "pic50"
        print(f"\n=== {cid} ===")
        per_split = {}
        for kind in ("compound_identity", "scaffold_disjoint", "document_holdout"):
            r = evaluate(cid, potency_col, kind)
            per_split[kind] = r
            et = r["extra_trees|test"]
            nc = r["NEGATIVE_CONTROL_shuffled|test"]
            print(f"  {kind:20} rows(test)={r['partition_rows']['test']:>5,}  "
                  f"ET rho={et['spearman']:+.3f}  MAE={et['mae']:.3f}  "
                  f"control rho={nc['spearman']:+.3f}")
        allr[cid] = {"endpoint": c["endpoint"], "potency_column": potency_col,
                     "splits": per_split}

    (OUT / "metrics.json").write_text(
        json.dumps({"seed": SEED, "cohorts": allr}, indent=2), encoding="utf-8")

    print()
    print("=== per-cohort summary (test partition, Extra Trees) ===")
    print(f"{'cohort':14} {'split':20} {'MAE':>7} {'R2':>7} {'rho':>7} {'ctrl rho':>9}")
    for cid, v in allr.items():
        for kind, r in v["splits"].items():
            et = r["extra_trees|test"]
            nc = r["NEGATIVE_CONTROL_shuffled|test"]
            print(f"{cid:14} {kind:20} {et['mae']:7.3f} "
                  f"{(et['r2'] if et['r2'] is not None else float('nan')):7.3f} "
                  f"{(et['spearman'] if et['spearman'] is not None else float('nan')):7.3f} "
                  f"{nc['spearman']:9.3f}")
    print()
    print("written:", OUT / "metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
