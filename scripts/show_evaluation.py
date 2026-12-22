import json
from pathlib import Path

d = json.loads(Path("data/benchmarks/evaluation_v5.json").read_text(encoding="utf-8"))

print("=== splits ===")
for k, v in d["splits"].items():
    if "error" in v:
        print(f"{k}: ERROR {v['error']}")
        continue
    fatal = [f for f in v["audit"] if f["severity"] == "fatal"]
    warn = [f for f in v["audit"] if f["severity"] == "warning"]
    sizes = v["manifest"].get("sizes", {})
    print(f"{k:16s} usable={v['usable']}  fatal={len(fatal)}  warn={len(warn)}  {sizes}")

def fmt(value, digits: int = 4) -> str:
    """Format a possibly-None metric. `None` prints as `null`, never as 0."""
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


print()
print("=== sea_lite ===")
for k, v in d["models"]["sea_lite"]["per_split"].items():
    if "error" in v:
        print(k, v["error"])
        continue
    ci = v["roc_auc_ci95"]
    print(
        f"{k:12s} n={v['n']:5d} pos={v['n_positives']:4d} "
        f"AUC={fmt(v['roc_auc'])} PR={fmt(v['pr_auc'])} BEDROC={fmt(v['bedroc_alpha20'])}"
    )
    print(
        f"             EF1%={fmt(v['ef_1pct'], 2)} EF5%={fmt(v['ef_5pct'], 2)} "
        f"P@10={fmt(v['precision_at_10'], 3)} indomain={fmt(v['in_domain_fraction'], 2)} "
        f"CI95=[{fmt(ci['low'], 3)},{fmt(ci['high'], 3)}] targets={v['n_targets_with_ligand_set']}"
    )

print()
print("=== boosted (OOF, scaffold) ===")
for k, v in d["models"]["boosted_target_clf"]["per_split"].items():
    print(k, "n=", v["n"], "targets=", v["targets_covered"], "skippedNoModel=", v["skipped_target_without_model"])
    print("  sea_lite ", {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v["sea_lite"].items()})
    print("  boosted  ", {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v["boosted_target_clf"].items()})

print()
print("=== ensemble ===")
e = d["models"]["cns_ensemble"]
print("n_train", e["n_train"], "oof_hash", e["oof_hash"])
print("holdout", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e["holdout_metrics"].items()})
print("top coefficients:")
for k, v in list(e["feature_importance"].items())[:10]:
    print("  ", k, round(v, 4))

print()
print("=== artifacts ===")
for m in ("sea_lite", "boosted_target_clf"):
    print(m, d["models"][m]["artifact_sha256"][:16], "trained_on=", d["models"][m].get("artifact_trained_on_split", "n/a"))
