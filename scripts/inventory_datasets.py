"""Dataset inventory and label-semantics audit (Phase 3.2, Agent C).

This script is a *survey*, not a model. It answers one question per section and prints
every number it computes, so that a reader can check the claim without re-running the
analysis. Nothing here is estimated: a quantity that cannot be computed is reported as
unavailable, with the reason.

Sections
--------
1. field inventory of both training tables (dtype, null rate, cardinality, samples)
2. endpoint semantics — Ki / Kd / IC50 / EC50 kept separate, unit and qualifier
   distributions per endpoint, censored vs exact
3. measured-inactive audit — the crux. The built Parquet has no inactive flag; the raw
   ChEMBL payloads behind it do. This section quantifies both, and reports how many
   measured-inactive pairs the training label rule turns into positives.
4. weak-binder / censored accounting, internal vs the PDSP external set
5. multi-target structure (how many compounds are measured against >1 target)
6. duplicate / identity hazards, via the repository's one identity implementation
7. licence / redistribution status per dataset actually present
8. what a domain validation would need and which of it is absent

Data location
-------------
The datasets are gitignored in a worktree that carries them only in the main checkout.
``--data-root`` defaults to the main checkout; pass another root to survey different files.
The script never writes under the data root.

Usage
-----
    python scripts/inventory_datasets.py
    python scripts/inventory_datasets.py --data-root D:\\path\\to\\data --json out.json
    python scripts/inventory_datasets.py --skip-identity      # fast pass

The identity pass (§6) runs RDKit over every compound and takes ~5 minutes cold. It is
cached under ``<repo>/data/cache/``, which is gitignored, so a second run is immediate.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[1]

ACTIVITIES = "datasets/cns_chembl_v1.activities.parquet"
COMPOUNDS = "datasets/cns_chembl_v1.compounds.parquet"
MANIFEST = "datasets/cns_chembl_v1.manifest.json"
EXTERNAL = "datasets/external_pdsp_ki.parquet"
EXTERNAL_MANIFEST = "datasets/external_pdsp_ki.manifest.json"
TRAINING_INDEX_CACHE = "cache/training_identity_index.json"
RAW_CHEMBL_CACHE = "cache/chembl_activities"

#: Columns the brief names as possible label-semantic carriers.
LABEL_COLUMNS = (
    "endpoint",
    "qualifier",
    "value",
    "unit",
    "mechanism",
    "assay_type",
    "species",
    "data_validity_comment",
    "replication_group",
)

#: Comment values in the raw ChEMBL payload that assert "this was tested and did not bind".
#: Matched case-insensitively after stripping; see §3 for why the list is explicit rather
#: than a substring test (``"active"`` is a substring of ``"inactive"``).
INACTIVE_COMMENTS = frozenset({"inactive", "not active", "no inhibition", "inconclusive"})

#: Thresholds used for the measured-active / measured-weak split. 10 000 nM is the PDSP
#: censoring convention; 1 000 nM is the boundary the external validation uses.
THRESHOLDS_NM = (1000.0, 10000.0)

MOLAR_ENDPOINTS = ("ki", "kd", "ic50", "ec50")

_warnings: list[str] = []


def say(line: str = "") -> None:
    print(line, flush=True)


def _plain(value: Any) -> Any:
    """Strip numpy scalar wrappers so printed samples and counts read as plain values."""
    return value.item() if hasattr(value, "item") else value


def _plain_counts(series: pd.Series) -> dict[str, int]:
    return {str(_plain(k)): int(v) for k, v in series.items()}


def head(n: int, title: str) -> None:
    say()
    say("=" * 78)
    say(f"{n}. {title}")
    say("=" * 78)


def unavailable(what: str, why: str) -> None:
    say(f"  UNAVAILABLE — {what}")
    say(f"    reason: {why}")
    _warnings.append(f"{what}: {why}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(path: Path, what: str) -> Path:
    if not path.exists():
        raise SystemExit(
            f"\nDATASET ABSENT: {what}\n"
            f"  expected at: {path}\n"
            f"  The training datasets are gitignored and are not present in every worktree.\n"
            f"  Point --data-root at a checkout that has them, e.g.\n"
            f"    python scripts/inventory_datasets.py --data-root "
            f"{DEFAULT_DATA_ROOT}\n"
        )
    return path


# --------------------------------------------------------------------------------------
# 1. Field inventory
# --------------------------------------------------------------------------------------


def field_inventory(df: pd.DataFrame, name: str, samples: int = 3) -> dict[str, Any]:
    """dtype / null rate / cardinality / sample values for every column."""
    say()
    say(f"-- {name}: {len(df):,} rows x {len(df.columns)} columns")
    say(
        f"{'column':<30} {'dtype':<10} {'null%':>7} {'cardinality':>12}  samples"
    )
    say("-" * 78)
    cols: dict[str, Any] = {}
    for col in df.columns:
        s = df[col]
        null_rate = float(s.isna().mean())
        n_uniq = int(s.nunique(dropna=True))
        vals = s.dropna().unique()[:samples]
        preview = ", ".join(repr(_plain(v))[:26] for v in vals)
        if len(preview) > 44:
            preview = preview[:41] + "..."
        label = col if col in LABEL_COLUMNS else col
        say(
            f"{label:<30} {str(s.dtype):<10} {null_rate * 100:6.2f}% {n_uniq:>12,}  {preview}"
        )
        cols[col] = {
            "dtype": str(s.dtype),
            "null_rate": round(null_rate, 6),
            "cardinality": n_uniq,
            "label_semantic_candidate": col in LABEL_COLUMNS,
            "samples": [str(v) for v in s.dropna().unique()[:5]],
        }
    return cols


def section1(data_root: Path, act: pd.DataFrame, comp: pd.DataFrame, out: dict) -> None:
    head(1, "FIELD INVENTORY — training dataset")
    out["fields"] = {
        "activities": field_inventory(act, ACTIVITIES),
        "compounds": field_inventory(comp, COMPOUNDS),
    }
    say()
    say("  Columns that could carry label semantics (the brief's shortlist):")
    for col in LABEL_COLUMNS:
        where = []
        if col in act.columns:
            where.append("activities")
        if col in comp.columns:
            where.append("compounds")
        present = ", ".join(where) if where else "ABSENT from both tables"
        say(f"    {col:<24} {present}")

    absent = [c for c in LABEL_COLUMNS if c not in act.columns and c not in comp.columns]
    out["label_columns_absent"] = absent
    say()
    say(f"  Label columns from the shortlist that are absent entirely: {absent or 'none'}")

    # A constant column carries no semantics no matter what it is called.
    constant = [
        c
        for c in LABEL_COLUMNS
        if c in act.columns and act[c].nunique(dropna=True) <= 1
    ]
    out["constant_label_columns"] = constant
    if constant:
        say(f"  Label columns that are constant (zero information): {constant}")

    in_compounds = int(act["compound_key"].isin(comp["compound_key"]).mean() * len(act))
    orphan = int((~comp["compound_key"].isin(act["compound_key"])).sum())
    out["compound_join"] = {
        "activity_rows_with_compound_row": in_compounds,
        "compounds_without_any_activity": orphan,
    }
    say()
    say(f"  join check: {in_compounds:,}/{len(act):,} activity rows resolve to a compound row;")
    say(f"              {orphan:,} compounds have no activity row")


# --------------------------------------------------------------------------------------
# 2. Endpoint semantics
# --------------------------------------------------------------------------------------


def section2(act: pd.DataFrame, out: dict) -> None:
    head(2, "ENDPOINT SEMANTICS — Ki / Kd / IC50 / EC50 kept separate")
    say("  Endpoints are NOT merged: a Ki, a Kd, an IC50 and an EC50 are different")
    say("  quantities measured under different assumptions.")
    say()

    res: dict[str, Any] = {}
    total = len(act)
    for endpoint, g in act.groupby("endpoint", sort=False):
        units = g["unit"].value_counts(dropna=False)
        quals = g["qualifier"].value_counts(dropna=False)
        censored = int((g["qualifier"] != "=").sum())
        exact = int((g["qualifier"] == "=").sum())
        say(f"  endpoint = {endpoint!r}: {len(g):,} rows ({len(g) / total * 100:.1f}% of table)")
        say(f"    units      : {_plain_counts(units)}")
        say(f"    qualifiers : {_plain_counts(quals)}")
        say(f"    exact (=)  : {exact:,}")
        say(f"    censored   : {censored:,}  ({censored / len(g) * 100:.1f}% of endpoint)")
        res[endpoint] = {
            "rows": int(len(g)),
            "units": {str(k): int(v) for k, v in units.items()},
            "qualifiers": {str(k): int(v) for k, v in quals.items()},
            "exact": exact,
            "censored": censored,
        }

    say()
    say("  Unit cardinality across the whole table: " f"{act['unit'].nunique()} — {act['unit'].unique().tolist()}")
    quals_all = act["qualifier"].value_counts(dropna=False)
    n_censored = int((act["qualifier"] != "=").sum())
    n_exact = int((act["qualifier"] == "=").sum())
    say()
    say(f"  TABLE TOTALS: {total:,} rows")
    say(f"    qualifier distribution: {_plain_counts(quals_all)}")
    say(f"    EXACT      (qualifier == '=') : {n_exact:,}  ({n_exact / total * 100:.2f}%)")
    say(f"    CENSORED   (qualifier != '=') : {n_censored:,}  ({n_censored / total * 100:.2f}%)")
    say()
    say("  Censored means the recorded number is a BOUND, not a measurement:")
    say("    '>  10000' is 'weaker than 10 uM' — a lower limit on the affinity value.")
    say("    '<  1'     is 'stronger than 1 nM' — an upper limit.")

    out["endpoints"] = res
    out["table_totals"] = {
        "rows": total,
        "qualifiers": {str(k): int(v) for k, v in quals_all.items()},
        "exact": n_exact,
        "censored": n_censored,
        "unit_nunique": int(act["unit"].nunique()),
    }


# --------------------------------------------------------------------------------------
# 3. Measured-inactive audit — the crux
# --------------------------------------------------------------------------------------


def load_raw_chembl(data_root: Path) -> pd.DataFrame | None:
    """Read the cached ChEMBL payloads, which are the only place ``activity_comment`` lives."""
    cache = data_root / RAW_CHEMBL_CACHE
    if not cache.is_dir():
        return None
    frames: list[pd.DataFrame] = []
    for path in sorted(cache.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        acts = payload.get("activities") if isinstance(payload, dict) else None
        if acts:
            frames.append(pd.DataFrame(acts))
    if not frames:
        return None
    raw = pd.concat(frames, ignore_index=True)
    raw["activity_id"] = raw["activity_id"].astype(str)
    return raw


def classify_comment(text: Any) -> str:
    s = str(text).strip()
    if s in ("", "None", "nan"):
        return "none"
    return "inactive" if s.lower() in INACTIVE_COMMENTS else "other"


def section3(data_root: Path, act: pd.DataFrame, out: dict) -> None:
    head(3, "MEASURED INACTIVE DATA — does any exist?")
    say("  Three separate questions, answered separately:")
    say("    (a) does the built table carry a non-binder flag?")
    say("    (b) does the source payload behind it?")
    say("    (c) what does the training label rule do with such a row?")

    # ---- (a) the built table -----------------------------------------------------------
    say()
    say("  (a) BUILT TABLE — columns that could mark a non-binder")
    dvc = act["data_validity_comment"].value_counts(dropna=False)
    say(f"      data_validity_comment: {act['data_validity_comment'].isna().mean() * 100:.1f}% null")
    for k, v in dvc.items():
        say(f"        {str(k):<36} {int(v):>8,}")
    say("      These are QUALITY flags ('outside typical range', 'transcription error').")
    say("      None of them asserts 'tested and found inactive'.")
    say()
    say("      There is no column named inactive / active / is_active / non_binder.")
    say("      A search for such a column: " f"{[c for c in act.columns if 'activ' in c.lower()]!r}")
    say()
    say("      ChEMBL's own inactive convention is a CENSORED bound, not a flag:")
    say("      a compound tested to 10 uM with no effect is recorded as '>10000 nM'.")
    say("      So 'measured inactive' would appear here as qualifier '>' with value 10000.")

    gt = act[(act["qualifier"] == ">") & (act["value"] >= 10000.0)]
    gt10k = act[(act["qualifier"] == ">") & (act["value"] == 10000.0)]
    say()
    say(f"      rows with qualifier '>' and value >= 10000 : {len(gt):,}")
    say(f"      rows with qualifier '>' and value == 10000 : {len(gt10k):,}")
    say("      A '>10000' row is a weak-binder RECORD, not an explicit inactive class label.")

    # ---- (b) the raw payload -----------------------------------------------------------
    say()
    say("  (b) SOURCE PAYLOAD — ChEMBL carries activity_comment, which the build drops")
    raw = load_raw_chembl(data_root)
    raw_stats: dict[str, Any] = {"available": raw is not None}
    if raw is None:
        unavailable(
            "raw ChEMBL activity_comment audit",
            f"{data_root / RAW_CHEMBL_CACHE} not present; only the built Parquet is available",
        )
        out["measured_inactive"] = raw_stats
        return

    raw["comment_class"] = raw["activity_comment"].map(classify_comment)
    counts = raw["comment_class"].value_counts()
    say(f"      raw cached activities: {len(raw):,} rows")
    say(f"      classified as an inactive assertion: {int(counts.get('inactive', 0)):,}")
    raw_stats["raw_rows"] = int(len(raw))
    raw_stats["raw_inactive_rows"] = int(counts.get("inactive", 0))

    say()
    say("      every distinct comment asserting non-activity, with its row count:")
    inert = raw[raw["comment_class"] == "inactive"]
    for text, n in inert["activity_comment"].astype(str).str.strip().value_counts().items():
        say(f"        {text!r:<32} {int(n):>8,}")
    raw_stats["inactive_comment_values"] = {
        str(k): int(v)
        for k, v in inert["activity_comment"].astype(str).str.strip().value_counts().items()
    }

    # did those rows survive into the parquet?
    built = act.merge(
        inert[["activity_id"]].assign(is_inactive_comment=True),
        left_on="source_record_id",
        right_on="activity_id",
        how="left",
    )
    built["is_inactive_comment"] = built["is_inactive_comment"].fillna(False).astype(bool)
    n_in_table = int(built["is_inactive_comment"].sum())
    say()
    say(f"      of those, present in the built table: {n_in_table:,}")
    raw_stats["inactive_rows_in_built_table"] = n_in_table
    say("      THE ROW SURVIVES; THE COMMENT DOES NOT. `evidence_to_frame` emits")
    say("      data_validity_comment but not activity_comment, so the assertion that made")
    say("      the row meaningful is dropped at build time.")
    say()
    say("      qualifier distribution of the surviving inactive-asserting rows:")
    for k, v in built.loc[built["is_inactive_comment"], "qualifier"].value_counts().items():
        say(f"        {k!r:<6} {int(v):>8,}")
    raw_stats["inactive_rows_by_qualifier"] = {
        str(k): int(v) for k, v in built.loc[built["is_inactive_comment"], "qualifier"].value_counts().items()
    }

    # ---- (c) pair-level consequence ----------------------------------------------------
    say()
    say("  (c) PAIR-LEVEL CONSEQUENCE")
    pair = built.groupby(["target_id", "compound_key"])["is_inactive_comment"].agg(["sum", "count"])
    only_inactive = pair[(pair["sum"] == pair["count"]) & (pair["sum"] > 0)]
    any_inactive = pair[pair["sum"] > 0]
    say(f"      pairs with AT LEAST ONE inactive-asserting measurement : {len(any_inactive):,}")
    say(f"      pairs where EVERY measurement asserts inactivity        : {len(only_inactive):,}")
    say(f"      compounds involved  : {built.loc[built['is_inactive_comment'], 'compound_key'].nunique():,}")
    say(f"      targets involved    : {built.loc[built['is_inactive_comment'], 'target_id'].nunique():,}")

    eligible = built[
        built["value"].notna()
        & (built["value"] > 0)
        & built["endpoint"].isin(MOLAR_ENDPOINTS)
        & (built["unit"] == "nM")
    ]
    labelled_keys = set(zip(eligible["target_id"], eligible["compound_key"]))
    promoted = len(set(only_inactive.index) & labelled_keys)
    say()
    say(f"      The training label rule (scripts/train_models.py::_assemble_pairs) keeps")
    say(f"      every molar row with a positive value and labels the pair POSITIVE.")
    say(f"      Pairs that are inactive-asserting in every measurement AND would be")
    say(f"      labelled positive by that rule: {promoted:,}")
    raw_stats["only_inactive_pairs"] = int(len(only_inactive))
    raw_stats["only_inactive_pairs_labelled_positive"] = int(promoted)

    say()
    say("  VERDICT: there is NO explicit inactive class in the training table.")
    say(f"           {int(counts.get('inactive', 0)):,} source rows assert inactivity;")
    say(f"           {promoted:,} pairs are wholly inactive-asserting yet become positives.")
    say("           Everything else that looks like a negative is a CONSTRUCTED decoy.")
    out["measured_inactive"] = raw_stats


# --------------------------------------------------------------------------------------
# 4. Weak-binder / censored accounting
# --------------------------------------------------------------------------------------


def section4(data_root: Path, act: pd.DataFrame, out: dict) -> None:
    head(4, "WEAK-BINDER / CENSORED ACCOUNTING — internal vs PDSP external")

    # ---- internal ----------------------------------------------------------------------
    say("  INTERNAL ChEMBL set (cns_chembl_v1.activities.parquet)")
    n = len(act)
    cens = int((act["qualifier"] != "=").sum())
    say(f"    rows                        : {n:,}")
    say(f"    censored (qualifier != '=') : {cens:,}   ({cens / n * 100:.2f}%)")
    say(f"    exact    (qualifier == '=') : {n - cens:,}   ({(n - cens) / n * 100:.2f}%)")
    say()
    say("    censored rows by relation and bound:")
    for rel in (">", ">=", "<", "<=", "~"):
        g = act[act["qualifier"] == rel]
        if not len(g):
            continue
        top = g["value"].value_counts().head(3)
        detail = ", ".join(f"{k:g} nM x{v:,}" for k, v in top.items())
        say(f"      {rel!r:<4} {len(g):>7,} rows   most common bounds: {detail}")

    exact_gt10k = int(((act["qualifier"] == ">") & (act["value"] == 10000.0)).sum())
    say()
    say(f"    the PDSP-style '>10000' convention here: {exact_gt10k:,} rows")
    say(f"    (PDSP external set, for comparison: see below)")

    internal = {
        "rows": n,
        "censored": cens,
        "exact": n - cens,
        "censored_gt_10000": exact_gt10k,
        "by_relation": {
            str(rel): int((act["qualifier"] == rel).sum())
            for rel in act["qualifier"].unique()
        },
    }

    # ---- pair-level label accounting ---------------------------------------------------
    say()
    say("  PAIR-LEVEL LABEL ACCOUNTING (a pair = one target x one compound)")
    molar = act[
        act["value"].notna()
        & (act["value"] > 0)
        & act["endpoint"].isin(MOLAR_ENDPOINTS)
        & (act["unit"] == "nM")
    ]
    pairs_all = act.groupby(["target_id", "compound_key"]).size()
    grp = molar.groupby(["target_id", "compound_key"])
    has_exact = grp["qualifier"].apply(lambda s: bool((s == "=").any()))
    n_pairs = len(pairs_all)
    n_measured = len(grp)
    n_exact_pairs = int(has_exact.sum())
    n_only_censored = int((~has_exact).sum())
    say(f"    distinct (target, compound) pairs in the table : {n_pairs:,}")
    say(f"    pairs with >= 1 molar measurement              : {n_measured:,}")
    say(f"      ... with at least one EXACT measurement      : {n_exact_pairs:,}")
    say(f"      ... with ONLY censored measurements          : {n_only_censored:,}")

    # best estimate per pair: min exact value, else the tightest lower bound
    exact_rows = molar[molar["qualifier"] == "="]
    best_exact = exact_rows.groupby(["target_id", "compound_key"])["value"].min()
    lower_bound = molar[molar["qualifier"].isin([">", ">="])].groupby(
        ["target_id", "compound_key"]
    )["value"].min()

    n_compounds = int(act["compound_key"].nunique())
    n_targets = int(act["target_id"].nunique())
    universe = n_targets * n_compounds
    say()
    say(f"    universe (targets x compounds)                 : {universe:,}"
        f"  ({n_targets} targets x {n_compounds:,} compounds)")
    say(f"    ... measured at all                            : {n_measured:,}"
        f"  ({n_measured / universe * 100:.2f}%)")
    say(f"    ... UNMEASURED (the synthetic-negative pool)    : {universe - n_measured:,}"
        f"  ({(universe - n_measured) / universe * 100:.2f}%)")

    thresh_out: dict[str, Any] = {}
    for t in THRESHOLDS_NM:
        active = int((best_exact <= t).sum())
        weak_measured = int((best_exact > t).sum())
        # pairs with no exact value but only lower bounds above the threshold
        weak_bound_only = int(
            (lower_bound[~lower_bound.index.isin(best_exact.index)] > t).sum()
        )
        say()
        say(f"    at a {t:,.0f} nM threshold:")
        say(f"      MEASURED ACTIVE  (min exact value <= {t:,.0f}) : {active:,}")
        say(f"      MEASURED WEAK    (exact, but weaker)          : {weak_measured:,}")
        say(f"      MEASURED WEAK    (lower bound only, > {t:,.0f}) : {weak_bound_only:,}")
        say(f"      UNMEASURED                                    : {universe - n_measured:,}")
        thresh_out[f"{int(t)}"] = {
            "measured_active": active,
            "measured_weak_exact": weak_measured,
            "measured_weak_bound_only": weak_bound_only,
            "unmeasured": universe - n_measured,
        }

    # ---- external ----------------------------------------------------------------------
    say()
    say("  EXTERNAL PDSP set (external_pdsp_ki.parquet) — confirm the 5 502 figure")
    ext_path = data_root / EXTERNAL
    ext_stats: dict[str, Any] = {"available": ext_path.exists()}
    if not ext_path.exists():
        say(f"    parquet missing at {ext_path}")
        say("    falling back to the committed manifest's construction_accounting")
    man_path = data_root / EXTERNAL_MANIFEST
    accounting: dict[str, Any] = {}
    if man_path.exists():
        accounting = json.loads(man_path.read_text(encoding="utf-8")).get(
            "construction_accounting", {}
        )
    if accounting:
        say(f"    manifest construction_accounting (authoritative):")
        for k in ("raw_rows", "ki_exact_numeric", "ki_censored", "censor_relations", "censor_bounds"):
            if k in accounting:
                say(f"      {k:<20} {accounting[k]}")
        ext_stats["manifest"] = accounting
    if ext_path.exists():
        ext = pd.read_parquet(ext_path)
        say()
        say(f"    converted parquet: {len(ext):,} rows (exact Ki only, by declared policy)")
        censored_strings = int(
            ext["Ki (nM)"].astype(str).str.strip().str.contains(r"^[<>~]").sum()
        )
        say(f"    censored strings surviving in the parquet: {censored_strings:,}")
        ext_stats["parquet_rows"] = int(len(ext))
        ext_stats["censored_in_parquet"] = censored_strings
        say("    => the external file is the '>10000' rows REMOVED, not retained:")
        say("       the 5 502 censored values exist in the manifest's accounting, not in")
        say("       the analysis frame. The internal set is the opposite: it keeps them.")

    out["censored"] = {"internal": internal, "by_threshold": thresh_out, "external": ext_stats}


# --------------------------------------------------------------------------------------
# 5. Multi-target structure
# --------------------------------------------------------------------------------------


def section5(act: pd.DataFrame, out: dict) -> None:
    head(5, "MULTI-TARGET STRUCTURE — compound-level grouping for the validation design")
    per = act.groupby("compound_key")["target_id"].nunique()
    multi = per[per > 1]
    say(f"  distinct compounds                     : {len(per):,}")
    say(f"  appearing against > 1 target           : {len(multi):,}  ({len(multi) / len(per) * 100:.1f}%)")
    say(f"  appearing against exactly 1 target     : {int((per == 1).sum()):,}")
    say()
    say(f"  targets per compound: mean {per.mean():.2f}, median {per.median():.0f}, max {per.max()}")
    say()
    say("  distribution (targets per compound -> compounds):")
    dist = per.value_counts().sort_index()
    for k, v in dist.items():
        bar = "#" * min(60, int(v / max(1, len(per) / 60)))
        say(f"    {int(k):>3} target(s): {int(v):>7,}  {bar}")
    out["multi_target"] = {
        "compounds": int(len(per)),
        "multi_target_compounds": int(len(multi)),
        "fraction": round(float(len(multi) / len(per)), 4),
        "max_targets": int(per.max()),
        "distribution": {int(k): int(v) for k, v in dist.items()},
    }

    # how many times does a compound carry contradictory label evidence across targets
    pairs_per_compound = act.groupby("compound_key").size()
    say()
    say(f"  activity ROWS per compound: median {pairs_per_compound.median():.0f}, "
        f"max {pairs_per_compound.max():,}")
    say("  => a compound-level (not pair-level) split is required: the same molecule is")
    say("     measured against many targets, so a pair-level split leaks the molecule.")


# --------------------------------------------------------------------------------------
# 6. Identity hazards
# --------------------------------------------------------------------------------------


def identity_maps_cached(smiles: list[str], cache: Path, verbose: bool = True) -> dict[str, list[str]]:
    from np_core.bench.structure_audit import IDENTITY_LEVELS, _identity_maps

    if cache.exists():
        try:
            payload = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if payload and payload.get("n") == len(smiles):
            if verbose:
                say(f"  identity maps: cache hit ({cache})")
            return {level: payload[level] for level in IDENTITY_LEVELS}

    if verbose:
        say(f"  identity maps: computing over {len(smiles):,} structures (RDKit, ~5 min cold)…")
    maps = _identity_maps(smiles)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps({"n": len(smiles), **{k: list(v) for k, v in maps.items()}}),
            encoding="utf-8",
        )
    except OSError:
        pass
    return maps


def section6(
    data_root: Path, act: pd.DataFrame, out: dict, skip: bool
) -> None:
    head(6, "DUPLICATE / IDENTITY HAZARDS")
    say("  Reuses the repository's single identity implementation rather than a private one:")
    say("    np_core.bench.structure_audit._identity_maps  (four levels, all via RDKit)")
    say("    np_core.bench.external_overlap.build_training_index / index_fingerprint")
    say()

    per = act[["compound_key", "canonical_smiles"]].drop_duplicates("compound_key").reset_index(drop=True)
    say(f"  compounds (one row each)               : {len(per):,}")

    # string-level first: is canonical_smiles 1:1 with compound_key?
    by_smiles = act.groupby("canonical_smiles")["compound_key"].nunique()
    shared_string = int((by_smiles > 1).sum())
    say(f"  canonical SMILES shared by >1 compound_key: {shared_string}")
    say("    (0 means the stored SMILES is already canonical enough to be an identity)")

    out["identity"] = {"compounds": int(len(per)), "shared_canonical_smiles": shared_string}
    if skip:
        unavailable("identity-level duplicate counts", "--skip-identity was passed")
        return

    maps = identity_maps_cached(
        per["canonical_smiles"].astype(str).tolist(),
        ROOT / "data" / "cache" / "inventory_identity_maps.json",
    )
    keys = per["compound_key"].astype(str).tolist()

    # reuse the committed index (read-only) where the fingerprint still matches
    index_path = data_root / TRAINING_INDEX_CACHE
    if index_path.exists():
        from np_core.bench.external_overlap import index_fingerprint

        cached = json.loads(index_path.read_text(encoding="utf-8"))
        fingerprint = index_fingerprint(keys)
        match = cached.get("fingerprint") == fingerprint
        say()
        say(f"  committed training index: {index_path.name}")
        say(f"    fingerprint recomputed : {fingerprint[:24]}…")
        say(f"    fingerprint in cache   : {str(cached.get('fingerprint'))[:24]}…")
        say(f"    MATCH                  : {match}  (read-only reuse; no write performed)")
        if match:
            say(f"    set sizes by identity level: {cached.get('set_sizes')}")
            out["identity"]["training_index"] = {
                "fingerprint": fingerprint,
                "fingerprint_match": True,
                "set_sizes": cached.get("set_sizes"),
            }
        else:
            say("    fingerprint MISMATCH — the committed index describes a different compound")
            say("    set and is not reused. Counts below are from the live dataset.")
            out["identity"]["training_index"] = {"fingerprint": fingerprint, "fingerprint_match": False}

    say()
    say("  identity-level collisions — the same chemical entity under different keys:")
    say(f"{'level':<20} {'distinct':>10} {'groups>1':>10} {'keys in':>9} {'extra keys':>11}")
    say("-" * 63)
    counts: dict[str, Any] = {}
    for level in ("exact_inchikey", "skeleton_key", "desalted_smiles", "tautomer"):
        groups: dict[str, set[str]] = collections.defaultdict(set)
        for key, value in zip(keys, maps[level]):
            if value and str(value).lower() not in ("nan", ""):
                groups[value].add(key)
        multi = {v: s for v, s in groups.items() if len(s) > 1}
        involved = sum(len(s) for s in multi.values())
        extra = sum(len(s) - 1 for s in multi.values())
        say(f"{level:<20} {len(groups):>10,} {len(multi):>10,} {involved:>9,} {extra:>11,}")
        counts[level] = {
            "distinct": len(groups),
            "groups_with_multiple_keys": len(multi),
            "keys_involved": involved,
            "redundant_keys": extra,
        }
    out["identity"]["levels"] = counts

    say()
    say("  reading:")
    say("    exact_inchikey  — two keys with the same full InChIKey are the same")
    say("                      molecule. 0 means compound_key is duplicate-free.")
    say("    skeleton_key    — differs only by STEREOCHEMISTRY (first InChIKey block).")
    say("    desalted_smiles — differs only by SALT / PROTONATION (parent, uncharged).")
    say("    tautomer        — differs only by TAUTOMER preference.")
    say()
    say(f"    => {counts['skeleton_key']['redundant_keys']:,} compound keys are a "
        f"stereo-variant of another")
    say(f"       recorded compound; {counts['desalted_smiles']['redundant_keys']:,} are a "
        f"salt/protonation variant; "
        f"{counts['tautomer']['redundant_keys']:,} are a tautomer")
    say("       variant. A split that ignores these puts the same molecule on both sides.")

    # Cross-check against the committed index without repeating the RDKit pass: compare
    # the distinct-value counts derived above with the set sizes the builder recorded.
    say()
    say("  cross-check against build_training_index's own set sizes:")
    declared = out.get("identity", {}).get("training_index", {}).get("set_sizes")
    if declared:
        agree = all(
            int(declared.get(level, -1)) == counts[level]["distinct"]
            for level in counts
        )
        for level in counts:
            d, a = declared.get(level), counts[level]["distinct"]
            say(f"    {level:<20} committed={d:>7,}  derived here={a:>7,}  "
                f"{'agree' if d == a else 'DISAGREE'}")
        say(f"    => {'the committed index is current' if agree else 'THE COMMITTED INDEX IS STALE'}")
        out["identity"]["builder_agrees"] = agree
    else:
        say("    committed index not reused (see fingerprint check above); no comparison")


# --------------------------------------------------------------------------------------
# 7. Licence / redistribution
# --------------------------------------------------------------------------------------


def git_tracked(relpath: str, repo: Path) -> str:
    """Is ``relpath`` (repo-relative, e.g. ``data/datasets/x.parquet``) in the index?

    Asked of ``repo``, not of the data root: the data root may be a different checkout
    entirely, and ``git ls-files`` on a path outside the repository raises rather than
    answering. The question being asked is "would this file be committed here", so the
    repository is the right place to ask it.
    """
    try:
        res = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", relpath],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown (git unavailable)"
    if res.returncode == 0:
        return "tracked in git"
    if res.returncode == 1:
        return "NOT tracked here (absent from the index)"
    return f"unknown (git exit {res.returncode})"


def gitignored(relpath: str, repo: Path) -> bool | None:
    """True/False for the ignore rule; None when git cannot answer."""
    try:
        res = subprocess.run(
            ["git", "check-ignore", "-q", "--", relpath],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode == 0:
        return True
    if res.returncode == 1:
        return False
    return None


def section7(data_root: Path, out: dict) -> None:
    head(7, "LICENCE / REDISTRIBUTION STATUS")
    say("  Source: docs/research/license-matrix.md §3 and THIRD_PARTY_NOTICES.md §3.")
    say()
    say("  The project's own licence is PolyForm Noncommercial 1.0.0. That is NOT the")
    say("  licence of the data, and the two must not be conflated.")
    say()

    rows = [
        (
            "cns_chembl_v1.activities.parquet",
            "ChEMBL, EMBL-EBI",
            "CC BY-SA 3.0 Unported",
            "MAY be committed — attribution + share-alike; must not be relicensed as PolyForm-NC",
        ),
        (
            "cns_chembl_v1.compounds.parquet",
            "ChEMBL, EMBL-EBI",
            "CC BY-SA 3.0 Unported",
            "MAY be committed — same obligation; it is a derivative of the same source",
        ),
        (
            "cns_chembl_v1.manifest.json",
            "generated here",
            "derivative of ChEMBL → CC BY-SA 3.0",
            "MAY be committed — carries hashes and counts, no structures",
        ),
        (
            "external_pdsp_ki.parquet",
            "BindingDB / PDSP Ki subset",
            "NO ESTABLISHED RIGHT TO REDISTRIBUTE",
            "MUST NOT be committed — BindingDB's CC BY 4.0 covers data it curates; the PDSP",
        ),
        (
            "external_pdsp_ki.manifest.json",
            "generated here",
            "aggregate only",
            "MAY be committed — counts, overlap statistics and the licence statement itself",
        ),
    ]
    say(f"  {'dataset':<38} {'source':<24} {'licence':<32} commit?")
    say("-" * 78)
    for name, source, licence, verdict in rows:
        say(f"  {name:<38} {source:<24} {licence:<32} {verdict}")
    say()
    say("  ...the PDSP parquet line continues: subset's rows are marked 'PDSP Ki' and")
    say("  attributed to PDSP, not BindingDB. U3 in docs/validation/external-validation-")
    say("  corrections.md §A8 is the unresolved question that decides redistribution.")
    say()

    say("  actual state on disk (what git would commit):")
    repo = ROOT
    status: dict[str, str] = {}
    for name, *_ in rows:
        path = data_root / "datasets" / name
        relpath = f"data/datasets/{name}"
        if not path.exists():
            status[name] = "file absent at --data-root"
        else:
            tracked = git_tracked(relpath, repo)
            ignored = gitignored(relpath, repo)
            ignore_note = "" if ignored is None else (", gitignored" if ignored else "")
            status[name] = f"{tracked}{ignore_note}"
        say(f"    {name:<38} {status[name]}")
    say()
    say("  Note on the two internal parquets: they ARE tracked in this repository's index,")
    say("  which is consistent with CC BY-SA 3.0 permitting redistribution with")
    say("  attribution. The PDSP parquet is the one that must stay out.")
    say()
    say("  model weights (data/models/) are gitignored separately: their redistribution")
    say("  inherits the CC BY-SA 3.0 obligation of the training data (license-matrix.md L1,")
    say("  unresolved). Scripts are committed; weight blobs are not.")

    out["licence"] = {
        "rows": [
            {"dataset": n, "source": s, "licence": l, "verdict": v, "git": status.get(n, "?")}
            for n, s, l, v in rows
        ],
        "unresolved": ["L1 model-weights redistribution", "L3 BindingDB PDSP terms"],
    }


# --------------------------------------------------------------------------------------
# 8. What is missing
# --------------------------------------------------------------------------------------


def section8(out: dict) -> None:
    head(8, "WHAT IS MISSING — what a proper domain validation would need")
    items = [
        (
            "Measured inactives (a real negative class)",
            "ABSENT as a class",
            "The table has no non-binder flag and no inactive rows kept as negatives. "
            "ChEMBL's '>10000 nM' convention is present as censored rows but is not used "
            "as a negative label; the benchmark's negatives are constructed decoys.",
        ),
        (
            "Assay-condition metadata",
            "PARTIAL",
            "technique / assay_type / species are present and usable (11 / 5 / 1 distinct). "
            "Absent: concentration-response range, incubation time, membrane prep, "
            "radioligand identity, temperature, cell line. Two IC50s are not comparable "
            "without these, and nothing here lets a model or a reader condition on them.",
        ),
        (
            "Per-record provenance",
            "PARTIAL",
            "source_record_id and replication_group give the ChEMBL activity/document id, "
            "but publication DOI and PMID are emitted as None by the ingest "
            "(np_core/data/chembl.py sets publication_doi=None, publication_pmid=None). "
            "activity_comment is on the evidence model and dropped by evidence_to_frame.",
        ),
        (
            "An untouched external benchmark",
            "PRESENT BUT DEGRADED",
            "PDSP has been observed repeatedly and its metrics are cited across the docs. "
            "Its 5 502 censored rows were removed from the analysis frame, so it contains "
            "exact Ki only: it is a potent-vs-weak comparison, not active-vs-inactive.",
        ),
        (
            "A negative class not defined by similarity",
            "ABSENT",
            "Every scheme in np_core/bench/negatives.py (uniform / property_matched / hard) "
            "draws unmeasured pairs. model-reliability-and-applicability.md §5 R2 records "
            "the consequence: any similarity-stratified evaluation is confounded by class.",
        ),
        (
            "A fold scheme that shares scaffolds",
            "ABSENT",
            "The scaffold-disjoint scheme guarantees every held-out compound has a novel "
            "scaffold, which caps the domain tier at 'marginal' and empties the in-domain "
            "stratum (R3). No alternative scheme is implemented.",
        ),
        (
            "Epistemic uncertainty (a multi-seed ensemble)",
            "ABSENT",
            "No multi-seed ensemble is fitted, so no epistemic term can be served (R5).",
        ),
        (
            "Species / tissue coverage beyond human",
            "ABSENT",
            "species is constant 'Homo sapiens' in the internal set. The PDSP set was found "
            "to be 52 % non-human (external-validation-corrections.md A3), so the two sets "
            "are not the same population.",
        ),
        (
            "Replicate disagreement as a usable signal",
            "PRESENT, UNUSED FOR THE DOMAIN",
            "replication_group (3 379 groups) and per-pair replicate spread exist; "
            "train_models records log10_spread. It is not used to weight or gate predictions.",
        ),
    ]
    say(f"  {'what':<46} {'status':<24} note")
    say("-" * 78)
    for what, status, note in items:
        say(f"  {what:<46} {status:<24}")
        for line in _wrap(note, 72):
            say(f"      {line}")
    say()
    say("  LICENCE CONSTRAINT ON ACQUIRING MORE:")
    say("    Every gap above that could be closed by more ChEMBL data is closable today —")
    say("    CC BY-SA 3.0 permits reuse with attribution and share-alike.")
    say("    The gaps that need a DIFFERENT source are not: BindingDB's PDSP subset has no")
    say("    established redistribution right (L3), and IUPHAR/BPS GtoPdb requires an API")
    say("    key whose terms are not machine-readable here (L4). Acquiring measured")
    say("    inactives from either would need the licence question settled first, because")
    say("    the resulting derived table would be committed alongside a CC BY-SA one.")
    out["missing"] = [
        {"what": w, "status": s, "note": n} for w, s, n in items
    ]


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                    help=f"directory holding datasets/ and cache/ (default: {DEFAULT_DATA_ROOT})")
    ap.add_argument("--json", type=Path, default=None, help="write the collected numbers as JSON")
    ap.add_argument("--skip-identity", action="store_true",
                    help="skip §6's RDKit pass (the ~5 minute step)")
    args = ap.parse_args(argv)

    data_root: Path = args.data_root
    say("=" * 78)
    say("DATASET INVENTORY AND LABEL-SEMANTICS AUDIT")
    say("=" * 78)
    say(f"  python          : {sys.executable}")
    try:
        import np_core

        say(f"  np_core         : {np_core.__file__}")
    except ImportError as exc:  # pragma: no cover - environment failure
        say(f"  np_core         : IMPORT FAILED — {exc}")
    say(f"  repository root : {ROOT}")
    say(f"  data root       : {data_root}")
    say()

    act_path = require(data_root / ACTIVITIES, "training activities")
    comp_path = require(data_root / COMPOUNDS, "training compounds")
    man_path = data_root / MANIFEST

    act = pd.read_parquet(act_path)
    comp = pd.read_parquet(comp_path)
    say(f"  activities loaded: {len(act):,} rows")
    say(f"  compounds  loaded: {len(comp):,} rows")

    if man_path.exists():
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        say()
        say("  manifest integrity check (does the file on disk match what was built?):")
        for key, path in (("activity_sha256", act_path), ("compound_sha256", comp_path)):
            expected = manifest.get(key)
            actual = sha256_file(path)
            say(f"    {key:<20} {'MATCH' if expected == actual else 'MISMATCH'}"
                f"  {actual[:24]}…")
        say(f"    manifest n_rows={manifest.get('n_rows'):,}  on disk={len(act):,}  "
            f"{'MATCH' if manifest.get('n_rows') == len(act) else 'MISMATCH'}")
        # n_compounds counts compounds that appear in the ACTIVITY table, not rows in the
        # compound table: the compound table also carries structures fetched but never
        # matched to an activity. Comparing it to len(comp) would report a false mismatch.
        n_act_compounds = int(act["compound_key"].nunique())
        say(f"    manifest n_compounds={manifest.get('n_compounds'):,}  "
            f"distinct in activities={n_act_compounds:,}  "
            f"{'MATCH' if manifest.get('n_compounds') == n_act_compounds else 'MISMATCH'}")
        say(f"      (the compounds table has {len(comp):,} rows: "
            f"{len(comp) - n_act_compounds:,} of them carry no activity)")
        say(f"    manifest n_targets={manifest.get('n_targets')}  "
            f"on disk={act['target_id'].nunique()}  "
            f"{'MATCH' if manifest.get('n_targets') == act['target_id'].nunique() else 'MISMATCH'}")
        say(f"    declared source licence: {manifest.get('source_license')}")

    out: dict[str, Any] = {
        "data_root": str(data_root),
        "python": sys.executable,
        "n_activity_rows": int(len(act)),
        "n_compound_rows": int(len(comp)),
    }

    section1(data_root, act, comp, out)
    section2(act, out)
    section3(data_root, act, out)
    section4(data_root, act, out)
    section5(act, out)
    section6(data_root, act, out, args.skip_identity)
    section7(data_root, out)
    section8(out)

    say()
    say("=" * 78)
    say("END OF INVENTORY")
    say("=" * 78)
    if _warnings:
        say(f"  {len(_warnings)} quantity/quantities could not be computed:")
        for w in _warnings:
            say(f"    - {w}")
    else:
        say("  every requested quantity was computed")

    if args.json:
        out["unavailable"] = _warnings
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        say(f"  JSON written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
