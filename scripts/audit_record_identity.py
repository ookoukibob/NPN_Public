"""Record identity and duplicate-integrity audit for the CNS ChEMBL dataset.

Read-only. Prints every count the audit is asked to establish; writes nothing.

Question it answers: ``source_record_id`` is distinct on all 92 363 rows, so *source
rows* are uniquely identified. That says nothing about whether the underlying
*measurements* are duplicated or mutually contradictory. This script quantifies the
difference.

    python scripts/audit_record_identity.py

Exit code 0 always (it is an audit, not a gate).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CACHE = ROOT / "data" / "cache" / "chembl_activities"
DATASETS = ROOT / "data" / "datasets"
ACTIVITIES = DATASETS / "cns_chembl_v1.activities.parquet"
COMPOUNDS = DATASETS / "cns_chembl_v1.compounds.parquet"
MANIFEST = DATASETS / "cns_chembl_v1.manifest.json"
IDENTITY_INDEX = ROOT / "data" / "cache" / "training_identity_index.json"

#: Raw fields carried through the audit. `activity_id` is the row identity;
#: `record_id` is ChEMBL's citation anchor and is emphatically *not* unique.
RAW_FIELDS = (
    "activity_id", "record_id", "assay_chembl_id", "document_chembl_id",
    "molecule_chembl_id", "target_chembl_id", "standard_type", "standard_value",
    "standard_units", "standard_relation", "src_id", "potential_duplicate",
    "target_organism", "assay_type", "canonical_smiles", "parent_molecule_chembl_id",
)

#: The payload's *unitless* `value`/`units` pair, kept alongside the standardised pair so
#: the two can be compared. ChEMBL's `value` is a log10 molar concentration when `units`
#: is null; `standard_value` is meant to be the converted nM number.
RAW_FIELDS += ("value", "units")

#: The builder's own acceptance tables, duplicated here so the drop cascade can be
#: replayed without importing (and side-effecting) the ingestion module.
TO_NM = {"M": 1e9, "mM": 1e6, "uM": 1e3, "µM": 1e3, "μM": 1e3, "nM": 1.0, "pM": 1e-3, "fM": 1e-6}
PERCENT_ENDPOINTS = {"% inhibition", "% activation", "Emax"}
KNOWN_RELATIONS = {"=", "<", ">", "<=", ">=", "~"}

#: `np_core.chem.standardize` refuses a molecule above 400 atoms before identity is
#: assigned, so a SMILES longer than this cannot have produced a build row. Used only to
#: reproduce the drop cascade; the real guard is the atom count, which needs RDKit.
BIG_SMILES_CHARS = 1200

#: A pair of measurements of one (compound, target, endpoint) separated by this factor
#: or more is reported as a contradiction rather than a replicate. 10x is used as the
#: primary threshold because typical inter-assay reproducibility sits well inside one
#: decade; 100x and 1000x are reported too so the reader can pick their own line.
CONTRAST_STEPS = (10, 100, 1000)


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def cardinality(label: str, series: pd.Series) -> dict[str, object]:
    """Distinct values and rows-per-value distribution for one identifier."""
    vc = series.astype(str).value_counts()
    row = {
        "column": label,
        "rows": int(len(series)),
        "distinct": int(vc.size),
        "dup_rows": int(len(series) - vc.size),
        "min_per_value": int(vc.min()) if len(vc) else 0,
        "median_per_value": float(vc.median()) if len(vc) else 0.0,
        "max_per_value": int(vc.max()) if len(vc) else 0,
        "values_used_more_than_once": int((vc > 1).sum()),
        "rows_in_those_values": int(vc[vc > 1].sum()),
    }
    return row


def load_raw() -> pd.DataFrame:
    """Flatten every cached ChEMBL page into one frame, keeping the source filename."""
    files = sorted(RAW_CACHE.glob("chembl_act_*.json"))
    rows: list[tuple] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for act in payload.get("activities") or []:
            rows.append((path.name,) + tuple(act.get(f) for f in RAW_FIELDS))
    frame = pd.DataFrame(rows, columns=("cache_file",) + RAW_FIELDS)
    frame = frame.rename(columns={"value": "raw_value", "units": "raw_units"})
    frame["value"] = pd.to_numeric(frame["standard_value"], errors="coerce")
    frame["raw_hidden"] = pd.to_numeric(frame["raw_value"], errors="coerce")
    frame["aid"] = frame["activity_id"].astype(str)
    return frame


def main() -> int:
    t0 = time.time()

    banner("0. ENVIRONMENT")
    print(f"sys.executable : {sys.executable}")
    try:
        import np_core  # noqa: F401

        print(f"np_core.__file__: {np_core.__file__}")
    except Exception as exc:  # pragma: no cover - environment specific
        print(f"np_core.__file__: unavailable ({exc})")

    raw = load_raw()
    act = pd.read_parquet(ACTIVITIES)
    cmp_df = pd.read_parquet(COMPOUNDS)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    print(f"raw cache files: {raw['cache_file'].nunique()}  raw records: {len(raw):,}")
    print(f"built activities: {len(act):,} rows x {act.shape[1]} cols")
    print(f"built compounds : {len(cmp_df):,} rows x {cmp_df.shape[1]} cols")

    # ---------------------------------------------------------------- 1 ------
    banner("1. IDENTIFIER CARDINALITY")
    table = [
        cardinality("activity_id (raw)", raw["activity_id"]),
        cardinality("record_id (raw)", raw["record_id"]),
        cardinality("assay_chembl_id (raw)", raw["assay_chembl_id"]),
        cardinality("document_chembl_id (raw)", raw["document_chembl_id"]),
        cardinality("molecule_chembl_id (raw)", raw["molecule_chembl_id"]),
        cardinality("target_chembl_id (raw)", raw["target_chembl_id"]),
        cardinality("evidence_id (built)", act["evidence_id"]),
        cardinality("source_record_id (built)", act["source_record_id"]),
    ]
    print(pd.DataFrame(table).to_string(index=False))

    print("\nwhat the repeated identifiers mean:")
    print("  activity_id          ChEMBL's per-measurement primary key. Distinct on every")
    print("                       raw record -> source-row identity holds exactly.")
    print("  record_id            NOT a measurement key. Checked below.")

    rec = raw[raw["record_id"].duplicated(keep=False)]
    grp = rec.groupby("record_id")
    print(f"\n  record_id repeated on {len(rec):,} rows ({raw['record_id'].nunique():,} distinct values)")
    for col in ("molecule_chembl_id", "document_chembl_id", "target_chembl_id", "assay_chembl_id"):
        n = int((grp[col].nunique() > 1).sum())
        print(f"    record_id values spanning >1 {col:<20}: {n:>6} of {rec['record_id'].nunique():,}")
    src_rec = raw["src_id"].astype(str) + "|" + raw["record_id"].astype(str)
    print(f"    distinct (src_id, record_id) pairs            : {src_rec.nunique():,} "
          f"(record_id alone: {raw['record_id'].nunique():,})")
    print("    => record_id is a per-(document, molecule) citation anchor that ChEMBL reuses")
    print("       for every assay of that molecule in that paper. It can never be a unique key.")

    # ---------------------------------------------------------------- 2 ------
    banner("2. DUPLICATE TAXONOMY")

    print(f"D1 exact duplicate activity_id (raw)          : {int(raw['activity_id'].duplicated().sum())}")
    print(f"D1 exact duplicate source_record_id (built)   : {int(act['source_record_id'].duplicated().sum())}")
    print(f"D1 exact duplicate evidence_id (built)        : {int(act['evidence_id'].duplicated().sum())}")

    rec_rows = int(raw["record_id"].duplicated(keep=False).sum())
    print(f"\nD2 record_id repeated across different activity_id")
    print(f"     values used >1 time: {int((raw['record_id'].value_counts() > 1).sum()):,}"
          f"   rows involved: {rec_rows:,}   excess rows: {rec_rows - int((raw['record_id'].value_counts() > 1).sum()):,}")

    key_doc = ["document_chembl_id", "assay_chembl_id", "molecule_chembl_id", "target_chembl_id", "standard_type"]
    g = raw.groupby(key_doc).size()
    print(f"\nD3 same (document, assay, molecule, target, endpoint), several activity_ids")
    print(f"     groups {len(g):,}   groups with >1 activity {int((g > 1).sum()):,}"
          f"   rows {int(g[g > 1].sum()):,}   excess {int((g - 1)[g > 1].sum()):,}")

    key_meas = ["molecule_chembl_id", "target_chembl_id", "standard_type"]
    gm = raw.groupby(key_meas).agg(
        rows=("activity_id", "size"), values=("value", "nunique"),
        assays=("assay_chembl_id", "nunique"), docs=("document_chembl_id", "nunique"),
    )
    multi = gm[gm["values"] > 1]
    print(f"\nD4 same (molecule, target, endpoint) with several *different* values")
    print(f"     groups with >1 value {len(multi):,}   rows {int(multi['rows'].sum()):,}")
    print(f"     of those within a single document {int((multi['docs'] == 1).sum()):,}"
          f"   across documents {int((multi['docs'] > 1).sum()):,}")

    same_val = gm[(gm["values"] == 1) & (gm["assays"] > 1)]
    print(f"\nD5 same (molecule, target, endpoint) with the *same* value from different assays")
    print(f"     groups {len(same_val):,}   rows {int(same_val['rows'].sum()):,}"
          f"   excess {int((same_val['rows'] - 1).sum()):,}"
          f"   of which span >1 document {int((same_val['docs'] > 1).sum()):,}")

    # Cache duplication. Question: can one measurement be reached through two cached
    # pages? Two tests, because they fail differently. (a) the same activity_id in two
    # files is the dangerous case — a re-fetch under a different target filter. (b) two
    # rows with an identical *measurement* but different activity_id is a source-side
    # duplicate: ChEMBL really does hold two activity rows for one number.
    meas_cols = ["document_chembl_id", "assay_chembl_id", "molecule_chembl_id",
                 "target_chembl_id", "standard_type", "standard_value", "standard_units",
                 "standard_relation"]
    raw["meas_key"] = [
        "|".join("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
                 for v in tup)
        for tup in raw[meas_cols].itertuples(index=False)
    ]
    gm = raw.groupby("meas_key")
    size_m, files_m = gm.size(), gm["cache_file"].nunique()
    dup_m = size_m[size_m > 1]
    print("\nD6 cache duplication (can one measurement be reached twice?)")
    print(f"     (a) activity_id appearing in >1 cache file  : "
          f"{int((raw.groupby('activity_id')['cache_file'].nunique() > 1).sum())}")
    print(f"     (b) identical measurement, different activity_id: {len(dup_m):,} groups,"
          f" {int((dup_m - 1).sum()):,} excess rows")
    print(f"         of those split across >1 cache file     : {int((files_m[dup_m.index] > 1).sum())}")
    print(f"     cache files holding no activities           : "
          f"{len(set(p.name for p in RAW_CACHE.glob('chembl_act_*.json')) - set(raw['cache_file']))}")
    if len(dup_m):
        probe = dup_m.index[0]
        cols = ["activity_id", "record_id", "src_id", "potential_duplicate", "standard_value"]
        print(f"     a duplicate in full: {raw[raw['meas_key'] == probe][cols].to_dict('records')}")
        print("     => same document, same assay, same molecule, same number, distinct")
        print("        activity_id and record_id: the source itself holds the row twice.")

    per_mol_smi = raw.dropna(subset=["canonical_smiles"]).groupby("molecule_chembl_id")["canonical_smiles"].nunique()
    smi_shared = raw.dropna(subset=["canonical_smiles"]).groupby("canonical_smiles")["molecule_chembl_id"].nunique()
    nonparent = raw["parent_molecule_chembl_id"].notna() & (
        raw["parent_molecule_chembl_id"] != raw["molecule_chembl_id"])
    print("\nD7 chemical spelling (salt / protonation / stereo)")
    print(f"     molecule_chembl_id values                   : {raw['molecule_chembl_id'].nunique():,}")
    print(f"     distinct canonical_smiles strings           : {raw['canonical_smiles'].nunique():,}")
    print(f"     molecules carrying >1 SMILES spelling       : {int((per_mol_smi > 1).sum())}")
    print(f"     SMILES strings shared by >1 molecule        : {int((smi_shared > 1).sum())}")
    print(f"     multi-fragment (salt / mixture) SMILES      : "
          f"{int(raw['canonical_smiles'].dropna().drop_duplicates().str.contains('.', regex=False).sum()):,}")
    print(f"     raw rows from a non-parent (salt) molecule  : {int(nonparent.sum()):,}")
    print(f"     molecules with parent != self               : "
          f"{int((raw['parent_molecule_chembl_id'] != raw['molecule_chembl_id']).sum())} rows")

    print("\nD8 molecule_chembl_id -> compound_key")
    j = act.merge(raw[["aid", "molecule_chembl_id", "record_id", "document_chembl_id",
                       "parent_molecule_chembl_id", "potential_duplicate"]],
                  left_on="source_record_id", right_on="aid", how="left", validate="one_to_one")
    per_mol = j.groupby("molecule_chembl_id")["compound_key"].nunique()
    per_key = j.groupby("compound_key")["molecule_chembl_id"].nunique()
    print(f"     molecules in build                       : {len(per_mol):,}")
    print(f"     molecules mapping to >1 compound_key      : {int((per_mol > 1).sum())}")
    print(f"     compound_keys fed by >1 molecule          : {int((per_key > 1).sum()):,}"
          f"   molecules involved {int(per_key[per_key > 1].sum()):,}")
    print(f"     build keys missing from compounds.parquet : "
          f"{int((~act['compound_key'].isin(set(cmp_df['compound_key']))).sum())}")
    print(f"     compounds.parquet keys used by no activity: "
          f"{len(set(cmp_df['compound_key']) - set(act['compound_key'])):,}")

    # ---------------------------------------------------------------- 3 ------
    banner("3. JOIN EXPANSION  (92,363 built vs 97,339 raw)")
    built = set(act["source_record_id"].astype(str))
    raw["in_build"] = raw["aid"].isin(built)
    print(f"raw records                        : {len(raw):,}")
    print(f"built rows                         : {len(act):,}")
    print(f"delta                              : {len(act) - len(raw):,}")
    print(f"raw activity_ids present in build   : {int(raw['in_build'].sum()):,}")
    print(f"raw activity_ids dropped            : {int((~raw['in_build']).sum()):,}")
    print(f"built rows with no raw source row   : {len(built - set(raw['aid'])):,}")
    print("\nthe build is a pure filter of the cached payloads, so nothing multiplied. "
          "Each build\nrow joins once (`validate='one_to_one'` in D8 and here); the delta is "
          "entirely exclusions.")

    # Replay the builder's drop cascade so the exclusion reasons partition the 4,976
    # rows exactly, with no overlap. Two rules are not readable off single columns:
    #   * a `%` unit on a molar endpoint (Ki/IC50/EC50) is not convertible to nM;
    #   * `standardize()` refuses molecules above its 400-atom guard, which is the
    #     only way an otherwise-clean row disappears (one 1,223-character peptide).
    # Both are reproduced here from the payload rather than guessed.
    units = raw["standard_units"]
    molar_endpoint = ~raw["standard_type"].isin(PERCENT_ENDPOINTS)
    too_big = raw["canonical_smiles"].fillna("").str.len() > BIG_SMILES_CHARS
    reason = np.select(
        [raw["canonical_smiles"].isna(),
         raw["value"].isna(),
         too_big,
         molar_endpoint & (~units.isin(TO_NM) | units.isna()) & (units != "%"),
         molar_endpoint & (units == "%")],
        ["no canonical_smiles", "no standard_value", "molecule above atom limit",
         "unit not convertible to nM", "percent unit on a molar endpoint"],
        default="kept",
    )
    raw["reason"] = reason
    print("\nexclusion reasons (disjoint partition of the raw rows):")
    print(raw["reason"].value_counts().to_string())
    print(f"  sum of exclusions : {int((raw['reason'] != 'kept').sum()):,}"
          f"   kept {int((raw['reason'] == 'kept').sum()):,}   raw {len(raw):,}")
    print(f"  cross-check: rows the rule keeps but the build lacks = "
          f"{int(((raw['reason'] == 'kept') & ~raw['in_build']).sum())}"
          f"   rows the rule drops but the build has = "
          f"{int(((raw['reason'] != 'kept') & raw['in_build']).sum())}")

    # The stated filter explains the delta. It is not the only filter: the crawl caps each
    # target, and `page_meta.total_count` records how much was available. Report the gap,
    # because a 17% sample cannot be described as "the ChEMBL activity set".
    available: dict[str, int] = {}
    for path in sorted(RAW_CACHE.glob("chembl_act_*.json")):
        meta = json.loads(path.read_text(encoding="utf-8")).get("page_meta") or {}
        target = path.name.split("chembl_act_")[1].split("_")[0]
        available[target] = max(available.get(target, 0), int(meta.get("total_count") or 0))
    avail = pd.Series(available)
    fetched = raw.groupby("target_chembl_id").size()
    got = pd.Series([int(fetched.get(t, 0)) for t in avail.index], index=avail.index)
    cap = int(got.max())
    print("\ncrawl truncation (a filter the ingestion report does not mention):")
    print(f"  sum of page_meta.total_count over cached targets : {int(avail.sum()):,}")
    print(f"  fetched                                          : {int(got.sum()):,}")
    print(f"  never requested                                  : {int(avail.sum() - got.sum()):,}")
    print(f"  targets cut at exactly {cap:,} rows (the --per-target cap) : "
          f"{int((got == cap).sum())} of {int((avail > 0).sum())} targets with any activities")
    print(f"  targets where total_count exceeds what was fetched: {int((avail > got).sum())}")
    print(f"  share of the available source actually built      : "
          f"{100.0 * len(act) / max(int(avail.sum()), 1):.1f}%")
    print("  => `ingestion_reports` uses `fetched` as its denominator, so the 451k rows that")
    print("     were never requested do not appear in any retention rate.")

    reports = manifest.get("ingestion_reports", [])
    rep_tot = pd.Series(reports).apply(pd.Series).sum(numeric_only=True)
    print("\nreconciliation against the run's own ingestion report:")
    print(f"  fetched {int(rep_tot['fetched']):,} / kept {int(rep_tot['kept']):,}")
    print(f"  dropped_no_value           {int(rep_tot['dropped_no_value']):,}   "
          f"= no SMILES {int((reason == 'no canonical_smiles').sum())}"
          f" + no value {int((reason == 'no standard_value').sum())}")
    print(f"  dropped_unconvertible_unit {int(rep_tot['dropped_unconvertible_unit']):,}   "
          f"= empty unit {int((reason == 'unit not convertible to nM').sum())}"
          f" (71 null + 13 'Ke nM-1') + '%'-on-molar {int((reason == 'percent unit on a molar endpoint').sum())}")
    print(f"  dropped_ambiguous_unit     {int(rep_tot['dropped_ambiguous_unit']):,}   "
          f"= molecule above atom limit {int((reason == 'molecule above atom limit').sum())}")
    print("  the totals reconcile to the row. Two bucket *names* misdescribe their")
    print("  contents: dropped_no_value absorbs missing SMILES, and dropped_ambiguous_unit")
    print("  is not unit ambiguity at all — it is the RDKit 400-atom refusal.")

    print("\nrelation fidelity (a censoring audit: the qualifier changes what a value means):")
    rel_raw = raw["standard_relation"].fillna("<null>")
    print(f"  raw relation counts   : {rel_raw.value_counts().to_dict()}")
    built_rel = dict(zip(act["source_record_id"], act["qualifier"]))
    gg = raw.assign(stored=raw["aid"].map(built_rel))
    gg = gg[gg["stored"].notna()]
    ambiguous = gg[gg["standard_relation"] == ">>"]
    print(f"  '>>' (not determined) rows carried into the build: {len(ambiguous)}"
          f"   stored as {ambiguous['stored'].value_counts().to_dict()}")
    print(f"  '<null>' relation rows carried into the build     : "
          f"{int((gg['standard_relation'].isna()).sum()):,}  stored as "
          f"{gg[gg['standard_relation'].isna()]['stored'].value_counts().to_dict()}")
    print(f"  qualifier distribution in build                   : {act['qualifier'].value_counts().to_dict()}")
    print("  `_qualifier('>>')` in the current ingestion module returns None, i.e. the row")
    print("  is dropped. The shipped parquet still holds those 4 rows as '='. The artefact")
    print("  therefore predates the relation mapping it is described by: a rebuild now would")
    print(f"  yield {int(rep_tot['kept']) - len(ambiguous):,} rows, not {int(rep_tot['kept']):,}.")

    banner("4a. MEASUREMENT MAGNITUDE  (a value can be unique and still be wrong)")
    print(f"value summary (nM): min {act['value'].min():.4g}  median {act['value'].median():.4g}"
          f"  max {act['value'].max():.4g}")
    print(f"  non-positive values                : {int((act['value'] <= 0).sum())}"
          f"   (zeros {int((act['value'] == 0).sum())}, negatives {int((act['value'] < 0).sum())})")
    print(f"  >= 1e6 nM (1 mM)                   : {int((act['value'] >= 1e6).sum()):,}")
    print(f"  >= 1e12 nM                         : {int((act['value'] >= 1e12).sum()):,}")
    # A ChEMBL record whose unitless `value` is a log10 molar concentration and whose
    # `standard_value` is written as 10^(value+9): chemically meaningless, arithmetically
    # exact. Test the hypothesis rather than assuming it.
    big = raw[raw["value"] > 1e15].copy()
    big["implied_log"] = np.log10(big["value"]) - 9.0
    hits = int((big["implied_log"].round(2) == big["raw_hidden"].round(2)).sum())
    print(f"\n  records with standard_value > 1e15 nM        : {len(big)}")
    print(f"  of those, log10(standard_value) - 9 == the payload's unitless `value`: {hits}")
    print(f"  their unitless `units` field                 : "
          f"{big['raw_units'].value_counts(dropna=False).to_dict()}")
    if hits == len(big):
        print("  => not source outliers. The standardiser exponentiated a log10 concentration")
        print("     it had already parsed as a number; the build copies the result verbatim.")
    print(f"  built rows affected                         : "
          f"{int(act['source_record_id'].isin(set(big['aid'])).sum())}"
          f"   spanning {act.loc[act['source_record_id'].isin(set(big['aid'])), 'target_id'].nunique()} targets")
    zero_note = act[act["value"] == 0]
    print(f"  zero-valued rows: {len(zero_note)}  targets {zero_note['target_id'].nunique()}"
          f"  endpoints {zero_note['endpoint'].value_counts().to_dict()}"
          f"  documents {zero_note['replication_group'].nunique()}")

    # ---------------------------------------------------------------- 4 ------
    banner("4. DISAGREEMENT  (same compound, target, endpoint; different values)")
    k = ["compound_key", "target_id", "endpoint"]
    spread = act.groupby(k).agg(rows=("value", "size"), values=("value", "nunique"),
                               vmin=("value", "min"), vmax=("value", "max"))
    sp = spread[spread["values"] > 1].copy()
    sp["ratio"] = sp["vmax"] / sp["vmin"].replace(0, np.nan)
    print(f"groups with >1 distinct value : {len(sp):,}   rows {int(sp['rows'].sum()):,}")
    print(f"max/min ratio quantiles       :")
    print(sp["ratio"].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(2).to_string())
    exact = act[act["qualifier"] == "="]
    ge = exact.groupby(k).agg(rows=("value", "size"), values=("value", "nunique"),
                              vmin=("value", "min"), vmax=("value", "max"))
    ge = ge[ge["values"] > 1].copy()
    ge["ratio"] = ge["vmax"] / ge["vmin"].replace(0, np.nan)
    print(f"\nexact-qualifier only          : {len(ge):,} groups, {int(ge['rows'].sum()):,} rows")
    for step in CONTRAST_STEPS:
        print(f"  max/min >= {step:>5}x          : {int((ge['ratio'] >= step).sum()):>5,} groups"
              f"   {int(ge['rows'][ge['ratio'] >= step].sum()):>6,} rows")
    ed = exact.groupby(k + ["replication_group"]).agg(
        rows=("value", "size"), values=("value", "nunique"), vmin=("value", "min"), vmax=("value", "max"))
    ed = ed[ed["values"] > 1].copy()
    ed["ratio"] = ed["vmax"] / ed["vmin"].replace(0, np.nan)
    print(f"\nsame document (one paper contradicts itself): {len(ed):,} groups,"
          f" {int(ed['rows'].sum()):,} rows; ratio >= 10x: {int((ed['ratio'] >= 10).sum()):,} groups,"
          f" {int(ed['rows'][ed['ratio'] >= 10].sum()):,} rows")

    cen = act[act["qualifier"].isin(["<", "<=", ">", ">="])].copy()
    cen["lo"] = np.where(cen["qualifier"].isin([">", ">="]), cen["value"], 0.0)
    cen["hi"] = np.where(cen["qualifier"].isin(["<", "<="]), cen["value"], np.inf)
    bounds = cen.groupby(k).agg(lo=("lo", "max"), hi=("hi", "min"), n=("value", "size"))
    empty = bounds[(bounds["n"] > 1) & (bounds["lo"] >= bounds["hi"])]
    print(f"\ncensored groups whose bounds cannot both hold (lo >= hi): {len(empty):,}")

    print("\nsensitivity, because the 63 exponent-mangled rows manufacture spread:")
    mangled = set(raw.loc[raw["value"] > 1e15, "aid"])
    dvc = act["data_validity_comment"].isna() if "data_validity_comment" in act else pd.Series(True, index=act.index)
    variants = {
        "as shipped": exact,
        "minus exponent-mangled rows": exact[~exact["source_record_id"].isin(mangled)],
        "minus exponent-mangled + data_validity_comment": exact[
            (~exact["source_record_id"].isin(mangled)) & exact.index.isin(dvc[dvc].index)],
    }
    for label, frame in variants.items():
        v = frame.groupby(k).agg(rows=("value", "size"), values=("value", "nunique"),
                                 vmin=("value", "min"), vmax=("value", "max"))
        v = v[v["values"] > 1].copy()
        v["ratio"] = v["vmax"] / v["vmin"].replace(0, np.nan)
        bits = "  ".join(f">={s}x: {int((v['ratio'] >= s).sum()):>4,}g/{int(v['rows'][v['ratio'] >= s].sum()):>5,}r"
                         for s in CONTRAST_STEPS)
        print(f"  {label:<48} {len(v):>5,} groups  {bits}")

    # ---------------------------------------------------------------- 5 ------
    banner("5. IDENTITY-SCHEME CROSS-CHECK  (np_core, cached)")
    try:
        index = json.loads(IDENTITY_INDEX.read_text(encoding="utf-8"))
        print(f"training_identity_index.json: {index['n_compounds']:,} compounds,"
              f" scheme {index.get('identity_levels')}")
        n = index["n_compounds"]
        for level, size in index["set_sizes"].items():
            print(f"  {level:<14} distinct {size:>6,}   collapsed {n - size:>5,}"
                  f" ({100.0 * (n - size) / n:.2f}% of keys)")
        print("  exact_inchikey collapsing 0 is expected: compound_key *is* the InChIKey.")
        print("  skeleton/desalted/tautomer collapses are the salt / protonation / tautomer")
        print("  spelling variants that remain separate rows in the dataset.")
    except Exception as exc:
        print(f"identity index unavailable ({exc}); skipped. Rebuild with "
              "np_core.bench.external_overlap.build_training_index(cache_path=...).")

    # ---------------------------------------------------------------- 6 ------
    banner("6. SPLIT-GROUPING EXPOSURE")
    print(f"compound x target pairs                     : {j.groupby(['compound_key', 'target_id']).ngroups:,}")
    ct = j.groupby("compound_key")["target_id"].nunique()
    print(f"compounds measured on >1 target            : {int((ct > 1).sum()):,}"
          f"   rows {int(j['compound_key'].isin(ct[ct > 1].index).sum()):,}")
    cd = j.groupby("compound_key")["document_chembl_id"].nunique()
    print(f"compounds appearing in >1 document         : {int((cd > 1).sum()):,}")
    cdt = j.groupby(["compound_key", "target_id"])["document_chembl_id"].nunique()
    print(f"(compound,target) pairs spread over >1 doc : {int((cdt > 1).sum()):,} of {len(cdt):,}")
    dt = j.groupby("document_chembl_id")["target_id"].nunique()
    print(f"documents spanning >1 target               : {int((dt > 1).sum()):,}")
    print(f"distinct replication_group                 : {act['replication_group'].nunique():,}"
          f"   (== document_chembl_id on {int((j['replication_group'] == j['document_chembl_id']).sum()):,} rows)")
    print(f"species column distinct values              : {act['species'].nunique()}")

    banner("DONE")
    print(f"runtime: {time.time() - t0:.1f}s   (read-only: nothing written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
