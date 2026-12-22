"""External validation ingestion — BindingDB PDSP Ki subset.

Why this subset and not the full BindingDB dump
-----------------------------------------------
BindingDB is partly a ChEMBL mirror: its `BindingDB_ChEMBL_*` files are **328.82 MB** of
data drawn from ChEMBL, and the full `BindingDB_All_*` dump (566.75 MB) aggregates ChEMBL,
Patents and PubChem alongside its own curation. Validating against any of those would
re-measure the training source and call it independence.

The **PDSP Ki** subset (5.33 MB, 64.4 MB uncompressed TSV) is different: it is curated by
BindingDB from the NIMH Psychoactive Drug Screening Program's own assay programme, with
`Curation/DataSource = "PDSP Ki"`. PDSP is an independent experimental programme, not a
ChEMBL re-export. That is what makes it usable as external validation *if* the record-level
overlap audit in `scripts/audit_external_overlap.py` confirms independence — which it must,
because a compound can legitimately appear in both.

Licence
-------
Researched position (Phase 2.1, finding A8). BindingDB **does** publish terms; what it does not
do is say which of them covers this subset:

* BindingDB grants **CC BY 4.0** for data *it* curates, and inherits **CC BY-SA 3.0** for
  ChEMBL-derived data. Source: Liu et al., *Nucleic Acids Research* 53:D1633–D1644 (2025),
  doi:10.1093/nar/gkae1075; `info.jsp`; the download policy page. All agree on the structure of
  the split, and disagree on the exact CC version.
* Attribution is carried by the `Curation/DataSource` field. Every one of the 27 715 rows here
  is marked `PDSP Ki` — not `Curated from the literature by BindingDB`, not `ChEMBL`.
* The subset therefore contains **no ChEMBL-derived measurements**, so the ShareAlike
  obligation does not attach to it.
* But the paper's licence framework is **binary** (BindingDB-curated / ChEMBL) and **never
  addresses PDSP**, and BindingDB's own pages describe these rows as "drawn from PDSP Ki" and
  label them `Curated by PDSP Ki Database`.
* The file itself declares nothing: zero occurrences of `licen`, `creative commons`,
  `copyright`, `terms of use` or `public domain` in 67.5 MB, and no README.
* PDSP's own site has no terms page; it calls the database "in the public domain" in a
  descriptive paragraph and asks for an acknowledgement.

The decisive question — whether BindingDB considers PDSP rows covered by its CC BY 4.0 grant —
is unresolved. The consequence is enforced here: the raw archive, the extracted TSV **and the
converted parquet** stay out of version control, and only derived **aggregates** — counts,
overlap statistics, metrics — are committed. An aggregate is a re-expression of facts and
stays safe even if the question resolves unfavourably. See
`docs/research/license-matrix.md` L3.

Checksum
--------
The archive's MD5 is fetched from BindingDB's own `.md5` endpoint and verified before
extraction. A downloaded dataset whose integrity was not checked is a dataset of unknown
content.

    python scripts/ingest_external_pdsp.py            # download, verify, convert
    python scripts/ingest_external_pdsp.py --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

EXTERNAL = ROOT / "data" / "external"
DATASETS = ROOT / "data" / "datasets"

VERSION = "202611"
BASE = "https://www.bindingdb.org/rwd/bind/downloads"
ARCHIVE = f"BindingDB_PDSPKi_{VERSION}_tsv.zip"
ARCHIVE_URL = f"{BASE}/{ARCHIVE}"
MD5_URL = f"{BASE}/BindingDB_PDSPKi_{VERSION}_tsv.md5"

#: Columns we consume. Everything else is retained in the raw TSV but not modelled.
KEEP = [
    "BindingDB Reactant_set_id",
    "Ligand SMILES",
    "Ligand InChI Key",
    "BindingDB MonomerID",
    "Ligand Name",
    "Target Name",
    "Target Source Organism According to Curator or DataSource",
    "Ki (nM)",
    "IC50 (nM)",
    "Kd (nM)",
    "Curation/DataSource",
    "Article DOI",
    "PMID",
    "Date of publication",
    "Link to Ligand in BindingDB",
]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "np-core/0.1 (research; non-commercial)"})


def fetch_md5() -> str:
    r = SESSION.get(MD5_URL, timeout=60)
    r.raise_for_status()
    # the endpoint returns "<md5>  <filename>"
    return r.text.strip().split()[0].lower()


def download(archive: Path, *, refresh: bool = False) -> str:
    """Fetch the archive, returning its verified MD5."""
    expected = fetch_md5()
    if archive.exists() and not refresh:
        actual = hashlib.md5(archive.read_bytes()).hexdigest()
        if actual == expected:
            print(f"archive present and verified: {archive.name}")
            return expected
        print("archive present but stale; re-downloading")
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    with SESSION.get(ARCHIVE_URL, stream=True, timeout=600) as r:
        r.raise_for_status()
        tmp = archive.with_suffix(archive.suffix + ".part")
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        tmp.replace(archive)
    actual = hashlib.md5(archive.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(
            f"checksum mismatch: expected {expected}, got {actual}. Refusing to use an "
            "archive whose integrity cannot be verified."
        )
    print(f"downloaded and verified: {archive.name} (md5 {actual})")
    return actual


def extract(archive: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".tsv")]
        if not names:
            raise SystemExit(f"no TSV inside {archive.name}")
        target = dest / Path(names[0]).name
        if not target.exists():
            zf.extract(names[0], dest)
            # flatten if nested
            extracted = dest / names[0]
            if extracted != target:
                extracted.replace(target)
        return target


def classify_ki(series: pd.Series) -> pd.DataFrame:
    """Split the raw Ki column into exact, censored and unparseable observations.

    **This is the fix for finding A7.** The previous code filtered to numeric Ki first and
    then counted censored strings *on the filtered frame*, so the count was structurally
    zero and the log line "censored (non-numeric) Ki strings excluded: 0" was read as
    "this source has no censored values". It has **5 502** — 19.9 % of the file, all of the
    form ``>10000``, ``>70000`` or ``>60000``.

    Censored values are not missing data and not a nuisance: ``Ki > 10000 nM`` is a real
    measurement that says "weaker than 10 µM", which is exactly the direction that would
    support a *weak binder* label. Dropping them silently is a selection on the outcome.

    Policy, declared rather than implied: this evaluation uses **exact** Ki only, and the
    censored rows are counted and reported in the manifest so the loss is visible. They are
    *not* imputed to the threshold — that would fabricate precision the assay does not have,
    and would push every censored row into the weak-binder class on an assumption rather
    than a measurement.

    Returns a frame with ``ki_value`` (float, NaN for censored), ``ki_censored`` (bool) and
    ``ki_censor_relation`` / ``ki_censor_bound`` for the ones that were.
    """
    raw = series.astype(str).str.strip()
    out = pd.DataFrame(index=series.index)
    out["ki_raw"] = raw
    out["ki_value"] = pd.to_numeric(raw, errors="coerce")

    censor_pattern = r"^\s*([<>])\s*=?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*$"
    extracted = raw.str.extract(censor_pattern)
    out["ki_censor_relation"] = extracted[0]
    out["ki_censor_bound"] = pd.to_numeric(extracted[1], errors="coerce")
    out["ki_censored"] = out["ki_censor_relation"].notna() & out["ki_value"].isna()

    # Anything that is neither numeric nor a recognisable censoring expression is a genuine
    # parse failure, and must be counted separately from censoring: the two have different
    # causes and different remedies.
    out["ki_unparseable"] = (
        out["ki_value"].isna()
        & ~out["ki_censored"]
        & raw.ne("")
        & raw.str.lower().ne("nan")
    )
    out["ki_empty"] = raw.eq("") | raw.str.lower().eq("nan")
    return out


def to_evidence(
    tsv: Path, *, target_map: dict[str, str] | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert PDSP rows into the platform's evidence schema.

    Kept deliberately close to the source: no unit conversion beyond nM (the column is
    already nM) and no endpoint substitution. Censored values are **counted before any
    filtering** and excluded under the declared policy in :func:`classify_ki`.

    Returns the frame and the conversion accounting, so the manifest records what was
    dropped rather than only what survived.
    """
    from np_core.chem.standardize import standardize
    from np_core.evidence.model import compound_key

    df = pd.read_csv(tsv, sep="\t", dtype=str, low_memory=False)
    present = [c for c in KEEP if c in df.columns]
    df = df[present].copy()
    raw_rows = len(df)
    print(f"raw rows: {raw_rows:,}; columns kept: {len(present)}/{len(KEEP)}")

    # ---- endpoint selection: Ki only, censoring classified BEFORE filtering ---------
    ki = classify_ki(df["Ki (nM)"])
    accounting = {
        "raw_rows": int(raw_rows),
        "ki_exact_numeric": int(ki["ki_value"].notna().sum()),
        "ki_censored": int(ki["ki_censored"].sum()),
        "ki_unparseable": int(ki["ki_unparseable"].sum()),
        "ki_empty": int(ki["ki_empty"].sum()),
        "censor_relations": {
            str(k): int(v)
            for k, v in ki.loc[ki["ki_censored"], "ki_censor_relation"].value_counts().items()
        },
        "censor_bounds": {
            str(k): int(v)
            for k, v in ki.loc[ki["ki_censored"], "ki_censor_bound"].value_counts().items()
        },
        "policy": (
            "exact numeric Ki only; censored (e.g. '>10000') rows are counted and excluded, "
            "not imputed to the bound, because imputing would convert a lower limit into a "
            "point measurement and would place every censored row in the weak-binder class "
            "on an assumption"
        ),
    }
    print(
        f"Ki accounting: exact={accounting['ki_exact_numeric']:,} "
        f"censored={accounting['ki_censored']:,} "
        f"unparseable={accounting['ki_unparseable']:,} "
        f"empty={accounting['ki_empty']:,}"
    )
    if accounting["ki_censored"]:
        print(f"  censoring relations: {accounting['censor_relations']}")
        print(f"  censoring bounds:    {accounting['censor_bounds']}")

    df = df[ki["ki_value"].notna()].copy()
    df["ki_nM"] = ki.loc[df.index, "ki_value"].to_numpy()
    print(f"rows with an exact numeric Ki: {len(df):,}")

    # ---- structure identity ------------------------------------------------------
    # **Finding A4**: the source's declared InChIKey and the structure-derived one are
    # different facts and both are carried.
    #
    # The previous ingestion computed the key from SMILES and dropped the `Ligand InChI Key`
    # column, so a row whose declared key disagreed with its structure looked exactly like
    # an agreeing one. The overlap gate then matched on the *declared* key on one side and
    # the *computed* key on the other, which is how a genuine mismatch could pass the
    # exact-identity exclusion unnoticed.
    #
    # One cache entry per SMILES, and the per-row lists are appended unconditionally. An
    # earlier version appended the canonical form only on a cache miss, so the list grew
    # once per *distinct* SMILES while the frame had far more rows, and the assignment
    # failed. The bug is invisible on a deduplicated frame, which is exactly the kind of
    # thing that survives review.
    cache: dict[str, tuple[str, str, str] | None] = {}
    keys: list[str | None] = []
    canon: list[str | None] = []
    derived: list[str | None] = []
    for smi in df["Ligand SMILES"].astype(str):
        if smi not in cache:
            try:
                st = standardize(smi, compute_tautomer=False)
                cache[smi] = (
                    compound_key(st.inchikey, st.canonical_smiles),
                    st.canonical_smiles,
                    st.inchikey,
                )
            except Exception:
                cache[smi] = None
        entry = cache[smi]
        keys.append(entry[0] if entry else None)
        canon.append(entry[1] if entry else None)
        derived.append(entry[2] if entry else None)
    assert len(keys) == len(df) == len(canon) == len(derived), (
        len(keys), len(df), len(canon), len(derived)
    )
    df["compound_key"] = keys
    df["canonical_smiles"] = canon
    df["inchikey_derived"] = derived

    declared_col = "Ligand InChI Key"
    df["inchikey_declared"] = (
        df[declared_col].astype(str).str.strip().replace({"nan": None, "": None})
        if declared_col in df
        else None
    )

    def _norm_key(value: object) -> str | None:
        if value is None:
            return None
        s = str(value).strip().upper()
        return None if s in ("", "NAN", "NONE") else s

    df["inchikey_declared"] = df["inchikey_declared"].map(_norm_key)
    df["inchikey_derived"] = df["inchikey_derived"].map(_norm_key)
    df["inchikey_declared_missing"] = df["inchikey_declared"].isna()
    df["inchikey_conflict"] = (
        df["inchikey_declared"].notna()
        & df["inchikey_derived"].notna()
        & (df["inchikey_declared"] != df["inchikey_derived"])
    )
    conflict_count = int(df["inchikey_conflict"].sum())
    missing_declared = int(df["inchikey_declared_missing"].sum())
    print(
        f"InChIKey integrity: declared-present={len(df) - missing_declared:,} "
        f"declared-missing={missing_declared:,} conflicts={conflict_count:,}"
    )
    if conflict_count:
        id_col = "BindingDB Reactant_set_id"
        cols = ["inchikey_declared", "inchikey_derived"] + ([id_col] if id_col in df else [])
        sample = df.loc[df["inchikey_conflict"], cols].head(5)
        print("  declared/derived disagreements (first 5):")
        for _, row in sample.iterrows():
            rid = row.get(id_col, "?")
            print(
                f"    {rid}: declared {row['inchikey_declared']} "
                f"vs derived {row['inchikey_derived']}"
            )

    before = len(df)
    df = df[df["compound_key"].notna()].copy()
    print(f"rows with a parseable structure: {len(df):,} (dropped {before - len(df):,})")

    # ---- target identity ---------------------------------------------------------
    df["target_name_raw"] = df["Target Name"].astype(str)
    df["species_raw"] = df.get(
        "Target Source Organism According to Curator or DataSource", pd.Series([None] * len(df))
    ).astype(str)
    if target_map:
        df["target_id"] = df["target_name_raw"].map(target_map)
    df["curation"] = df.get("Curation/DataSource", pd.Series([None] * len(df))).astype(str)
    df["doi"] = df.get("Article DOI", pd.Series([None] * len(df))).astype(str)
    df["pmid"] = df.get("PMID", pd.Series([None] * len(df))).astype(str)
    df["publication_date"] = df.get("Date of publication", pd.Series([None] * len(df))).astype(str)
    df["source_record_id"] = df["BindingDB Reactant_set_id"].astype(str)

    accounting["rows_with_parseable_structure"] = int(len(df))
    accounting["rows_dropped_unparseable_structure"] = int(before - len(df))
    accounting["inchikey_declared_present"] = int((~df["inchikey_declared_missing"]).sum())
    accounting["inchikey_declared_missing"] = int(df["inchikey_declared_missing"].sum())
    accounting["inchikey_conflicts"] = int(df["inchikey_conflict"].sum())
    accounting["inchikey_conflict_policy"] = (
        "declared and derived keys are both retained. The overlap gate matches on BOTH, so a "
        "row is excluded if either key is in the training set. A row whose two keys disagree "
        "is never silently trusted: it is counted, and it cannot pass the exact-identity "
        "exclusion on the strength of a declared key alone."
    )
    return df, accounting


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    archive = EXTERNAL / ARCHIVE
    md5 = download(archive, refresh=args.refresh)
    if args.verify_only:
        print(f"verified md5 {md5}")
        return 0

    tsv = extract(archive, EXTERNAL / "pdsp")
    print(f"extracted: {tsv} ({tsv.stat().st_size / 1e6:.1f} MB)")

    df, accounting = to_evidence(tsv)
    DATASETS.mkdir(parents=True, exist_ok=True)
    out = DATASETS / "external_pdsp_ki.parquet"
    df.to_parquet(out, index=False)

    manifest = {
        "dataset_id": "external_pdsp_ki",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "BindingDB — PDSP Ki subset",
        "source_url": ARCHIVE_URL,
        "source_version": VERSION,
        "archive": ARCHIVE,
        "archive_md5": md5,
        "archive_bytes": archive.stat().st_size,
        "extracted_tsv_bytes": tsv.stat().st_size,
        "licence": (
            "NO ESTABLISHED RIGHT TO REDISTRIBUTE. BindingDB grants CC BY 4.0 for data it "
            "curates and inherits CC BY-SA 3.0 for ChEMBL-derived data, but its published "
            "framework is binary and does not address the PDSP subset, whose rows are marked "
            "PDSP Ki and attributed to PDSP rather than BindingDB. Whether BindingDB's CC BY "
            "4.0 covers these rows is unresolved. Raw archive, extracted TSV and converted "
            "parquet are therefore kept out of version control; only derived aggregates are "
            "committed. See docs/validation/external-validation-corrections.md A8 and "
            "docs/research/license-matrix.md L3."
        ),
        "independence_note": (
            "PDSP is an independent screening programme; this subset is BindingDB's curation "
            "of PDSP measurements, NOT a ChEMBL re-export (unlike BindingDB_ChEMBL_*, "
            "328.82 MB). Independence is nevertheless asserted only after the record-level "
            "overlap audit in scripts/audit_external_overlap.py."
        ),
        "rows": int(len(df)),
        "compounds": int(df["compound_key"].nunique()),
        "targets_raw_names": int(df["target_name_raw"].nunique()),
        "endpoint": "Ki (nM)",
        "construction_accounting": accounting,
        "species_counts": {
            str(k): int(v) for k, v in df["species_raw"].value_counts().items()
        },
        "rows_per_curation": {
            str(k): int(v) for k, v in df["curation"].value_counts().items()
        },
        "top_targets": {
            str(k): int(v) for k, v in df["target_name_raw"].value_counts().head(20).items()
        },
        "columns": list(df.columns),
    }
    (DATASETS / "external_pdsp_ki.manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8"
    )

    print(f"\nrows: {manifest['rows']:,}")
    print(f"compounds: {manifest['compounds']:,}")
    print(f"distinct raw target names: {manifest['targets_raw_names']}")
    print(f"curation sources: {manifest['rows_per_curation']}")
    print(f"-> {out}")
    print(f"-> {DATASETS / 'external_pdsp_ki.manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
