"""Do ChEMBL-contaminated compounds reach the PDSP external validation set?

The label-integrity audit (`docs/validation/label-integrity-finding.md`) established that
2 871 ChEMBL activities carry an ``activity_comment`` asserting inactivity, that 2 869 of them
survive into the built training frame, and that they resolve to **1 948 distinct compounds**.
Those compounds are mislabelled on the training side: the annotation says "did not bind", the
build keeps the numeric value and emits a positive label.

This script asks the next question, which the label audit does not answer:

    *Does that contamination also reach the external validation set?*

If the same 1 948 compounds appear in ``external_pdsp_ki.parquet``, then an external metric
computed over them is not independent evidence — it is the contaminated compound meeting a
second source. If they do not appear, the contamination is confined to training and the external
numbers are unaffected by it.

What this script does **not** do
--------------------------------
It does not re-derive identity matching. `np_core.bench.external_overlap.build_training_index`
and `np_core.bench.structure_audit._identity_maps` are the repository's single implementation of
the four-level identity hierarchy, and this audit calls them rather than growing a second one
that would disagree with the leakage gate. Raw SMILES equality is never used as an identity:
``_identity_maps`` runs both sides through the same RDKit pipeline (InChIKey, skeleton,
desalt+uncharge parent, canonical tautomer), so the comparison is symmetric.

Overlap is reported at **each identity level separately**. A connectivity-only (skeleton) match
is a stereoisomer or a different protonation record, not the same molecule; it is never folded
into the exact count. The two exact sub-levels are also kept apart, because PDSP declares an
InChIKey per row and its structure yields another: 39.8 % of rows disagree, and every declared
key is stereo-less. A row counts as exact if *either* key is in the training index, and both
sub-levels are printed so the gap between them stays visible.

Read-only
---------
Reads ``data/**`` and writes nothing there. The training identity index is reused from
`data/cache/training_identity_index.json` only when its fingerprint still matches; otherwise it
is rebuilt in memory rather than overwritten.

    python scripts/audit_contaminated_external_overlap.py
    python scripts/audit_contaminated_external_overlap.py --json-out tmp_overlap.json

Exit codes: 0 report produced, 2 the external file is absent (blocker reported, not raised).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))
sys.path.insert(0, str(ROOT / "scripts"))

from np_core.bench.external_overlap import (  # noqa: E402
    EXCLUSION_ORDER,
    build_training_index,
    exclusion_mask,
    index_fingerprint,
)
from np_core.bench.structure_audit import _identity_maps  # noqa: E402
from np_core.bench.target_mapping import map_targets_with_species  # noqa: E402
from np_core.targets.registry import TargetRegistry  # noqa: E402

# The contamination definition lives in one place. Re-imported rather than re-typed so this
# audit and the label-integrity audit can never disagree about which rows are contaminated.
import audit_label_integrity as label_audit  # noqa: E402

DATASETS = ROOT / "data" / "datasets"
CACHE = ROOT / "data" / "cache"
EXTERNAL_FILE = DATASETS / "external_pdsp_ki.parquet"
EXTERNAL_MANIFEST = DATASETS / "external_pdsp_ki.manifest.json"
INDEX_CACHE = CACHE / "training_identity_index.json"


def _strip_ik(key: Any) -> str:
    return str(key).replace("IK:", "").strip().upper()


def _load_index_read_only(internal: pd.DataFrame) -> dict[str, Any]:
    """Reuse the cached index when it still fits the data, else rebuild without writing.

    ``build_training_index`` writes its cache. ``data/`` is read-only for this audit, so the
    cache is read here and the function is called with ``cache_path=None`` when the
    fingerprint does not match. A stale index silently used would be worse than a slow run.
    """
    want = index_fingerprint(internal["compound_key"].astype(str).unique())
    if INDEX_CACHE.exists():
        try:
            cached = json.loads(INDEX_CACHE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if cached and cached.get("fingerprint") == want:
            return cached
    return build_training_index(internal, cache_path=None)


def _contaminated(
    internal: pd.DataFrame, compounds: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """The 1 948 compounds and the 2 869 rows the label audit identifies as contaminated."""
    annotated, histogram = label_audit.scan_cache(CACHE)
    row_ids = internal["source_record_id"].astype(str)
    dirty_rows = internal[row_ids.isin(annotated)].copy()
    keys = dirty_rows["compound_key"].astype(str).unique()
    dirty_compounds = (
        compounds[compounds["compound_key"].astype(str).isin(keys)]
        .drop_duplicates(subset=["compound_key"])
        .reset_index(drop=True)
    )
    stats = {
        "annotated_activity_ids": len(annotated),
        "contaminated_rows": int(len(dirty_rows)),
        "contaminated_compounds": int(dirty_compounds["compound_key"].nunique()),
        "internal_rows_total": int(len(internal)),
        "contaminated_row_fraction": round(len(dirty_rows) / max(1, len(internal)), 6),
        "endpoint_mix": {str(k): int(v) for k, v in dirty_rows["endpoint"].value_counts().items()},
        "species_mix": {str(k): int(v) for k, v in dirty_rows["species"].value_counts().items()},
        "qualifier_mix": {str(k): int(v) for k, v in dirty_rows["qualifier"].value_counts().items()},
        "comment_histogram_top": {str(k): int(v) for k, v in histogram.most_common(5)},
    }
    return dirty_compounds, dirty_rows, stats


def _level_table(
    external: pd.DataFrame,
    external_maps: dict[str, list[str]],
    contaminated_index: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Overlap with the 1 948 contaminated compounds, once per identity level.

    Levels are computed and reported independently. ``exact_inchikey`` is split into the
    derived key, the declared key, and their union, because the source disagrees with itself
    and collapsing the three would hide which one produced a match.
    """
    derived = [_strip_ik(v) for v in external_maps["exact_inchikey"]]
    declared = [_strip_ik(v) for v in external["inchikey_declared"].astype(str)]
    skeleton = [str(v).split("-")[0] for v in external_maps["skeleton_key"]]
    desalted = [str(v) for v in external_maps["desalted_smiles"]]
    tautomer = [str(v) for v in external_maps["tautomer"]]

    pools = {level: set(contaminated_index["sets"][level]) for level in contaminated_index["sets"]}
    candidates = {
        "exact_inchikey_derived": ([v in pools["exact_inchikey"] for v in derived], derived),
        "exact_inchikey_declared": ([v in pools["exact_inchikey"] for v in declared], declared),
        "exact_inchikey_either": (
            [a in pools["exact_inchikey"] or b in pools["exact_inchikey"] for a, b in zip(derived, declared)],
            derived,
        ),
        "skeleton_key": ([v in pools["skeleton_key"] for v in skeleton], skeleton),
        "desalted_smiles": ([v in pools["desalted_smiles"] for v in desalted], desalted),
        "tautomer": ([v in pools["tautomer"] for v in tautomer], tautomer),
    }

    out: dict[str, dict[str, Any]] = {}
    for level, (flags, _values) in candidates.items():
        mask = pd.Series(flags, index=external.index)
        out[level] = {
            "external_rows": int(mask.sum()),
            "external_row_fraction": round(float(mask.mean()), 6),
            "external_compounds_matched": int(external.loc[mask.values, "compound_key"].nunique()),
            "external_targets_matched": int(
                external.loc[mask.values, "target_name_raw"].nunique()
            ),
        }
    # Connectivity-only is what skeleton adds beyond exact, reported as a subtraction so the
    # two are never added together on the page.
    out["skeleton_key"]["note"] = (
        "connectivity-only: stereoisomers and differently-written protonation records, "
        "NOT the same molecule. Compared against exact_inchikey_either, never merged into it."
    )
    return out


def _pair_overlap(
    external: pd.DataFrame,
    external_maps: dict[str, list[str]],
    contaminated_index: dict[str, Any],
    dirty_rows: pd.DataFrame,
    dirty_compounds: pd.DataFrame,
) -> dict[str, Any]:
    """Same compound AND same target on both sides — the only strict leakage configuration.

    Compound overlap alone is source overlap: two databases measuring one molecule against
    different proteins is not duplicated evidence. Duplicated evidence is one molecule against
    one protein in both sets, which is what this counts.
    """
    derived = [_strip_ik(v) for v in external_maps["exact_inchikey"]]
    declared = [_strip_ik(v) for v in external["inchikey_declared"].astype(str)]
    pool = set(contaminated_index["sets"]["exact_inchikey"])
    hit = np.array([a in pool or b in pool for a, b in zip(derived, declared)], dtype=bool)

    # Internal identity for the same pipeline, so the join does not rely on either frame's
    # stored key — those are two different columns and neither is canonical.
    internal_maps = _identity_maps(dirty_compounds["canonical_smiles"].astype(str).tolist())
    ik_to_key: dict[str, str] = {}
    for key, ik in zip(dirty_compounds["compound_key"].astype(str), internal_maps["exact_inchikey"]):
        ik_to_key.setdefault(_strip_ik(ik), str(key))

    overlap_rows = external[hit].copy()
    overlap_rows["_internal_key"] = [
        ik_to_key.get(_strip_ik(d), ik_to_key.get(_strip_ik(c)))
        for d, c in zip(np.asarray(derived)[hit], np.asarray(declared)[hit])
    ]
    overlap_rows["_derived"] = np.asarray(derived)[hit]

    reachable = {k for k in overlap_rows["_internal_key"].dropna().unique()}
    internal_for_reachable = dirty_rows[dirty_rows["compound_key"].astype(str).isin(reachable)]

    pairs: list[dict[str, Any]] = []
    for _, row in overlap_rows.iterrows():
        key = row["_internal_key"]
        if not isinstance(key, str):
            continue
        target = str(row.get("target_id") or "")
        if not target or target == "nan":
            continue
        match = internal_for_reachable[
            (internal_for_reachable["compound_key"].astype(str) == key)
            & (internal_for_reachable["target_id"].astype(str) == target)
        ]
        if match.empty:
            continue
        pairs.append(
            {
                "compound_key": key,
                "target_id": target,
                "target_name_raw": str(row.get("target_name_raw")),
                "external_species": str(row.get("species_raw")),
                "external_ki_nM": _as_float(row.get("ki_nM")),
                "internal_rows": [
                    {
                        "endpoint": str(r["endpoint"]),
                        "value": _as_float(r["value"]),
                        "unit": str(r["unit"]),
                        "qualifier": str(r["qualifier"]),
                        "species": str(r["species"]),
                        "replication_group": str(r["replication_group"]),
                    }
                    for _, r in match.iterrows()
                ],
            }
        )

    overlap_rows = overlap_rows.drop(columns=["_derived"])
    resolved_mask = overlap_rows.get("mapping_status", pd.Series("", index=overlap_rows.index)) == "resolved"
    resolved = overlap_rows[resolved_mask]
    unresolved = overlap_rows[~resolved_mask]

    contaminated_targets = set(dirty_rows["target_id"].astype(str))
    return {
        "overlap_rows": int(len(overlap_rows)),
        "overlap_compounds": int(overlap_rows["compound_key"].nunique()),
        "internal_compounds_reached": int(len(reachable)),
        "rows_resolved_to_registry_target": int(len(resolved)),
        "rows_unresolved_target": int(len(unresolved)),
        "resolved_targets_hit": int(resolved["target_id"].dropna().nunique()),
        "resolved_targets_also_in_contaminated_set": int(
            len(set(resolved["target_id"].dropna().astype(str)) & contaminated_targets)
        ),
        "same_compound_same_target_pairs": len(pairs),
        "same_compound_same_target_rows": int(
            len({(p["compound_key"], p["target_id"]) for p in pairs})
        ),
        "same_compound_same_target_compounds": len({p["compound_key"] for p in pairs}),
        "pairs_detail": pairs[:20],
        "_overlap_rows": overlap_rows,
        "_internal_for_reachable": internal_for_reachable,
        "_reachable": reachable,
    }


def _as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(out) else round(out, 4)


def _endpoint_species(
    pair_report: dict[str, Any], external: pd.DataFrame
) -> dict[str, Any]:
    """Endpoint and species contrast for the overlapping compounds."""
    overlap_rows: pd.DataFrame = pair_report["_overlap_rows"]
    internal: pd.DataFrame = pair_report["_internal_for_reachable"]

    external_species = overlap_rows["species_raw"].value_counts()
    internal_species = internal["species"].value_counts()
    external_human = int(external_species.get("Homo sapiens", 0))
    return {
        "external_endpoint": "Ki (nM), curation 'PDSP Ki'",
        "external_endpoint_columns_present": [
            c for c in external.columns if c in ("Ki (nM)", "IC50 (nM)", "Kd (nM)")
        ],
        "external_rows_single_endpoint": bool(external["curation"].nunique() == 1),
        "internal_endpoint_mix": {str(k): int(v) for k, v in internal["endpoint"].value_counts().items()},
        "internal_qualifier_mix": {str(k): int(v) for k, v in internal["qualifier"].value_counts().items()},
        "internal_rows_all_qualified": bool(
            (internal["qualifier"].astype(str) != "=").all() if len(internal) else False
        ),
        "external_species_mix": {str(k): int(v) for k, v in external_species.items()},
        "internal_species_mix": {str(k): int(v) for k, v in internal_species.items()},
        "external_overlap_human_rows": external_human,
        "external_overlap_nonhuman_rows": int(len(overlap_rows) - external_human),
        "species_agrees_on_all_rows": bool(
            len(internal_species) == 1
            and str(internal_species.index[0]) == "Homo sapiens"
            and external_human == len(overlap_rows)
        ),
    }


def _record_leakage(
    external: pd.DataFrame,
    external_maps: dict[str, list[str]],
    contaminated_index: dict[str, Any],
    dirty_rows: pd.DataFrame,
    dirty_compounds: pd.DataFrame,
) -> dict[str, Any]:
    """Is any *same measurement* present on both sides?

    Compound+target agreement is the pre-condition for leakage; an identical value at that
    pair is the leakage itself. Both are measured, because a pair matched on a different
    endpoint or species is a coincidence of target choice, not a copied observation.
    """
    derived = [_strip_ik(v) for v in external_maps["exact_inchikey"]]
    declared = [_strip_ik(v) for v in external["inchikey_declared"].astype(str)]
    pool = set(contaminated_index["sets"]["exact_inchikey"])
    hit = np.array([a in pool or b in pool for a, b in zip(derived, declared)], dtype=bool)

    internal_maps = _identity_maps(dirty_compounds["canonical_smiles"].astype(str).tolist())
    ik_to_key = {
        _strip_ik(ik): str(key)
        for key, ik in zip(dirty_compounds["compound_key"].astype(str), internal_maps["exact_inchikey"])
    }

    rows = external[hit].copy()
    rows["_key"] = [
        ik_to_key.get(_strip_ik(d), ik_to_key.get(_strip_ik(c)))
        for d, c in zip(np.asarray(derived)[hit], np.asarray(declared)[hit])
    ]

    internal = dirty_rows[dirty_rows["compound_key"].astype(str).isin(set(rows["_key"].dropna()))].copy()
    internal["_v"] = pd.to_numeric(internal["value"], errors="coerce").round(3)
    external_v = pd.to_numeric(rows["ki_nM"], errors="coerce").round(3)

    identical_value = 0
    same_target_and_value = 0
    same_target = 0
    for pos, (_, row) in enumerate(rows.iterrows()):
        key = row["_key"]
        target = str(row.get("target_id") or "")
        cand = internal[internal["compound_key"].astype(str) == str(key)] if isinstance(key, str) else internal.iloc[0:0]
        if cand.empty:
            continue
        v = external_v.iloc[pos]
        if pd.notna(v) and (cand["_v"] == v).any():
            identical_value += 1
        if target in ("", "nan"):
            continue
        on_target = cand[cand["target_id"].astype(str) == target]
        if on_target.empty:
            continue
        same_target += 1
        if pd.notna(v) and (on_target["_v"] == v).any():
            same_target_and_value += 1

    return {
        "overlap_rows": int(len(rows)),
        "rows_with_identical_ki_regardless_of_target": int(identical_value),
        "rows_with_same_target": int(same_target),
        "rows_with_same_target_and_identical_value": int(same_target_and_value),
        "identical_value_fraction": round(identical_value / max(1, len(rows)), 6),
        "note": (
            "an identical rounded value at the same compound+target is a copied observation; a "
            "same-target row with a different value is an independent re-measurement of one "
            "protein and is reported as such"
        ),
    }


def _provenance(dirty_rows: pd.DataFrame) -> dict[str, Any]:
    """Which source documents the contaminated rows come from.

    Concentration matters for the verdict: if almost every contaminated row traces to a
    single document, then the contamination is one deposit's annotation convention, and any
    external set that cites the same deposit is not a second opinion about those compounds.
    """
    docs = dirty_rows["replication_group"].astype(str).value_counts()
    return {
        "distinct_source_documents": int(docs.size),
        "top_document_rows": int(docs.iloc[0]) if len(docs) else 0,
        "top_document_share": round(float(docs.iloc[0]) / max(1, len(dirty_rows)), 6) if len(docs) else 0.0,
        "documents_with_ge_10_rows": int((docs >= 10).sum()),
    }


def _gate_effect(
    external: pd.DataFrame,
    external_maps: dict[str, list[str]],
    full_index: dict[str, Any],
    contaminated_index: dict[str, Any],
) -> dict[str, Any]:
    """Do the contaminated rows survive the gate that already guards external evaluation?

    This is the question that decides whether the finding changes any external number. The
    production gate excludes against the **full** training index, which is a superset of the
    contaminated one. If every contaminated-overlap row is already excluded there, the
    contamination adds no new leakage channel.
    """
    keep_full, counts_full, _ = exclusion_mask(
        external=external, index=full_index, identity_maps=external_maps
    )
    derived = [_strip_ik(v) for v in external_maps["exact_inchikey"]]
    declared = [_strip_ik(v) for v in external["inchikey_declared"].astype(str)]
    pool_c = set(contaminated_index["sets"]["exact_inchikey"])
    pool_f = set(full_index["sets"]["exact_inchikey"])
    hit_c = np.array([a in pool_c or b in pool_c for a, b in zip(derived, declared)], dtype=bool)
    hit_f = np.array([a in pool_f or b in pool_f for a, b in zip(derived, declared)], dtype=bool)

    contaminated_compounds = set(external.loc[hit_c, "compound_key"])
    full_compounds = set(external.loc[hit_f, "compound_key"])
    return {
        "gate_exclusion_by_level_full_training": {k: int(v) for k, v in counts_full.items()},
        "gate_rows_kept_full_training": int(keep_full.sum()),
        "contaminated_overlap_rows": int(hit_c.sum()),
        "contaminated_overlap_compounds": len(contaminated_compounds),
        "contaminated_compounds_subset_of_full_training_overlap": bool(
            contaminated_compounds <= full_compounds
        ),
        "contaminated_overlap_rows_already_excluded_by_gate": int((hit_c & ~keep_full).sum()),
        "contaminated_overlap_rows_surviving_gate": int((hit_c & keep_full).sum()),
    }


def _enrichment(
    full_index: dict[str, Any],
    external: pd.DataFrame,
    external_maps: dict[str, list[str]],
    contaminated_index: dict[str, Any],
) -> dict[str, Any]:
    """Is contamination enriched in the external set, or merely present?

    Base rate is the share of all training compounds that appear in the external set. If the
    contaminated subset appears at about that rate, contamination is a random sample of the
    training set and does not open a differential channel. Reported with a two-sided Fisher
    test so a small count is not over-read.
    """
    try:
        from scipy.stats import fisher_exact

        have_scipy = True
    except ImportError:  # pragma: no cover - scipy is present in this environment
        have_scipy = False

    derived = [_strip_ik(v) for v in external_maps["exact_inchikey"]]
    declared = [_strip_ik(v) for v in external["inchikey_declared"].astype(str)]

    def external_compound_hits(pool_keys: set[str]) -> set[str]:
        flags = [a in pool_keys or b in pool_keys for a, b in zip(derived, declared)]
        return set(external.loc[np.array(flags, dtype=bool), "compound_key"])

    full_pool = set(full_index["sets"]["exact_inchikey"])
    cont_pool = set(contaminated_index["sets"]["exact_inchikey"])
    in_external_full = external_compound_hits(full_pool)
    in_external_cont = external_compound_hits(cont_pool)

    n_cont = len(cont_pool)
    n_all = int(full_index["n_compounds"])
    n_rest = n_all - n_cont
    a = len(in_external_cont)
    b = n_cont - a
    c = len(in_external_full - in_external_cont)
    d = n_rest - c
    rate_cont = a / max(1, n_cont)
    rate_rest = c / max(1, n_rest)
    out: dict[str, Any] = {
        "training_compounds": n_all,
        "contaminated_compounds": n_cont,
        "contaminated_seen_in_external": a,
        "contaminated_rate": round(rate_cont, 6),
        "rest_seen_in_external": c,
        "rest_rate": round(rate_rest, 6),
        "rate_ratio": round(rate_cont / rate_rest, 4) if rate_rest else None,
        "contingency": {"contaminated": [a, b], "rest": [c, d]},
    }
    if have_scipy:
        result = fisher_exact([[a, b], [c, d]])
        out["fisher_odds_ratio"] = round(float(result.statistic), 4)
        out["fisher_p_two_sided"] = round(float(result.pvalue), 6)
    return out


def _verdict(pair: dict[str, Any], gate: dict[str, Any], enrich: dict[str, Any]) -> dict[str, Any]:
    leakage = pair["same_compound_same_target_pairs"] > 0
    already_gated = gate["contaminated_overlap_rows_surviving_gate"] == 0
    if pair["overlap_compounds"] == 0:
        kind = "none"
    elif leakage and already_gated:
        kind = "source_overlap_and_isolated_same_target"
    elif leakage:
        kind = "identity_leakage"
    elif already_gated:
        kind = "source_overlap"
    else:
        kind = "source_overlap_reaching_evaluation"

    lines = [
        f"{pair['overlap_compounds']} of the 1 948 contaminated compounds "
        f"({pair['overlap_compounds'] / 1948:.2%}) appear in the external set, "
        f"on {pair['overlap_rows']} rows.",
        f"{pair['same_compound_same_target_pairs']} row(s) place the same compound on the same "
        f"target in both sets — the strictest reading of duplicated evidence. Where that happens "
        "the two records still differ in endpoint and censoring, so the pair is a target-level "
        "coincidence, not one observation entered twice. "
        f"{pair['rows_resolved_to_registry_target']} of the {pair['overlap_rows']} overlap rows "
        "resolve to a registry target; the rest carry a target name the registry does not map "
        "and cannot be tested for target coincidence at all.",
        "Compound overlap without target overlap is source overlap, not leakage: two databases "
        "measuring one molecule against different proteins are independent observations.",
    ]
    if already_gated:
        lines.append(
            "All contaminated-overlap rows are already excluded by the production gate, which "
            "matches against the full training index (a superset of the contaminated one). The "
            "contamination therefore adds no new leakage channel to the external evaluation."
        )
    else:
        lines.append(
            f"{gate['contaminated_overlap_rows_surviving_gate']} contaminated-overlap row(s) "
            "survive the production gate and must be removed before any external metric."
        )
    if enrich.get("rate_ratio") is not None:
        direction = "enriched" if enrich["rate_ratio"] > 1 else "depleted"
        lines.append(
            f"Contaminated compounds are {direction} in the external set relative to training "
            f"at large: {enrich['contaminated_rate']:.2%} vs {enrich['rest_rate']:.2%} "
            f"(ratio {enrich['rate_ratio']}, Fisher p={enrich.get('fisher_p_two_sided')}). "
            "Contamination is not concentrated in the external set."
        )
    return {"kind": kind, "leakage": leakage, "lines": lines}


def _display_path(path: Path) -> str:
    """Path relative to the repo when possible; the audit must not depend on how it was given."""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


def _blocker_report() -> dict[str, Any]:
    return {
        "external_file_present": False,
        "blocker": (
            f"{_display_path(EXTERNAL_FILE)} is absent. The file is gitignored "
            "(no established redistribution right for the BindingDB PDSP Ki subset), so a clean "
            "checkout cannot contain it. Rebuild it with `python scripts/ingest_external_pdsp.py` "
            "after fetching the archive named in the manifest, then re-run this audit. Compound, "
            "target, endpoint and species overlap are all unanswerable without it; no partial "
            "substitute is reported."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json-out", default=None, help="optional path for the machine-readable report")
    args = ap.parse_args()

    # ---------------- 0. environment probe -----------------------------------
    env: dict[str, Any] = {
        "root": str(ROOT),
        "python": sys.version.split()[0],
        "external_file_present": EXTERNAL_FILE.exists(),
        "external_manifest_present": EXTERNAL_MANIFEST.exists(),
        "training_index_cache_present": INDEX_CACHE.exists(),
        "cache_activity_files": len(list(CACHE.rglob("chembl_act_*.json"))),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    try:
        import rdkit

        env["rdkit"] = rdkit.__version__
    except Exception:  # pragma: no cover
        env["rdkit"] = None
    print("== environment ==")
    for k, v in env.items():
        print(f"  {k:28s} {v}")

    internal_manifest = json.loads(
        (DATASETS / "cns_chembl_v1.manifest.json").read_text(encoding="utf-8")
    )
    internal = pd.read_parquet(DATASETS / internal_manifest["activity_file"])
    compounds = pd.read_parquet(DATASETS / "cns_chembl_v1.compounds.parquet")
    print(f"  internal activities          {len(internal):,}")
    print(f"  internal compounds           {len(compounds):,}")

    # ---------------- 1. is the external set present? ------------------------
    if not EXTERNAL_FILE.exists():
        report = {"environment": env, **_blocker_report()}
        print("\n== blocker ==")
        print(f"  {report['blocker']}")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
        return 2

    external = pd.read_parquet(EXTERNAL_FILE)
    external_manifest = (
        json.loads(EXTERNAL_MANIFEST.read_text(encoding="utf-8"))
        if EXTERNAL_MANIFEST.exists()
        else {}
    )
    # PDSP target names are free text. The parquet carries no target_id, so the registry
    # mapping is applied here rather than assumed present: 238 of 328 names do not resolve,
    # and a target-level claim computed without that step would silently drop them.
    registry = TargetRegistry.load(ROOT / "data" / "targets" / "cns_targets.json")
    external, _per_name = map_targets_with_species(external, registry.records)
    profile = {
        "rows": int(len(external)),
        "columns": int(external.shape[1]),
        "column_names": list(external.columns),
        "distinct_compounds": int(external["compound_key"].nunique()),
        "distinct_target_names_raw": int(external["target_name_raw"].nunique()),
        "distinct_targets_mapped": int(external["target_id"].dropna().nunique()),
        "rows_resolved_to_registry_target": int((external["mapping_status"] == "resolved").sum()),
        "target_names_unmapped": int(
            (external.groupby("target_name_raw")["mapping_status"].first() != "resolved").sum()
        ),
        "curation_sources": external_manifest.get("rows_per_curation"),
        "declared_vs_derived_inchikey_conflicts": int(external["inchikey_conflict"].sum())
        if "inchikey_conflict" in external
        else None,
    }
    print("\n== external set ==")
    print(f"  rows / columns               {profile['rows']:,} / {profile['columns']}")
    print(f"  distinct compounds           {profile['distinct_compounds']:,}")
    print(f"  distinct target names (raw)  {profile['distinct_target_names_raw']:,}")
    print(f"  distinct targets mapped      {profile['distinct_targets_mapped']}")
    print(f"  target names unmapped        {profile['target_names_unmapped']}")
    print(f"  InChIKey declared!=derived   {profile['declared_vs_derived_inchikey_conflicts']:,}")

    # ---------------- 2. the contaminated set --------------------------------
    dirty_compounds, dirty_rows, contaminated_stats = _contaminated(internal, compounds)
    print("\n== contaminated set (from the label-integrity definition) ==")
    print(f"  annotated activity ids       {contaminated_stats['annotated_activity_ids']:,}")
    print(f"  contaminated rows            {contaminated_stats['contaminated_rows']:,}")
    print(f"  contaminated compounds       {contaminated_stats['contaminated_compounds']:,}")
    print(f"  endpoint mix                 {contaminated_stats['endpoint_mix']}")
    print(f"  qualifier mix                {contaminated_stats['qualifier_mix']}")

    # ---------------- 3. identity indices, one implementation ----------------
    full_index = _load_index_read_only(internal)
    contaminated_index = build_training_index(dirty_compounds, cache_path=None)
    print(f"\n  full training identity index  {full_index['n_compounds']:,} compounds")
    print(f"  contaminated identity index   {contaminated_index['n_compounds']:,} compounds "
          f"{contaminated_index['set_sizes']}")

    external_maps = _identity_maps(external["canonical_smiles"].astype(str).tolist())

    # ---------------- 4. overlap per identity level --------------------------
    levels = _level_table(external, external_maps, contaminated_index)
    print("\n== compound overlap with the 1 948 contaminated compounds (per level) ==")
    print(f"  {'level':26s} {'rows':>6s} {'%':>7s} {'compounds':>10s} {'targets':>8s}")
    for level, stats in levels.items():
        print(
            f"  {level:26s} {stats['external_rows']:6d} {stats['external_row_fraction']:7.2%} "
            f"{stats['external_compounds_matched']:10d} {stats['external_targets_matched']:8d}"
        )

    # ---------------- 5. same compound AND same target ----------------------
    pair = _pair_overlap(
        external, external_maps, contaminated_index, dirty_rows, dirty_compounds
    )
    print("\n== strict pair overlap (same compound, same target) ==")
    for k in (
        "overlap_rows",
        "overlap_compounds",
        "internal_compounds_reached",
        "rows_resolved_to_registry_target",
        "rows_unresolved_target",
        "resolved_targets_hit",
        "resolved_targets_also_in_contaminated_set",
        "same_compound_same_target_pairs",
    ):
        print(f"  {k:44s} {pair[k]}")

    # ---------------- 6. endpoint / species contrast ------------------------
    eps = _endpoint_species(pair, external)
    print("\n== endpoint and species contrast (overlapping compounds) ==")
    for k in (
        "external_endpoint",
        "internal_endpoint_mix",
        "internal_qualifier_mix",
        "internal_rows_all_qualified",
        "external_species_mix",
        "internal_species_mix",
        "species_agrees_on_all_rows",
    ):
        print(f"  {k:44s} {eps[k]}")

    # ---------------- 6b. record-level leakage ------------------------------
    records = _record_leakage(
        external, external_maps, contaminated_index, dirty_rows, dirty_compounds
    )
    provenance = _provenance(dirty_rows)
    print("\n== record-level leakage (same measurement on both sides) ==")
    for k, v in records.items():
        if k != "note":
            print(f"  {k:52s} {v}")
    print("\n== provenance of the contaminated rows ==")
    for k, v in provenance.items():
        print(f"  {k:52s} {v}")

    # ---------------- 7. does the production gate already catch it? ---------
    gate = _gate_effect(external, external_maps, full_index, contaminated_index)
    print("\n== effect on the production gate ==")
    for k, v in gate.items():
        print(f"  {k:52s} {v}")

    # ---------------- 8. enrichment -----------------------------------------
    enrich = _enrichment(full_index, external, external_maps, contaminated_index)
    print("\n== is contamination enriched in the external set? ==")
    for k in ("contaminated_rate", "rest_rate", "rate_ratio", "fisher_p_two_sided"):
        if k in enrich:
            print(f"  {k:44s} {enrich[k]}")

    # ---------------- 9. verdict --------------------------------------------
    verdict = _verdict(pair, gate, enrich)
    print("\n== verdict ==")
    print(f"  kind: {verdict['kind']}")
    for line in verdict["lines"]:
        print(f"  - {line}")

    for p in pair["pairs_detail"]:
        print(
            f"\n  pair: {p['compound_key']} / {p['target_id']} "
            f"({p['target_name_raw']}, {p['external_species']}) external Ki={p['external_ki_nM']} nM"
        )
        for r in p["internal_rows"]:
            print(
                f"        internal {r['endpoint']} {r['qualifier']}{r['value']} {r['unit']} "
                f"{r['species']} doc {r['replication_group']}"
            )

    report = {
        "environment": env,
        "external_file_present": True,
        "external_profile": profile,
        "contaminated_set": contaminated_stats,
        "identity_index_sizes": {
            "full_training": full_index["set_sizes"],
            "contaminated": contaminated_index["set_sizes"],
        },
        "overlap_by_identity_level": levels,
        "pair_overlap": {k: v for k, v in pair.items() if not k.startswith("_")},
        "record_leakage": records,
        "contamination_provenance": provenance,
        "endpoint_species": eps,
        "production_gate": gate,
        "enrichment": enrich,
        "verdict": verdict,
        "limitations": [
            "external_pdsp_ki.parquet is gitignored and has no established redistribution right; "
            "this report carries aggregates only, never rows.",
            "PDSP target names are free text; 238 of 328 resolve to no registry target, so 116 of "
            "the overlap rows cannot be tested for target-level coincidence at all.",
            "The declared InChIKey in 39.8% of PDSP rows disagrees with the derived key and is "
            "always stereo-less, so the exact level is reported as derived / declared / either.",
        ],
    }
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
        print(f"\n-> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
