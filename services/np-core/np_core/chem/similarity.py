"""Similarity primitives — the substrate for similarity-ensemble target fishing.

Implemented here rather than imported to keep the implementation auditable and
to add the pieces the literature methods need but do not ship:

* bulk Tanimoto against a reference matrix (vectorised, no Python loop),
* **sphere-exclusion** similarity selection (SEA's statistical backbone), which
  avoids the pessimistic bias of plain nearest-neighbour enrichment,
* an explicit "chance-level" baseline so enrichment is never reported alone.
"""

from __future__ import annotations

import numpy as np


def tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    """Tanimoto coefficient for two binary vectors."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def bulk_tanimoto(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Tanimoto of one query against every row of ``matrix``.

    ``matrix`` is (n, d) uint8/bool; the result is (n,) float64.
    """
    q = np.asarray(query, dtype=bool).reshape(1, -1)
    m = np.asarray(matrix, dtype=bool)
    if m.size == 0:
        return np.zeros((0,), dtype=np.float64)
    inter = (m & q).sum(axis=1).astype(np.float64)
    union = (m | q).sum(axis=1).astype(np.float64)
    out = np.zeros_like(inter)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out


def bulk_tanimoto_matrix(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Full Tanimoto matrix between two binary matrices (a × b)."""
    A = np.asarray(a, dtype=bool)
    B = A if b is None else np.asarray(b, dtype=bool)
    inter = (A.astype(np.float32) @ B.astype(np.float32).T)
    a_sum = A.sum(axis=1).astype(np.float32)[:, None]
    b_sum = B.sum(axis=1).astype(np.float32)[None, :]
    union = a_sum + b_sum - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out.astype(np.float64)


def nearest_neighbors(
    query: np.ndarray, matrix: np.ndarray, k: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k indices and similarities, descending by similarity."""
    sims = bulk_tanimoto(query, matrix)
    if sims.size == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    k = min(k, sims.size)
    idx = np.argpartition(-sims, k - 1)[:k]
    order = idx[np.argsort(-sims[idx])]
    return order, sims[order]


def sphere_exclusion_similarity(
    query: np.ndarray,
    matrix: np.ndarray,
    *,
    k: int = 50,
    exclusion_radius: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Sphere-exclusion similar-pair selection.

    Greedily walks the similarity-ranked list and skips any molecule whose
    similarity to an already-accepted molecule exceeds ``exclusion_radius``.
    This prevents a single chemical series from saturating the neighbour list —
    the correction SEA (Keiser et al. 2009) applies before fitting its
    extreme-value distribution, and the reason SEA's p-values are not inflated
    by analogue clusters.
    """
    sims = bulk_tanimoto(query, matrix)
    if sims.size == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    order = np.argsort(-sims)
    accepted: list[int] = []
    accepted_sims: list[float] = []
    for idx in order:
        if len(accepted) >= k:
            break
        if sims[idx] <= 0:
            break
        if accepted:
            cross = bulk_tanimoto(matrix[idx], matrix[accepted])
            if cross.size and float(cross.max()) >= exclusion_radius:
                continue
        accepted.append(int(idx))
        accepted_sims.append(float(sims[idx]))
    return np.asarray(accepted, dtype=int), np.asarray(accepted_sims, dtype=float)


def enrichment_factor(
    ranked_labels: np.ndarray, fraction: float = 0.01, n_total: int | None = None
) -> float:
    """Enrichment factor at a top fraction of a ranked list.

    EF = (hits in top f·N / (f·N)) / (total hits / N). 1.0 means chance level.
    Returned as NaN when the list has no hits at all — an undefined enrichment
    is not zero.
    """
    labels = np.asarray(ranked_labels, dtype=bool)
    n = len(labels) if n_total is None else n_total
    total_hits = int(labels.sum())
    if total_hits == 0 or n == 0:
        return float("nan")
    top = max(1, int(np.ceil(fraction * n)))
    top_hits = int(labels[:top].sum())
    return (top_hits / top) / (total_hits / n)
