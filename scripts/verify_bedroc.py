"""Independent cross-check of the BEDROC implementation.

Written as a standalone script (not a test) so it can be read as a *derivation* against
the shipped implementation, and pasted into the validation docs.

The brute-force version transcribes the Truchon & Bayly definition directly from the
rank weights; the implementation in `np_core.bench.metrics` is the one that ships.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "np-core"))

from np_core.bench.metrics import bedroc  # noqa: E402


def bedroc_bruteforce(y: np.ndarray, s: np.ndarray, alpha: float = 20.0) -> float:
    """Definition transcribed directly: RIE normalised so random=0, perfect=1."""
    n = len(y)
    na = int(y.sum())
    order = np.argsort(-s, kind="stable")
    rank = np.empty(n)
    rank[order] = np.arange(1, n + 1)
    w = np.exp(-alpha * rank / n)
    baseline = na * w.sum() / n
    rie = w[y == 1].sum() / baseline
    rie_max = np.sort(w)[-na:].sum() / baseline
    return float((rie - 1.0) / (rie_max - 1.0))


def main() -> int:
    rng = np.random.default_rng(0)
    n, n_act, alpha = 2000, 200, 20.0
    y = np.zeros(n, dtype=int)
    y[:n_act] = 1
    rng.shuffle(y)
    s = np.where(y == 1, rng.normal(2, 1, n), rng.normal(0, 1, n))

    impl = bedroc(y, s, alpha)
    brute = bedroc_bruteforce(y, s, alpha)
    print(f"implementation : {impl!r}")
    print(f"brute force    : {brute!r}")
    print(f"abs difference : {abs(impl - brute):.3e}")

    # Perfect ranking: actives all above decoys.
    perfect = y.astype(float) * 10.0 + np.arange(n) * 1e-9
    reversed_ = -y.astype(float) * 10.0 + np.arange(n) * 1e-9
    print(f"perfect        : {bedroc(y, perfect, alpha)!r}")
    print(f"reversed       : {bedroc(y, reversed_, alpha)!r}")

    # Random ranking should land near 0.
    rand_scores = rng.uniform(0, 1, n)
    print(f"random         : {bedroc(y, rand_scores, alpha)!r}")

    # A constant vector must be refused, not scored.
    print(f"constant       : {bedroc(y, np.full(n, 0.5), alpha)!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
