from collections.abc import Sequence

import numpy as np

RESAMPLES = 1000
CONFIDENCE = 0.95


def ratio_interval(
    numerators: Sequence[float], denominators: Sequence[float], groups: Sequence[str]
) -> tuple[float, float]:
    names, positions = np.unique(np.asarray(groups), return_inverse=True)
    tops = np.bincount(positions, weights=np.asarray(numerators, dtype=float))
    bottoms = np.bincount(positions, weights=np.asarray(denominators, dtype=float))
    draws = np.random.default_rng(0).integers(len(names), size=(RESAMPLES, len(names)))
    ratios = tops[draws].sum(axis=1) / np.maximum(bottoms[draws].sum(axis=1), 1e-12)
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(ratios, [tail, 1 - tail])
    return float(low), float(high)
