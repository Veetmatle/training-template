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
    generator = np.random.default_rng(0)
    draws = (generator.integers(len(names), size=len(names)) for _ in range(RESAMPLES))
    ratios = [tops[draw].sum() / max(bottoms[draw].sum(), 1e-12) for draw in draws]
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(ratios, [tail, 1 - tail])
    return float(low), float(high)
