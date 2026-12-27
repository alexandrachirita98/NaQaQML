from __future__ import annotations

import numpy as np

FRACTIONS = (0.10, 0.25, 0.50, 1.00)
# The fractions are chosen to be powers of 2, so that they can be used to create nested subsets of the data. For example, if we have a dataset of 1000 images, then the 10% subset will contain 100 images, the 25% subset will contain 250 images, the 50% subset will contain 500 images, and the 100% subset will contain all 1000 images. This allows us to easily create nested subsets of the data for training and evaluation.
def stratified_subset(labels, fraction: float, seed: int) -> np.ndarray:

    if not 0.0 < fraction <= 1.0:
        raise ValueError(f'fraction must be in (0, 1], got {fraction}')

    labels = np.asarray(labels).reshape(-1)
    chosen = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        # Seeded per (seed, class): the permutation does not shift when another
        # class's count changes, which is what keeps fractions nested.
        order = np.random.default_rng([seed, int(cls)]).permutation(idx)
        # max(1, ...) so a rare class never vanishes entirely at 10%.
        k = max(1, int(round(fraction * len(idx))))
        chosen.append(order[:k])
    return np.sort(np.concatenate(chosen))
