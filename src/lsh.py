"""LSH banding on minhash signatures.

All signature is split into b bands of each r rows (note that b * r = n).
Products whose r values in a band are the same land in the same bucket, ; a pair is
a candidate if it shares one bucket of more. Sameshop pairs are then dropped
(cross-shop filter), this is done since we work with the assumption that a shop only lists a product once.
"""

import time
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from src.minhash import N_HASHES, compute_signatures

# All r with b * r = 120, r =1 is not included for computational reasons
R_VALUES = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 30, 40, 60, 120]


def band_settings(n: int = N_HASHES, r_values: list[int] = R_VALUES) -> list[tuple[int, int]]:
    """All (b, r) with b * r = n given r values."""
    return [(n // r, r) for r in r_values if n % r == 0]


def candidate_pairs(ids: list[int], signatures: np.ndarray, b: int, r: int) -> set[tuple[int, int]]:
    """Pairs (i < j) which are identical in at least one band.

    For every  band, a dictionary maps the tuple of a products r signature values to the
    products in that bucket; every pair in a bucket is then a candidate.
    """
    if b * r != signatures.shape[0]:
        raise ValueError("b * r must equal the signature length.")
    shared_bands: Counter = Counter()
    for band in range(b):
        band_rows = signatures[band * r:(band + 1) * r, :]
        buckets: dict[tuple, list[int]] = {}
        for column, pid in enumerate(ids):
            key = tuple(band_rows[:, column].tolist())
            buckets.setdefault(key, []).append(pid)
        for members in buckets.values():
            for i, j in combinations(sorted(members), 2):
                shared_bands[(i, j)] += 1
    return set(shared_bands)


def cross_shop_filter(pairs: set[tuple[int, int]], shops: pd.Series) -> set[tuple[int, int]]:
    """Keep pairs whose products do not come from the same shop."""
    kept = set()
    for i, j in pairs:
        if shops[i] != shops[j]:
            kept.add((i, j))
    return kept


def lsh_candidate_sets(
    sets: dict[int, set[str]], shops: pd.Series, seed: int
) -> tuple[list[dict], float]:
    """Minhash one time and then the candidate pairs per (b, r)).

    Returns ([{'b', 'r', 'candidates', 'lsh_seconds'}, ...], minhash_seconds).
    """
    start = time.perf_counter()
    ids, signatures = compute_signatures(sets, N_HASHES, seed)
    minhash_seconds = time.perf_counter() - start

    settings = []
    for b, r in band_settings():
        start = time.perf_counter()
        candidates = cross_shop_filter(candidate_pairs(ids, signatures, b, r), shops)
        settings.append({"b": b, "r": r, "candidates": candidates,
                         "lsh_seconds": time.perf_counter() - start})
    return settings, minhash_seconds
