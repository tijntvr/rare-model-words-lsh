"""Minhash signatures with random hash functions.

Every distinct element of the product sets gets a row number x. Hash function i is
    h_i(x) = (a_i + b_i * x) mod p,
with p the smallest prime larger than the number of rows, a_i random in [0, p) and
b_i random in [1, p). Since p is prime and b_i != 0, each h_i is a permutation of
the rows, so it simulates a random permutation as in the lecture. The signature
entry of a product for hash function i is the minimum of h_i(x) over its rows.
"""

import numpy as np

from src.config import SEED

N_HASHES = 120


def build_universe(sets: list[set[str]], seed: int = SEED) -> dict[str, int]:
    """Map every distinct element to a row number 0..R-1, random order is being fixed with seed.

    with sorted row numbers, similar elements (for example q-grams of one word)
    get neighbouring rows, and the linear hash functions then underestimate the
    Jaccard similarity. Sorting the elements first keeps the result reproducible.
    """
    elements = set()
    for product_set in sets:
        elements |= product_set
    rng = np.random.default_rng(seed)
    rows = rng.permutation(len(elements))
    return {element: int(row) for element, row in zip(sorted(elements), rows)}


def is_prime(m: int) -> bool:
    """Check if m is prime"""
    if m < 2:
        return False
    divisor = 2
    while divisor * divisor <= m:
        if m % divisor == 0:
            return False
        divisor += 1
    return True


def next_prime(m: int) -> int:
    """Smallest prime strictly larger than m."""
    candidate = m + 1
    while not is_prime(candidate):
        candidate += 1
    return candidate


def make_hash_functions(n: int, p: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """n random pairs (a, b) """
    rng = np.random.default_rng(seed)
    a = rng.integers(0, p, size=n)
    b = rng.integers(1, p, size=n)
    return a, b


def compute_signatures(
    sets: dict[int, set[str]], n: int = N_HASHES, seed: int = SEED
) -> tuple[list[int], np.ndarray]:
    """Minhash signature matrix (n rows times one column per non-empty product).

    Products with an empty set get no signature and therefore they can never become LSH
    candidates. Returns the product ids of the columns and the signature matrix.
    """
    universe = build_universe(list(sets.values()), seed)
    p = next_prime(len(universe))
    a, b = make_hash_functions(n, p, seed)

    ids = [pid for pid, product_set in sets.items() if product_set]
    signatures = np.empty((n, len(ids)), dtype=np.int64)
    for column, pid in enumerate(ids):
        rows = np.array([universe[element] for element in sets[pid]], dtype=np.int64)
        # hashes[i, j] = h_i(row j), the signature entry is the minimum over the rows.
        hashes = (a[:, None] + b[:, None] * rows[None, :]) % p
        signatures[:, column] = hashes.min(axis=1)
    return ids, signatures


def estimated_jaccard(signature_a: np.ndarray, signature_b: np.ndarray) -> float:
    """Share of signature entries that agree --> estimates the Jaccard similarity."""
    return float(np.mean(signature_a == signature_b))
