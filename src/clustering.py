"""Transitivity is solved using constrained greedy clustering.

Predicted duplicate pairs are merged into clusters with highest probability first.
We skip merge if two products are from the same shop. 
After this every pair in cluster is a predicted pair, so A = B and
B = C also give A = C. Pairs added this way count for F1 but not as comparisons.
"""

from itertools import combinations

import pandas as pd


def transitive_pairs(
    predicted: dict[tuple[int, int], float], shops: pd.Series
) -> set[tuple[int, int]]:
    """every pairs inside the clusters built from the predicted pairs.

    `predicted` maps a pair (i < j to the corresponding probability.
    """
    cluster_of: dict[int, int] = {}          # product -> cluster id
    members: dict[int, set[int]] = {}        # cluster id -> products
    for i, j in predicted:
        for pid in (i, j):
            if pid not in cluster_of:
                cluster_of[pid] = pid
                members[pid] = {pid}

    order = sorted(predicted.items(), key=lambda item: (-item[1], item[0]))
    for (i, j), _ in order:
        a, b = cluster_of[i], cluster_of[j]
        if a == b:
            continue
        shops_a = {shops[pid] for pid in members[a]}
        shops_b = {shops[pid] for pid in members[b]}
        if shops_a & shops_b:
            continue                          # would put two products of one shop together
        for pid in members[b]:
            cluster_of[pid] = a
        members[a] |= members.pop(b)

    pairs = set()
    for cluster in members.values():
        for i, j in combinations(sorted(cluster), 2):
            pairs.add((i, j))
    return pairs
