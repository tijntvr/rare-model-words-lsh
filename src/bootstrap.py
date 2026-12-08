"""Bootstrap setup.

For every bootstrap we draw N product ids with replacement. train = the unique drawn ids,
test = the ids not drawn. Pairs are only formed within train/test. All things fitted or tuned (word
frequencies, q,  y, the classifier) uses just the training set.
"""

import numpy as np
import pandas as pd

from src.config import BOOTSTRAP_SEEDS
from src.representations import build_sets


def bootstrap_split(product_ids: list[int], seed: int) -> tuple[list[int], list[int]]:
    """Draw ids with replacement.

    Returns (train, test) as described above.
    """
    rng = np.random.default_rng(seed)
    drawn = rng.choice(product_ids, size=len(product_ids), replace=True)
    train = sorted(int(pid) for pid in set(drawn.tolist()))
    test = sorted(set(product_ids) - set(train))
    return train, test


def all_splits(product_ids: list[int], seeds: list[int] = BOOTSTRAP_SEEDS) -> list[dict]:
    """One split per seed with boostrap number, seed and train and test ids"""
    splits = []
    for number, seed in enumerate(seeds, start=1):
        train, test = bootstrap_split(product_ids, seed)
        splits.append({"bootstrap": number, "seed": seed, "train": train, "test": test})
    return splits


def pairs_within(pairs: set[tuple[int, int]], ids: list[int]) -> set[tuple[int, int]]:
    """Pairs whose two products both lie in `ids` (so the ground truth of a certain test set)."""
    id_set = set(ids)
    return {(i, j) for i, j in pairs if i in id_set and j in id_set}


def subset_sets(
    clean: pd.DataFrame,
    split: dict,
    subset: str,
    config: str,
    q: int | None = None,
    y: float | None = None,
) -> dict[int, set[str]]:
    """Sets of the train or test products of one split for one configuration.

    For MSMP+ the title vocabulary is built from the products of the subset itself as done in the paper.
    For RMW / RMW-Q: word frequencies always come from the training products and not test.
    """
    ids = split[subset]
    if config == "MSMP+":
        return build_sets(clean.loc[ids], config)
    all_sets = build_sets(clean, config, q=q, y=y, freq_ids=split["train"])
    return {pid: all_sets[pid] for pid in ids}
