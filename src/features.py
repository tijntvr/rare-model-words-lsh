"""Pair features for the classifier.

8 fixed features which are the same for every configuration do not depend on the LSH.
The 'identifiers' are the rare title model words that are under the
classifier's own rarity threshold y (tuned only on train, in matcher.tune_matcher), hence
title model words whose frequency in the bootstrap's traning titles is < y. 
"""

import numpy as np
import pandas as pd

from src.representations import jaccard, model_word_frequencies, qgrams, rare_model_words

FEATURE_NAMES = [
    "title_jaccard",          # 1 Jaccard of the cleaned title token sets
    "max_code_similarity",    # 2 highest 3-gram Jaccard over all identifier combinations
    "brand_same",             # 3 both brands known and equal
    "brand_unknown",          # 4 at least one brand unknown
    "size_match",             # 5 both sizes known and within 1 inch
    "size_unknown",           # 6 at least one size unknown
    "refresh_match",          # 7 both refresh rates known and equal
    "refresh_unknown",        # 8 at least one refresh rate unknown
]
CODE_Q = 3


def is_known(value) -> bool:
    """True if a brand / size / refresh value is present."""
    return value is not None and not pd.isna(value)


def product_info(clean: pd.DataFrame, freq_ids: list[int], y: float) -> dict[int, dict]:
    """Per product everything the features need, computed once per bootstrap.

    freq_ids:  the training products from the bootstrap the frecenciec of the model-word
              that define if identifiers are counted on them only.
    y:       rarity threshold of the identifiers (a share, e.g. 0.005).
    """
    frequencies = model_word_frequencies(clean, freq_ids)
    info = {}
    for pid in clean.index:
        title_clean = clean.at[pid, "title_clean"]
        codes = rare_model_words(title_clean, frequencies, y)
        info[pid] = {
            "tokens": set(title_clean.split()),
            "codes": codes,
            "code_grams": [qgrams(code, CODE_Q) for code in sorted(codes)],
            "brand": clean.at[pid, "brand"],
            "size": clean.at[pid, "screen_size"],
            "refresh": clean.at[pid, "refresh_rate"],
        }
    return info


def max_code_similarity(grams_a: list[set[str]], grams_b: list[set[str]]) -> float:
    """Highest Jaccard sim of 3-gram sets over all identifier combinations and 0 if one has none."""
    best = 0.0
    for a in grams_a:
        for b in grams_b:
            best = max(best, jaccard(a, b))
    return best


def pair_features(a: dict, b: dict) -> list[float]:
    """The 8 features of one pair."""
    brand_known = is_known(a["brand"]) and is_known(b["brand"])
    size_known = is_known(a["size"]) and is_known(b["size"])
    refresh_known = is_known(a["refresh"]) and is_known(b["refresh"])
    return [
        jaccard(a["tokens"], b["tokens"]),
        max_code_similarity(a["code_grams"], b["code_grams"]),
        float(brand_known and a["brand"] == b["brand"]),
        float(not brand_known),
        float(size_known and abs(a["size"] - b["size"]) <= 1),
        float(not size_known),
        float(refresh_known and a["refresh"] == b["refresh"]),
        float(not refresh_known),
    ]


def feature_matrix(info: dict[int, dict], pairs: list[tuple[int, int]]) -> np.ndarray:
    """One row of 8 features for each pair."""
    rows = [pair_features(info[i], info[j]) for i, j in pairs]
    return np.array(rows, dtype=float).reshape(len(pairs), len(FEATURE_NAMES))
