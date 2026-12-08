"""Product representations for LSH: One set of strings for each product.

Setups:
MSMP+  title model words + title model words found in the values
         + decimal value model words (numeric part only)
    RMW rare title model words as single tokens + special tokens
    RMW-Q q-grams of rare title model words + spec tokens

A title model word is “rare” if it occurs in fewer than y of the TRAINING titles (words not seen in training are considered rare). 
The spec tokens ‘spec:<brand>_<size>’ and ‘spec:<brand>_<size>_<resolution>’ allow products with no rare word to become candidates.

All functions operate on the output of `preprocessing.clean_products`, none of them seeing the labels.""
"""

import re
from collections import Counter

import pandas as pd

# Title model word applied to whole cleaned tokens.
TITLE_MODEL_WORD = re.compile(r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*")
# MSMP+ value model word: a decimal number,
# alone or followed by letters ('20.8', '20.8lbs'), only the numeric part kept
# Follow the paper's text ("we only add decimal numbers")
DECIMAL_VALUE_WORD = re.compile(r"^\d+\.\d+[a-zA-Z]*$")
NUMERIC_PART = re.compile(r"^\d+\.\d+")

RESOLUTIONS = {"480p", "720p", "1080p", "1080i", "2160p", "4k"}
SPEC_PREFIX = "spec:"
CONFIGS = ["MSMP+", "RMW", "RMW-Q"]


# --- MSMP+ baseline ------------------------------------------------------------


def title_model_words(title_clean: str) -> set[str]:
    """Cleaned-title tokens that  match the title model-word regex."""
    words = set()
    for token in title_clean.split():
        if TITLE_MODEL_WORD.fullmatch(token):
            words.add(token)
    return words


def value_model_words(features_clean: dict[str, str]) -> set[str]:
    """MSMP+ value model words: decimal numbers with an optional unit, numeric part only.
    """
    words = set()
    for value in features_clean.values():
        for token in value.split():
            if DECIMAL_VALUE_WORD.match(token):
                words.add(NUMERIC_PART.match(token).group(0))
    return words


def title_vocabulary(clean: pd.DataFrame) -> set[str]:
    """All title model words of the products being procesed (MW_title in MSMP+)."""
    vocabulary = set()
    for title_clean in clean["title_clean"]:
        vocabulary |= title_model_words(title_clean)
    return vocabulary


def msmp_plus_set(title_clean: str, features_clean: dict[str, str], vocabulary: set[str]) -> set[str]:
    """MSMP+ (Algorithm 1 of the paper): own title model words, plus words from the
    title vocabulary that occur as a token in this product's values, plus the
    value model words.
    """
    words = title_model_words(title_clean)
    for value in features_clean.values():
        for token in value.split():
            if token in vocabulary:
                words.add(token)
    words |= value_model_words(features_clean)
    return words


# --- Rare title model words (RMW, RMW-Q) ---------------------------------------


def model_word_frequencies(clean: pd.DataFrame, freq_ids: list[int]) -> dict[str, float]:
    """share of the products in `freq_ids` (the training set) whose cleaned title
    has each title model word. a word counts once per product."""
    counts: Counter = Counter()
    for pid in freq_ids:
        counts.update(title_model_words(clean.at[pid, "title_clean"]))
    return {word: count / len(freq_ids) for word, count in counts.items()}


def rare_model_words(title_clean: str, frequencies: dict[str, float], y: float) -> set[str]:
    """The title model words with training frequency < y (y as a share, e.g. 0.01).
    Words never seen in training count as rare (kept)."""
    rare = set()
    for word in title_model_words(title_clean):
        if frequencies.get(word, 0.0) < y:
            rare.add(word)
    return rare


def qgrams(token: str, q: int) -> set[str]:
    """All substrings of length q"""
    grams = set()
    for start in range(len(token) - q + 1):
        grams.add(token[start:start + q])
    return grams


def rare_qgram_set(rare_words: set[str], q: int) -> set[str]:
    """RMW-Q: union of the q-grams of the rare model words (words shorter than q give none)."""
    grams = set()
    for word in rare_words:
        grams |= qgrams(word, q)
    return grams


def extract_resolution(title_clean: str) -> str | None:
    """take the first resolution token in the cleaned title (e.g. '1080p'), or None."""
    for token in title_clean.split():
        if token in RESOLUTIONS:
            return token
    return None


def spec_tokens(brand: str | None, size: float | None, resolution: str | None) -> set[str]:
    """'two specs: spec:<brand>_<size>' and 'spec:<brand>_<size>_<resolution>'.

    Only tokens for which parts are all known are return.
    """
    if brand is None or size is None or pd.isna(size):
        return set()
    size_text = str(int(size)) if float(size).is_integer() else str(size)
    base = SPEC_PREFIX + brand.replace(" ", "_") + "_" + size_text
    tokens = {base}
    if resolution is not None:
        tokens.add(base + "_" + resolution)
    return tokens


def products_without_identifier(
    clean: pd.DataFrame, ids: list[int], freq_ids: list[int], y: float
) -> list[int]:
    """Used to later explain where method struggles: the products in `ids` without any rare title model word
    (frequencies counted on `freq_ids`, the training set)."""
    frequencies = model_word_frequencies(clean, freq_ids)
    without = []
    for pid in ids:
        if not rare_model_words(clean.at[pid, "title_clean"], frequencies, y):
            without.append(pid)
    return without


# --- One entry point -----------------------------------------------------------


def build_sets(
    clean: pd.DataFrame,
    config: str,
    q: int | None = None,
    y: float | None = None,
    freq_ids: list[int] | None = None,
) -> dict[int, set[str]]:
    """The set of every product in `clean` for one configuration.

    MSMP+    title vocabulary comes from the products in `clean` (the subset
            being processed, as in the paper); q, y, freq_ids are not used for this.
    RMW     does need y; RMW-Q needs both q and y. word frequencies are counted on
            `freq_ids` (the training set; default is all products in `clean`).
    A product without any rare words and without spec tokens gets an empty set and can
    never become a LSH candidate.
    """
    sets: dict[int, set[str]] = {}
    if config == "MSMP+":
        vocabulary = title_vocabulary(clean)
        for pid in clean.index:
            sets[pid] = msmp_plus_set(clean.at[pid, "title_clean"], clean.at[pid, "features_clean"], vocabulary)
        return sets
    if config not in ("RMW", "RMW-Q"):
        raise ValueError(f"Unknown configuration {config}.")
    if y is None or (config == "RMW-Q" and q is None):
        raise ValueError("RMW needs y; RMW-Q needs q and y.")

    if freq_ids is None:
        freq_ids = list(clean.index)
    frequencies = model_word_frequencies(clean, freq_ids)
    for pid in clean.index:
        title_clean = clean.at[pid, "title_clean"]
        rare = rare_model_words(title_clean, frequencies, y)
        product_set = set(rare) if config == "RMW" else rare_qgram_set(rare, q)
        resolution = extract_resolution(title_clean)
        product_set |= spec_tokens(clean.at[pid, "brand"], clean.at[pid, "screen_size"], resolution)
        sets[pid] = product_set
    return sets


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity, 0 if both sets are empty."""
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)
