"""Load, flatten, shuffle and clean the TV data set we have.

Part 1 (loading): the JSON file has modelID's as unique identifyer. 
modelID is just a label: `load_products` returns it in a separate Series, 
so the product table that the pipeline works with never contains it.

Part 2 (cleaning): clean titles and key-value values. 
Extract brand, screen size and refresh rate. No function here sees the labels.
Only MSMP+ baseline uses cleaned values and fallbacks for brand / size / refresh rate; own LSH representations use titles only. """

import json
import re
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import DATA_PATH, SEED


def load_raw(path: Path = DATA_PATH) -> dict[str, list[dict]]:
    """Read the JSON file that is given."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def flatten(raw: dict[str, list[dict]]) -> list[dict]:
    """Make the modelID into a flat list, one record per product.

    Record contains keys shop, title, features, url
    and model_id (label).
    """
    records = []
    for descriptions in raw.values():
        for description in descriptions:
            record = {
                "shop": description["shop"],
                "title": description["title"],
                "features": description["featuresMap"],
                "url": description["url"],
                "model_id": description["modelID"],
            }
            records.append(record)
    return records


def shuffle_records(records: list[dict], seed: int = SEED) -> list[dict]:
    """Randomize the record. Needed as JSOn is grouped by modelID. So order leaks labels."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    return [records[i] for i in order]


def load_products(path: Path = DATA_PATH, seed: int = SEED) -> tuple[pd.DataFrame, pd.Series]:
    """Load, flatten and shuffle the data using aboce functions

    Returns
    -------
    products : DataFrame with index product_id (0..N-1, in shuffled order) and columns shop, title, features, url. No modelID.
    labels: Series of model_id for the same index. For use in training labels and evaluation only.
    """
    records = shuffle_records(flatten(load_raw(path)), seed)
    products = pd.DataFrame(records)
    products.index.name = "product_id"
    labels = products.pop("model_id")
    return products, labels


def duplicate_pairs(labels: pd.Series) -> set[tuple[int, int]]:
    """All unordered pairs (i, j), of product_ids that share a modelID.

    Includes same-shop pairs still. For the ground truth we will use
    `cross_shop_duplicate_pairs`.
    """
    groups: dict[str, list[int]] = {}
    for product_id, model_id in labels.items():
        groups.setdefault(model_id, []).append(int(product_id))

    pairs = set()
    for ids in groups.values():
        for i, j in combinations(sorted(ids), 2):
            pairs.add((i, j))
    return pairs


def cross_shop_duplicate_pairs(labels: pd.Series, shops: pd.Series) -> set[tuple[int, int]]:
    """Ground truth: duplicate pairs from two different shops, because same shop duplicatea not possible.

    This is used for evaluation and for the LR training labels 
    """
    pairs = set()
    for i, j in duplicate_pairs(labels):
        if shops[i] != shops[j]:
            pairs.add((i, j))
    return pairs


# ---------------------------------------------------------------------------
# Part 2: cleaning
# ---------------------------------------------------------------------------

BRAND_KEYS = ["Brand", "Brand Name", "Brand Name:"]
SIZE_KEYS = ["Screen Size Class", "Screen Size"]
REFRESH_KEYS = ["Screen Refresh Rate", "Refresh Rate"]

# Spelling variations of the same brand.
BRAND_ALIASES = {
    "lg electronics": "lg",
    "pansonic": "panasonic",
    "jvc tv": "jvc",
    "sceptre inc": "sceptre",
}

# Fixed brand list:
KNOWN_BRANDS = {
    "affinity", "coby", "compaq", "craig", "elo", "epson", "haier", "hannspree",
    "hello kitty", "hisense", "hp", "jvc", "lg", "magnavox", "mitsubishi", "naxa",
    "nec", "optoma", "panasonic", "philips", "proscan", "pyle", "rca", "samsung",
    "sansui", "sanyo", "sceptre", "seiki", "sharp", "sigmac", "sony", "sunbritetv",
    "supersonic", "toshiba", "upstar", "viewsonic", "vizio", "westinghouse",
    "insignia", "dynex", "tcl", "contex", "venturer", "gpx", "viore", "avue",
    "azend", "hiteker", "curtisyoung",
}

SHOP_NAME_PATTERN = r"\s*-?\s*\b(?:newegg\.com|best buy|thenerds\.net|amazon\.com)\s*-?\s*"
# Diagonal sizes such as '(54.6" Diag.)' or the garbled '45910" Diag.'.
DIAGONAL_PATTERN = r"\(?\s*\d[\d.]*\s*(?:\"|”|''|-?\s?inch(?:es)?)?\s*diag\.?\s*\)?"
INCH_PATTERN = r"(\d)\s*-?\s*(?:\"|”|''|inches|inch)"
HZ_PATTERN = r"(\d)\s*-?\s*(?:hertz|hz)\b"


def remove_shop_names(title: str) -> str:
    """Remove the names of the shops and the ' - ' next to them from title"""
    return re.sub(SHOP_NAME_PATTERN, " ", title, flags=re.IGNORECASE)


def remove_diagonal_sizes(title: str) -> str:
    """Remove diagonal-size fragments, the Class size stays in the title.

    Example: 'Samsung 46" Class 45910" Diag. LED' would become 'Samsung 46" Class  LED'.
    """
    return re.sub(DIAGONAL_PATTERN, " ", title, flags=re.IGNORECASE)


def normalise_units(text: str) -> str:
    """Write all the inch and hertz variants as 'inch' / 'hz'.

    Examples: '46"' / '46 Inch' / '46-inch' -> '46inch'; '120 Hz' -> '120hz'.
    Note that this functions expects lowercase text.
    """
    text = re.sub(INCH_PATTERN, r"\1inch", text)
    text = re.sub(HZ_PATTERN, r"\1hz", text)
    return text


def clean_text(text: str) -> str:
    """Lowercase, normalise units, drop non-ASCII, join separators, remove punctuation.

    Steps in order:
    1. lowercase; 
    2. normalise inch/hz (before step 3, because '”' is non-ASCII); 
    3. drop non-ASCII characters (e.g. a broken trademark sign); 
    4. join hyphens and slashes inside tokens: 'kdl-55ex640' -> 'kdl55ex640';
    5. replace other punctuation with space, keep '.' between two digits; 
    6. collapse multiple spaces.
    """
    text = text.lower()
    text = normalise_units(text)
    text = text.encode("ascii", errors="ignore").decode("ascii")
    text = re.sub(r"(?<=[a-z0-9])[-/](?=[a-z0-9])", "", text)
    text = re.sub(r"[^a-z0-9.\s]", " ", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_title(title: str) -> str:
    """Clean title using above funtions"""
    return clean_text(remove_diagonal_sizes(remove_shop_names(title)))


def clean_features(features: dict[str, str]) -> dict[str, str]:
    """ `clean_text` for every value; keys stay unchanged for lookups."""
    return {key: clean_text(value) for key, value in features.items()}


def normalise_brand(value: str) -> str:
    """Clean brand value and map known spelling variants to one constitent name."""
    brand = clean_text(value)
    return BRAND_ALIASES.get(brand, brand)


def extract_brand(title_clean: str, features: dict[str, str]) -> str | None:
    """Brand from a brand key, back up option is the first title token in KNOWN_BRANDS.

    Returns None if the brand is not known.
    """
    for key in BRAND_KEYS:
        if key in features:
            brand = normalise_brand(features[key])
            if brand:
                return brand
    for token in title_clean.split():
        if token in KNOWN_BRANDS:
            return token
    return None


def find_number_before(unit: str, text: str) -> float | None:
    """First number directly followed by `unit` so '46inch' -> 46.0), or None."""
    match = re.search(r"\b(\d+(?:\.\d+)?)" + unit + r"\b", text)
    if match is None:
        return None
    return float(match.group(1))


def extract_screen_size(title_clean: str, features_clean: dict[str, str]) -> float | None:
    """Screen size in inches: Class size from the title, else a size key, else None."""
    size = find_number_before("inch", title_clean)
    for key in SIZE_KEYS:
        if size is None and key in features_clean:
            size = find_number_before("inch", features_clean[key])
    return size


def extract_refresh_rate(title_clean: str, features_clean: dict[str, str]) -> float | None:
    """Refresh rate in Hz: from the title, else a refresh-rate key, else None."""
    rate = find_number_before("hz", title_clean)
    for key in REFRESH_KEYS:
        if rate is None and key in features_clean:
            rate = find_number_before("hz", features_clean[key])
    return rate


def clean_products(products: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of `products` with cleaned text and also extracte dattributes.

    New columns: title_clean, features_clean, brand, screen_size, refresh_rate
    """
    clean = products.copy()
    clean["title_clean"] = [clean_title(title) for title in products["title"]]
    clean["features_clean"] = [clean_features(features) for features in products["features"]]

    brands, sizes, rates = [], [], []
    for title_clean, features_clean in zip(clean["title_clean"], clean["features_clean"]):
        brands.append(extract_brand(title_clean, features_clean))
        sizes.append(extract_screen_size(title_clean, features_clean))
        rates.append(extract_refresh_rate(title_clean, features_clean))
    # dtype=object keeps None for unknown brands.
    clean["brand"] = pd.Series(brands, index=clean.index, dtype=object)
    clean["screen_size"] = sizes
    clean["refresh_rate"] = rates
    return clean


def brands_conflict(brand_a: str | None, brand_b: str | None) -> bool:
    """Hard rule (MSM): True if both brands are known and different."""
    return brand_a is not None and brand_b is not None and brand_a != brand_b
