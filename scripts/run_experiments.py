"""Run everything on 10 bootstraps and also save the results.

Per bootstrap ( we use seed 42 + b for the split and for minhash):
  1. Tuning RMW-Q on the training set: (q, y) from Q_GRID x LSH_Y_GRID by the partial
     AUC of PC over fractions [0, 0.05]. RMW uses the same y.
  2. Training the classifier also on the training set, this has its own y chosen from
     CLASSIFIER_Y_GRID by cross validated F1 (five fold).
  3. On the test set, for every method and every setting LSH candidates -->
     -> PQ, PC, F1*, then brand rule + classifier +
     threshold -> transitivity -> precision, recall, F1. also classifier on all
     cross-shop test pairs ("all pairs", no LSH) as reference.

Outputs: results/tuning_<ts>.csv   training sweep of the (q, y) grid of RMW-Q
         results/results_<ts>.csv  one row for every (bootstrap, config, b, r) on the test sets
                              plus also one "all pairs" row per bootstrap

Run from the project root:
    python -m scripts.run_experiments
"""

import time
from datetime import datetime

import pandas as pd

from src.bootstrap import all_splits, pairs_within, subset_sets
from src.clustering import transitive_pairs
from src.config import LSH_Y_GRID, Q_GRID, RESULTS_DIR
from src.evaluation import lsh_metrics, pair_metrics, partial_auc
from src.features import FEATURE_NAMES
from src.lsh import lsh_candidate_sets
from src.matcher import cross_shop_pairs, predicted_duplicates, score_pairs, tune_matcher
from src.preprocessing import clean_products, cross_shop_duplicate_pairs, load_products
from src.representations import CONFIGS, products_without_identifier


def lsh_rows(sets: dict[int, set[str]], shops: pd.Series, true_pairs: set, seed: int) -> list[dict]:
    """LSH with all (b, r) for one subset"""
    settings, minhash_seconds = lsh_candidate_sets(sets, shops, seed)
    rows = []
    for setting in settings:
        row = {"b": setting["b"], "r": setting["r"]}
        row.update(lsh_metrics(setting["candidates"], true_pairs, len(sets)))
        row.update({"minhash_seconds": minhash_seconds, "lsh_seconds": setting["lsh_seconds"],
                    "candidates": setting["candidates"]})
        rows.append(row)
    return rows


def tune_lsh_on_train(clean: pd.DataFrame, true_pairs: set, split: dict) -> tuple[dict, pd.DataFrame]:
    
    """
    Running (q, y) grid of RMW-Q on the training set and picking the best values
    Any ties go to first grid value (smallest).
    """
    train_true = pairs_within(true_pairs, split["train"])
    rows = []
    best_q, best_y, best_auc = None, None, -1.0
    for q in Q_GRID:
        for y in LSH_Y_GRID:
            sets = subset_sets(clean, split, "train", "RMW-Q", q=q, y=y)
            sweep = lsh_rows(sets, clean["shop"], train_true, split["seed"])
            for row in sweep:
                del row["candidates"]
                row.update({"bootstrap": split["bootstrap"], "seed": split["seed"], "q": q, "y": y})
            rows.extend(sweep)
            auc = partial_auc([row["fraction"] for row in sweep], [row["pc"] for row in sweep])
            if auc > best_auc:
                best_q, best_y, best_auc = q, y, auc
    return {"q": best_q, "y": best_y}, pd.DataFrame(rows)


def matcher_columns(candidates: set, matcher: dict, clean: pd.DataFrame, info: dict, test_true: set) -> dict:
    """brand rule, classifyer and threshold on candidates. Then transitivity and metrics.
    """
    start = time.perf_counter()
    scores = score_pairs(matcher, clean, info, list(candidates))
    predicted = predicted_duplicates(scores, matcher["threshold"])
    final = transitive_pairs(predicted, clean["shop"])
    seconds = time.perf_counter() - start

    columns = pair_metrics(final, test_true)
    columns["matcher_seconds"] = seconds
    return columns


def run_bootstrap(clean: pd.DataFrame, true_pairs: set, split: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1-3 of above for one bootstrap
    """
    choices, tuning = tune_lsh_on_train(clean, true_pairs, split)
    matcher, info, classifier_y, cv_f1_by_y = tune_matcher(clean, split["train"], true_pairs, split["seed"])
    test_true = pairs_within(true_pairs, split["test"])

    rows = []
    for config in CONFIGS:
        q = choices["q"] if config == "RMW-Q" else None
        y = choices["y"] if config in ("RMW", "RMW-Q") else None
        sets = subset_sets(clean, split, "test", config, q=q, y=y)
        for row in lsh_rows(sets, clean["shop"], test_true, split["seed"]):
            candidates = row.pop("candidates")
            row.update({"config": config, "q": q, "y": y,
                        "n_empty": sum(1 for product_set in sets.values() if not product_set)})
            row.update(matcher_columns(candidates, matcher, clean, info, test_true))
            rows.append(row)

    # the reference, so the classifier on all cross-shop test pairs (no LSH).
    all_pairs = set(cross_shop_pairs(split["test"], clean["shop"]))
    row = {"config": "all pairs"}
    row.update(lsh_metrics(all_pairs, test_true, len(split["test"])))
    row.update(matcher_columns(all_pairs, matcher, clean, info, test_true))
    rows.append(row)

    table = pd.DataFrame(rows)
    # counting amount of test products without a rare word and amount of true duplicate pairs with such a prodcuct
    # only for reporting
    without = set(products_without_identifier(clean, split["test"], split["train"], choices["y"]))
    table["n_no_identifier"] = len(without)
    table["gt_pairs_no_identifier"] = sum(1 for i, j in test_true if i in without or j in without)
    # Choices made on the training set, and the classifier.
    table["chosen_q"] = choices["q"]
    table["chosen_y"] = choices["y"]
    table["classifier_y"] = classifier_y
    for y, cv_f1 in cv_f1_by_y.items():
        table[f"cv_f1_y{y:.2%}"] = cv_f1
    table["matcher_threshold"] = matcher["threshold"]
    table["intercept"] = float(matcher["model"].intercept_[0])
    for name, coefficient in zip(FEATURE_NAMES, matcher["model"].coef_[0]):
        table[f"coef_{name}"] = float(coefficient)
    table.insert(0, "bootstrap", split["bootstrap"])
    table.insert(1, "seed", split["seed"])
    return table, tuning


def main() -> None:
    """all the bootstraps, results are saved in csv files"""
    start = time.perf_counter()
    products, labels = load_products()
    clean = clean_products(products)
    true_pairs = cross_shop_duplicate_pairs(labels, clean["shop"])

    tables, tunings = [], []
    for split in all_splits(list(clean.index)):
        table, tuning = run_bootstrap(clean, true_pairs, split)
        tables.append(table)
        tunings.append(tuning)
        print(f"bootstrap {split['bootstrap']:2d}: RMW-Q q = {table['chosen_q'].iloc[0]}, "
              f"y = {table['chosen_y'].iloc[0]:.1%}; classifier y = {table['classifier_y'].iloc[0]:.2%} "
              f"({time.perf_counter() - start:.0f} s)")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(exist_ok=True)
    for name, frames in (("results", tables), ("tuning", tunings)):
        path = RESULTS_DIR / f"{name}_{stamp}.csv"
        if path.exists():
            raise FileExistsError(path)
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        print(f"saved {path.name}")
    print(f"done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
