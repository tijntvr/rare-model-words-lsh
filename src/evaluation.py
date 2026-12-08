"""Evaluation metrics.

metrics are computed on unordered pairs (i < j). The 'ground truth' is the cross-shop
true duplicate pairs of the subset and the fraction of comparisons uses all pairs
N(N-1)/2 of the subset as the denominator.

A curve is the list containing fraction + metric points of all (b, r) settings for one
bootstrap. `value_at_fraction` gives the value at a fixed franction. 'Partial_auc
gices a summary of the pc curve over the fractions 0 to 0.05, also used for tuning
"""

import numpy as np
import pandas as pd

AUC_UPPER = 0.05


def lsh_metrics(
    candidates: set[tuple[int, int]], true_pairs: set[tuple[int, int]], n_products: int
) -> dict:
    """quality of candidate set: N_c, fraction of comparisons, D_f, PQ, PC, F1*.

    metric with denominator 0 is equal to 0
    """
    n_candidates = len(candidates)
    d_found = len(candidates & true_pairs)
    all_pairs = n_products * (n_products - 1) // 2

    pq = d_found / n_candidates if n_candidates > 0 else 0.0
    pc = d_found / len(true_pairs) if true_pairs else 0.0
    f1_star = 2 * pq * pc / (pq + pc) if pq + pc > 0 else 0.0
    return {
        "n_products": n_products,
        "d_n": len(true_pairs),
        "n_candidates": n_candidates,
        "fraction": n_candidates / all_pairs if all_pairs > 0 else 0.0,
        "d_found": d_found,
        "pq": pq,
        "pc": pc,
        "f1_star": f1_star,
    }


def pair_metrics(predicted: set[tuple[int, int]], true_pairs: set[tuple[int, int]]) -> dict:
    """Precision, recall and F1 of the final predicted duplicate pairs.

    `true_pairs` is the whole 'ground truth' of the subset (hence including the pairs that LSH missed).
    metric with denominator 0 is equal to 0
    """
    n_correct = len(predicted & true_pairs)
    precision = n_correct / len(predicted) if predicted else 0.0
    recall = n_correct / len(true_pairs) if true_pairs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"n_predicted": len(predicted), "n_correct": n_correct,
            "precision": precision, "recall": recall, "f1": f1}


def value_at_fraction(fractions: list[float], values: list[float], at: float) -> float:
    """Value of curve at certain fraction, with the anchor (0, 0).
    
    Between two points, we interprolate linearly. Beyond last point we carry forward last point.
    """
    points = sorted(zip(fractions, values))
    xs = np.array([0.0] + [point[0] for point in points])
    ys = np.array([0.0] + [point[1] for point in points])
    return float(np.interp(at, xs, ys))


def partial_auc(fractions: list[float], pcs: list[float], upper: float = AUC_UPPER) -> float:
    """Partial AUC over 0 to 'upper', normalized by dividing by 'upper'.
    Curve is cut at upper by linear interprolation, if it ends before last value is carried forward.
    Trapezoid rule is used.
    """
    points = sorted(zip(fractions, pcs))
    xs = np.array([0.0] + [point[0] for point in points])
    ys = np.array([0.0] + [point[1] for point in points])
    inside = xs <= upper
    xs_cut = np.append(xs[inside], upper)
    ys_cut = np.append(ys[inside], value_at_fraction(fractions, pcs, upper))
    return float(np.trapezoid(ys_cut, xs_cut) / upper)


def pc_at_fractions(curve: pd.DataFrame, fractions: list[float]) -> dict:
    """Partial AUC and PC of bootstrap curve at fixed fractions.

    """
    row = {"pauc_pc": partial_auc(curve["fraction"].tolist(), curve["pc"].tolist())}
    for at in fractions:
        row[f"pc@{at:.1%}"] = value_at_fraction(curve["fraction"].tolist(), curve["pc"].tolist(), at)
    return row


def f1_at_fractions(curve: pd.DataFrame, fractions: list[float]) -> dict:
    """Precision, recall and F1 after matching at fixed fractions, for one bootstrap.

    Again the counts are interpolated(number of predicted and of correct pairs, anchor
    (0, 0)). then P = correct / predicted, R = correct / D_n and F1 can be computed from P and R.
    NaN ("not reached") after the end of the curve.
    """
    fractions_seen = curve["fraction"].tolist()
    d_n = curve["d_n"].iloc[0]
    row = {}
    for at in fractions:
        if at > max(fractions_seen):
            precision = recall = f1 = float("nan")
        else:
            predicted = value_at_fraction(fractions_seen, curve["n_predicted"].tolist(), at)
            correct = value_at_fraction(fractions_seen, curve["n_correct"].tolist(), at)
            precision = correct / predicted if predicted > 0 else 0.0
            recall = correct / d_n if d_n > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        row[f"precision@{at:.1%}"] = precision
        row[f"recall@{at:.1%}"] = recall
        row[f"f1@{at:.1%}"] = f1
    return row


def per_bootstrap(rows: pd.DataFrame, summary, **kwargs) -> pd.DataFrame:
    """Apply `summary(curve, **kwargs)` to the curve of every (config, bootstrap).

    Returns one row per (config, bootstrap) with the summary columns.
    """
    table = []
    for (config, bootstrap), curve in rows.groupby(["config", "bootstrap"]):
        row = {"config": config, "bootstrap": bootstrap}
        row.update(summary(curve, **kwargs))
        table.append(row)
    return pd.DataFrame(table)
