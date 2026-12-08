"""Tables and figures from the newest results/results_<ts>.csv and results/tuning_<ts>.csv.

Outputs (same timestamp as the results file):
    results/tables_<ts>.md        contains all tables (mean ± sd over the 10 bootstraps)
    figures/lsh_curves_<ts>.png   PC, PQ and F1* plotted against the fraction of comparisons
    figures/f1_curves_<ts>.png    precision, recall and F1 after the classifier,
                                  with the all-pairs reference

"""

import sys
from pathlib import Path

import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR
from src.evaluation import f1_at_fractions, pc_at_fractions, per_bootstrap
from src.plots import plot_curves
from src.representations import CONFIGS

PC_FRACTIONS = [0.001, 0.005, 0.01, 0.05]
F1_FRACTIONS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
BASELINE = "MSMP+"


# --- Helpers -------------------------------------------------------------------


def latest(prefix: str) -> Path:
    """The newest results/<prefix>_<timestamp>.csv"""
    paths = sorted(RESULTS_DIR.glob(f"{prefix}_2*.csv"))
    if not paths:
        raise FileNotFoundError(f"No results/{prefix}_*.csv; run scripts.run_experiments first.")
    return paths[-1]


def mean_sd(values: pd.Series, digits: int = 3) -> str:
    """'0.912 ± 0.021', or given as not reached in case any bootstrap is missing (NaN)."""
    if values.isna().any():
        return "not reached"
    return f"{values.mean():.{digits}f} ± {values.std():.{digits}f}"


def markdown_table(table: pd.DataFrame) -> str:
    """ table of dataFrame."""
    lines = ["| " + " | ".join(str(c) for c in table.columns) + " |",
             "|" + "---|" * len(table.columns)]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def mean_curves(rows: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Mean across the bootstraps per config, b, r: mean fraction against mean metric."""
    return rows.groupby(["config", "b", "r"])[["fraction", "n_candidates"] + metrics].mean().reset_index()


def paired_differences(per_boot: pd.DataFrame, column: str, relative: bool = False) -> dict[str, str]:
    """For every bootstrap (config - MSMP+), then mean ± sd and also in how many bootstraps it is larger than zero"""
    wide = per_boot.pivot(index="bootstrap", columns="config", values=column)
    result = {}
    for config in CONFIGS:
        if config == BASELINE:
            continue
        diff = wide[config] - wide[BASELINE]
        if diff.isna().any():
            result[config] = "not reached"
            continue
        text = mean_sd(diff)
        if relative:
            text += f" ({mean_sd(100 * diff / wide[BASELINE], 1)} %)"
        result[config] = f"{text}, higher in {int((diff > 0).sum())}/{len(diff)}"
    return result


# --- LSH (after LSH) ------------------------------------------------------


def lsh_tables(lsh: pd.DataFrame) -> list[str]:
    """Partial AUC, PC at fixed fractions, max F1*, paired differences."""
    per_boot = per_bootstrap(lsh, pc_at_fractions, fractions=PC_FRACTIONS)
    curves = mean_curves(lsh, ["f1_star"])
    paired = paired_differences(per_boot, "pauc_pc", relative=True)
    rows = []
    for config in CONFIGS:
        part = per_boot[per_boot["config"] == config]
        best_r = curves[curves["config"] == config].sort_values("f1_star").iloc[-1]["r"]
        best = lsh[(lsh["config"] == config) & (lsh["r"] == best_r)]["f1_star"]
        row = {"config": config, "pAUC PC [0, 0.05]": mean_sd(part["pauc_pc"]),
               "pAUC vs MSMP+ (paired)": paired.get(config, "–")}
        for at in PC_FRACTIONS:
            row[f"PC@{at:.1%}"] = mean_sd(part[f"pc@{at:.1%}"])
        row["max F1* (r)"] = f"{mean_sd(best)} (r = {int(best_r)})"
        rows.append(row)
    return ["## 1. LSH: partial AUC of PC, PC at fixed fractions and max F1*",
            "PC at a fixed fraction: linear interpolation with anchor (0, 0), carried forward after the end of a "
            "curve. Max F1* = highest F1* on the mean curve (one r per configuration). Paired: per bootstrap "
            "config − MSMP+, then mean ± sd (relative difference in %) and the number of bootstraps where it is > 0.",
            markdown_table(pd.DataFrame(rows))]


def tuning_tables(results: pd.DataFrame, tuning: pd.DataFrame) -> list[str]:
    """The chosen (q, y) for every bootstrap, the train grid, and products also without a rare word."""
    first = results.groupby("bootstrap").first().reset_index()
    chosen = pd.DataFrame({
        "bootstrap": first["bootstrap"], "seed": first["seed"],
        "RMW-Q q": first["chosen_q"].astype(int),
        "RMW / RMW-Q y": [f"{y:.1%}" for y in first["chosen_y"]],
        "classifier y": [f"{y:.2%}" for y in first["classifier_y"]],
    })
    for column in [c for c in results.columns if c.startswith("cv_f1_y")]:
        chosen[column.replace("cv_f1_y", "classifier CV F1, y = ")] = [f"{v:.3f}" for v in first[column]]

    grid = []
    for (q, y), part in tuning.groupby(["q", "y"]):
        paucs = per_bootstrap(part.assign(config="RMW-Q"), pc_at_fractions, fractions=[])["pauc_pc"]
        grid.append({"q": int(q), "y": f"{y:.1%}", "train pAUC PC (RMW-Q)": mean_sd(paucs)})

    counts = pd.DataFrame({
        "test products": [mean_sd(first.groupby("bootstrap")["n_products"].first(), 1)],
        "without a rare word": [mean_sd(first["n_no_identifier"], 1)],
        "true test pairs (D_n)": [mean_sd(first["d_n"], 1)],
        "true pairs with such a product": [mean_sd(first["gt_pairs_no_identifier"], 1)],
    })
    return ["## 2. Values chosen on the training set",
            "RMW-Q: (q, y) by the train partial AUC of PC (ties to the first grid value); RMW uses the same y. "
            "Classifier: y by 5-fold cross-validated F1 on the training pairs (ties to the smallest y).",
            markdown_table(chosen),
            "### Train grid of RMW-Q (mean ± sd over bootstraps)",
            markdown_table(pd.DataFrame(grid)),
            "### Test products without a rare title model word (chosen y; labels used only for counting)",
            markdown_table(counts)]


# --- After the classifier --------------------------------------------------------


def f1_tables(lsh: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """F1 and P / R at fixed fractions, and also the paired differences."""
    after = per_bootstrap(lsh, f1_at_fractions, fractions=F1_FRACTIONS)
    labels = [f"{at:.1%}" for at in F1_FRACTIONS]

    f1_rows, pr_rows, diff_rows = [], [], []
    for config in CONFIGS:
        part = after[after["config"] == config]
        f1_rows.append({"config": config, **{f: mean_sd(part[f"f1@{f}"]) for f in labels}})
        pr_rows.append({"config": config, **{
            f: ("not reached" if part[f"f1@{f}"].isna().any()
                else f"{part[f'precision@{f}'].mean():.2f} / {part[f'recall@{f}'].mean():.2f}") for f in labels}})
    for config in CONFIGS[1:]:
        diff_rows.append({"config": f"{config} − MSMP+", **{
            f: paired_differences(after, f"f1@{f}")[config] for f in labels}})

    fraction = reference["fraction"].mean()
    f1_rows.append({"config": f"all pairs (fraction {fraction:.2f})", **{f: mean_sd(reference["f1"]) for f in labels}})
    pr_rows.append({"config": "all pairs", **{
        f: f"{reference['precision'].mean():.2f} / {reference['recall'].mean():.2f}" for f in labels}})

    return ["## 3. After the classifier: F1 at fixed fractions",
            "The numbers of predicted and of correct pairs are interpolated at the fraction (anchor (0, 0)); "
            "P, R and F1 follow from them. 'not reached' if one bootstrap does not reach the fraction.",
            markdown_table(pd.DataFrame(f1_rows)),
            "### Precision / recall (means)", markdown_table(pd.DataFrame(pr_rows)),
            "### Paired F1 differences (per bootstrap config − MSMP+)", markdown_table(pd.DataFrame(diff_rows))]


def checks(lsh: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """Some sanity checks, recall <= PC, and F1 at the largest fraction close to the all-pairs F1."""
    lines = [f"- recall <= PC in all {len(lsh)} rows: "
             f"{'OK' if (lsh['recall'] <= lsh['pc'] + 1e-12).all() else 'FAIL'}"]
    curves = mean_curves(lsh, ["f1", "pc"])
    for config in CONFIGS:
        top = curves[curves["config"] == config].sort_values("fraction").iloc[-1]
        lines.append(f"- {config} at its largest fraction ({top['fraction']:.4f}, r = {int(top['r'])}, PC "
                     f"{top['pc']:.3f}): F1 {top['f1']:.3f} vs all pairs {reference['f1'].mean():.3f}")
    return ["## 4. Checks", "\n".join(lines)]


# --- Main ----------------------------------------------------------------------


def main(results_path: Path) -> None:
    """Write the tables and the two figures."""
    stamp = results_path.stem.replace("results_", "")
    results = pd.read_csv(results_path)
    tuning = pd.read_csv(RESULTS_DIR / f"tuning_{stamp}.csv")
    lsh = results[results["config"].isin(CONFIGS)]
    reference = results[results["config"] == "all pairs"]

    sections = [f"# Results (test sets, mean ± sd over {results['bootstrap'].nunique()} bootstraps)",
                f"Source: `results/{results_path.name}`, `results/tuning_{stamp}.csv`."]
    sections += lsh_tables(lsh) + tuning_tables(results, tuning) + f1_tables(lsh, reference) + checks(lsh, reference)
    text = "\n\n".join(sections) + "\n"
    table_path = RESULTS_DIR / f"tables_{stamp}.md"
    table_path.write_text(text, encoding="utf-8")
    print(text)

    FIGURES_DIR.mkdir(exist_ok=True)
    figure = plot_curves(mean_curves(lsh, ["pc", "pq", "f1_star"]), ("pc", "pq", "f1_star"))
    figure.savefig(FIGURES_DIR / f"lsh_curves_{stamp}.png", dpi=200)
    reference_values = {m: reference[m].mean() for m in ("precision", "recall", "f1")}
    figure = plot_curves(mean_curves(lsh, ["precision", "recall", "f1"]), ("precision", "recall", "f1"),
                         reference=reference_values)
    figure.savefig(FIGURES_DIR / f"f1_curves_{stamp}.png", dpi=200)
    print(f"saved {table_path.name}, figures/lsh_curves_{stamp}.png, figures/f1_curves_{stamp}.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else latest("results"))
