# Rare Model Words for LSH Duplicate Detection

Asiignment for the course Text mining and recommender systems. Finding duplicates in TV listings across different shops.
Locality-sensitive hashing (LSH) improves scalability of computationally expensive duplicate detection through pre-selecting 
candidates. This assignment aims to improve on existing methods by using rare titlemodel words as representation (RMW), with an additional extension of
q-grams (RMW-Q). Logistic regression is used as a classifier for duplicates. LSH and Minhasing are implemented from scratch. The MSMP+ paper is reimplemented.

## Method in short

1. **Cleaning** of titles and key-value values: lower casing everything, one same spelling for both inch and
   hertz (`46inch`, `120hz`), shop names are removed, separators inside tokens are removed.
2. **Representation for LSH.** Every product is represented by a set of strings:
   - **RMW** (rare model words): title model words that occur less than 'y' threshold in the training titles + 2 spec tokens;
   `spec:<brand>_<size>`, `spec:<brand>_<size>_<resolution>`
   - **RMW-Q**: q grams of the rare model words + spec tokens
   - **MSMP+** (baseline, Hartveld et al. 2018):  model words from the title also every title model word
   that occurs in its values and decimal numbers from the values.
3. **Minhash** (n = 120 and hash functions h(x) = (a + b·x) mod p) and **LSH** with
   b bands of each r rows (b·r = 120). same shop pairs removed
4. **Classifier**: logistic regression using 8 pair features. Jaccard similarity of the cleaned title and the highest 3-gram
   Jaccard similarity of the rare title model words are used. For brand, screen size and refresh rate there are two binary features each: whether both values match
   and secondly whether at least one value is unknown. Also a brand rule and CV threshold. Lastly transivity.
5. **Evaluation** 10 bootstraps, traning sets are products drawn with replacement with repeats removed, test are those never drawn. All tuning
   only on train. ModelID only used as label

## Structure

```
data/TVs-all-merged.json  data set
src/
  config.py               paths, seeds, tuning grids
  preprocessing.py        loading (modelID seperated as a label), cleaning, extract brand / size / refresh rate
  representations.py      MSMP+, RMW and RMW-Q sets
  minhash.py              hash functions and minhash signatures
  lsh.py                  banding and cross-shop filter
  bootstrap.py            train / test splits
  features.py              8 classifier features
  matcher.py              brand rule, logistic regression, threshold, tuning of y
  clustering.py           transitivity
  evaluation.py           PQ, PC, F1*, precision, recall, F1, partial AUC
  plots.py                figures
scripts/
  run_experiments.py      full pipeline on 10 bootstraps, results -> results/results_<ts>.csv, results/tuning_<ts>.csv
  make_figures.py         tables, figures from the latest results file
results/                  CSVs, tables (tables_<ts>.md)
figures/                  lsh_curves_<ts>.png (PC, PQ, F1*), f1_curves_<ts>.png (precision, recall, F1)
```

## Usage

Python 3.12 or newer. From the project root:

```
python -m venv .venv
.venv\Scripts\activate          
pip install -r requirements.txt

python -m scripts.run_experiments  
python -m scripts.make_figures
```

All random steps use fixed seeds (42 for the shuffle, 42 + b for bootstrap b).

## Main results (test sets, mean over 10 bootstraps)

| | pAUC of PC, fractions [0, 0.05] | PC at 1% of comparisons | F1 at 0.1% of comparisons |
|---|---|---|---|
| MSMP+ | 0.631 | 0.543 | 0.244 |
| RMW | 0.964 | 0.988 | 0.607 |
| RMW-Q | 0.956 | 0.953 | 0.597 |
| classifier on all pairs (no LSH) | – | – | 0.609 |

Full tables: `results/tables_20261126_161538.md`.
