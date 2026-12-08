"""Settings for the whole project"""

from pathlib import Path

# Root of the project (this folder holds all folders with results and code).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "TVs-all-merged.json"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Seed for the shuffle after flattening.
SEED = 42

# Bootstrap b = 1..10 uses seed 42 + b to ensure differert draws, both for its split and for minhash
# the same minhash seed for every configuration within a bootstrap to ensure comparability of the methods.
N_BOOTSTRAPS = 10
BOOTSTRAP_SEEDS = [SEED + b for b in range(1, N_BOOTSTRAPS + 1)]

# Tuning grids (all values are chosen per bootstrap on training data).
Q_GRID = [3, 4]                                  # q-gram length of RMW-Q
LSH_Y_GRID = [0.005, 0.01, 0.02, 0.05]           # rarity threshold y of RMW / RMW-Q
CLASSIFIER_Y_GRID = [0.0025, 0.005, 0.01, 0.02]  # rarity threshold y of the classifiers identifiers
