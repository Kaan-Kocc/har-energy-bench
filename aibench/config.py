"""Central configuration of the experiment grid.

Every number that defines the experimental protocol lives here, so the protocol
described in the paper can be checked against one file.
"""

# --------------------------------------------------------------------------
# Models compared (all solve the same 6-class HAR classification task)
# --------------------------------------------------------------------------
MODELS = ["LR", "KNN", "SVM", "DT", "RF", "HGB"]

MODEL_NAMES = {
    "LR": "Logistic Regression",
    "KNN": "k-Nearest Neighbors",
    "SVM": "Support Vector Machine (RBF)",
    "DT": "Decision Tree (CART)",
    "RF": "Random Forest",
    "HGB": "Hist. Gradient Boosting",
}

# --------------------------------------------------------------------------
# Data sizes
# --------------------------------------------------------------------------
N_TRAIN_FULL = 7352          # official UCI HAR training split (21 subjects)
N_TEST = 2947                # official test split (9 unseen subjects)

# Training-set sizes for the scaling experiment (E2): geometric grid with
# ratio sqrt(2) between consecutive sizes, from N/16 up to N/sqrt(2).
# The full size N is measured in E1 and is added to the scaling curves.
SCALING_SIZES = [round(N_TRAIN_FULL / 2 ** (k / 2)) for k in range(8, 0, -1)]
# -> [460, 650, 919, 1300, 1838, 2599, 3676, 5199]

# --------------------------------------------------------------------------
# Repetitions (project protocol: at least 5 per configuration)
# --------------------------------------------------------------------------
REPS_MAIN = 10       # E1: full data, for EACH thread setting (1 thread / all cores).
                     # 10 paired blocks allow Wilcoxon tests at alpha = 0.05
REPS_SCALING = 5     # E2: each smaller training size (single thread)

# Thread settings. 1 = strictly sequential execution (primary setting: it is
# what the theoretical complexity analysis assumes and it is portable across
# machines); 0 = all cores (library defaults: BLAS/OpenMP/joblib use every core).
THREADS_MAIN = [1, 0]
THREADS_SCALING = 1

# --------------------------------------------------------------------------
# Measurement settings
# --------------------------------------------------------------------------
MIN_WINDOW_S = 1.0   # operations shorter than this are repeated k times in one
                     # energy window and divided by k (batch protocol)
MAX_BATCH = 10000    # safety upper bound on k
MEASURE_POWER_SECS = 1.0   # CodeCarbon sampling interval
COUNTRY_ISO = "TUR"        # grid carbon intensity used for CO2e (Turkey)
WARMUP_PER_CLASS = 20      # untimed warm-up fit on 20 samples/class before each model

# --------------------------------------------------------------------------
# Quick mode (smoke test, a few minutes): python run_experiments.py --quick
# --------------------------------------------------------------------------
QUICK = {
    "reps_main": 2,
    "reps_scaling": 1,
    "sizes": [460, 1838],
}
