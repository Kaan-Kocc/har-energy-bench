"""Model factory and model-size / structure descriptors.

Hyper-parameters are fixed (scikit-learn defaults unless stated) so that the
comparison measures the algorithms, not a tuning budget. The same
standardised inputs are given to every model (StandardScaler fitted on the
training subset, applied outside the measured windows).
"""

from __future__ import annotations

import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Human-readable hyper-parameters (used for the paper table and README)
HYPERPARAMS = {
    "LR": "multinomial, L2, C=1.0, solver=L-BFGS, max_iter=1000, tol=1e-4",
    "KNN": "k=5, uniform weights, Euclidean, brute-force search",
    "SVM": "RBF kernel, C=1.0, gamma='scale', one-vs-one (LIBSVM/SMO), cache=200 MB",
    "DT": "CART, Gini, fully grown (no depth limit)",
    "RF": "100 trees, max_features=sqrt(d), bootstrap, fully grown",
    "HGB": "100 iterations, lr=0.1, 31 leaves, 255 bins, no early stopping",
}


def build(name: str, seed: int, n_jobs: int):
    """Return an unfitted estimator.

    n_jobs: -1 = all cores, 1 = single thread (joblib-parallel models only;
    BLAS/OpenMP threads are set through environment variables by the runner).
    """
    if name == "LR":
        return LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4)
    if name == "KNN":
        return KNeighborsClassifier(
            n_neighbors=5, weights="uniform", algorithm="brute",
            metric="euclidean", n_jobs=n_jobs,
        )
    if name == "SVM":
        return SVC(C=1.0, kernel="rbf", gamma="scale", cache_size=200,
                   decision_function_shape="ovr", random_state=seed)
    if name == "DT":
        return DecisionTreeClassifier(criterion="gini", random_state=seed)
    if name == "RF":
        return RandomForestClassifier(
            n_estimators=100, max_features="sqrt", bootstrap=True,
            n_jobs=n_jobs, random_state=seed,
        )
    if name == "HGB":
        return HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=31, max_bins=255,
            early_stopping=False, random_state=seed,
        )
    raise ValueError(f"unknown model {name}")


def describe_fitted(name: str, model, n_features: int) -> dict:
    """Size and structure of a fitted model.

    model_bytes : size of the pickled model (universal storage measure)
    n_stored    : number of numeric values the model must keep for inference
                  (coefficients, stored samples, support vectors, tree nodes)
    plus model-specific structure used in the complexity discussion.
    """
    info = {"model_bytes": len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))}
    if name == "LR":
        info["n_stored"] = int(model.coef_.size + model.intercept_.size)
        info["n_iter"] = int(np.max(model.n_iter_))
    elif name == "KNN":
        n_fit = int(model.n_samples_fit_)
        info["n_stored"] = n_fit * n_features
        info["n_samples_stored"] = n_fit
    elif name == "SVM":
        n_sv = int(model.support_vectors_.shape[0])
        info["n_sv"] = n_sv
        info["n_stored"] = int(n_sv * n_features + model.dual_coef_.size + model.intercept_.size)
    elif name == "DT":
        t = model.tree_
        info["n_nodes"] = int(t.node_count)
        info["n_leaves"] = int(model.get_n_leaves())
        info["depth"] = int(model.get_depth())
        info["n_stored"] = int(t.node_count)
    elif name == "RF":
        nodes = [e.tree_.node_count for e in model.estimators_]
        depths = [e.get_depth() for e in model.estimators_]
        info["n_trees"] = len(nodes)
        info["n_nodes"] = int(np.sum(nodes))
        info["depth"] = float(np.mean(depths))
        info["n_stored"] = int(np.sum(nodes))
    elif name == "HGB":
        # model._predictors: list (iterations) of lists (one tree per class)
        preds = [p for it in model._predictors for p in it]
        info["n_trees"] = len(preds)
        info["n_iter"] = int(model.n_iter_)
        info["n_nodes"] = int(sum(len(p.nodes) for p in preds))
        info["depth"] = float(np.mean([p.get_max_depth() for p in preds]))
        info["n_stored"] = info["n_nodes"]
    return info


def scores(model, X) -> np.ndarray:
    """Per-class ranking scores for ROC-AUC (probabilities or decision values)."""
    if hasattr(model, "predict_proba") and not isinstance(model, SVC):
        return model.predict_proba(X)
    return model.decision_function(X)
