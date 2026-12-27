from itertools import product

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .metrics import weights
from .solver import learn

BINS = 200


def hist(ids, y, s, G):
    b = np.clip((s * BINS).astype(int), 0, BINS - 1)
    return (
        np.bincount((2 * ids + y) * BINS + b, minlength=2 * G * BINS)
        .reshape(G, 2, BINS)
        .astype("int32")
    )


class FuzzFair:
    def __init__(self, seed=1101, eta=0.5, budget=0.02, offset=0.02, categorical=None):
        self.seed = seed
        self.eta = float(eta)
        self.budget = budget
        self.offset = offset
        self.categorical = categorical

    def _model(self, seed):
        return HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=100,
            l2_regularization=1.0,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            early_stopping=True,
            validation_fraction=None,
            scoring="loss",
            n_iter_no_change=101,
            categorical_features=self.categorical,
            random_state=seed,
        )

    def _index(self, A):
        A = np.asarray(A)
        if A.ndim != 2 or A.shape[1] != self.cells_.shape[1] or (not np.isin(A, [0, 1]).all()):
            raise ValueError("Use the same complete binary coding for all selected attributes.")
        return A.astype(int) @ 2 ** np.arange(A.shape[1] - 1, -1, -1)

    def _parts(self, X, y, A):
        X, y = (np.asarray(X), np.asarray(y))
        g = self._index(A)
        if (
            X.ndim != 2
            or y.shape != (len(g),)
            or len(X) != len(g)
            or (not np.isin(y, [0, 1]).all())
        ):
            raise ValueError("X, y and A must correspond row by row. Labels must be binary.")
        counts = np.bincount(2 * g + y.astype(int), minlength=2 * len(self.cells_)).reshape(
            -1, 2
        )
        if not np.all(counts > 0):
            raise ValueError("Both classes required in every train and calibration cell.")
        return (X, y.astype(int), g, counts)

    def fit(self, X, y, A, X_cal, y_cal, A_cal, *, unit_base=True):
        if np.ndim(A) != 2 or not np.shape(A)[1]:
            raise ValueError("A must contain selected fields.")
        count = np.shape(A)[1]
        if not 0 <= self.eta <= 1 or not self.offset > 0 or (not self.budget >= 0):
            raise ValueError("Check the membership strength, priority offset and budget.")
        if count > np.log2(min(len(y), len(y_cal)) / 2):
            raise ValueError("Insufficient observations to populate the complete table.")
        self.cells_ = np.asarray(list(product((0, 1), repeat=count)))
        X, y, _, n = self._parts(X, y, A)
        X_cal, y_cal, gc, _ = self._parts(X_cal, y_cal, A_cal)
        self.weights_, self.contrast_, self.priority_ = weights(self.cells_, n, self.offset)
        self.reference_ = self._model(self.seed).fit(
            X, y, sample_weight=np.ones(len(y)) if unit_base else None
        )
        scores = self.reference_.predict_proba(X_cal)[:, 1]
        self.histogram_ = hist(gc, y_cal, scores, len(self.cells_))
        self.rule_, self.coef_, log = learn(
            self.histogram_, self.cells_, self.weights_, budget=self.budget, eta=self.eta
        )
        self.fit_log_ = [log]
        self.loss_curve_ = -self.reference_.train_score_
        return self

    def selection_probability(self, X, A):
        g = self._index(A)
        if len(X) != len(g):
            raise ValueError("Prediction rows must match attribute rows.")
        bins = np.clip(
            (self.reference_.predict_proba(np.asarray(X))[:, 1] * BINS).astype(int), 0, BINS - 1
        )
        return np.clip(self.rule_[g, bins], 0, 1)

    def draw(self, X, A, seed=None):
        prob = self.selection_probability(X, A)
        return (np.random.default_rng(seed).random(len(prob)) < prob).astype(int)
