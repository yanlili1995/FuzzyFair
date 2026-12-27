import time

import numpy as np
import pandas as pd
from fairlearn.reductions import (
    DemographicParity,
    EqualizedOdds,
    ExponentiatedGradient,
    TruePositiveRateParity,
)
from sklearn.base import BaseEstimator, ClassifierMixin

from .classifier import BINS


class Threshold(ClassifierMixin, BaseEstimator):
    def __init__(self, n_groups):
        self.n_groups = n_groups

    def fit(self, X, y, sample_weight):
        x = np.asarray(X)
        margin = np.asarray(sample_weight) * (2 * np.asarray(y, dtype=float) - 1)
        gain = np.bincount(
            x[:, 0] * BINS + x[:, 1], weights=margin, minlength=self.n_groups * BINS
        ).reshape(self.n_groups, BINS)
        gain = np.c_[gain[:, ::-1].cumsum(1)[:, ::-1], np.zeros(self.n_groups)]
        self.t = np.argmax(gain - 1e-12 * np.abs(np.arange(BINS + 1) - BINS // 2), axis=1)
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        x = np.asarray(X)
        return (x[:, 1] >= self.t[x[:, 0]]).astype(int)


def eg(task, seed, h, directory):
    g, y, b = np.unravel_index(np.repeat(np.arange(h.size), h.ravel()), h.shape)
    rng = np.random.default_rng(seed)
    per = rng.permutation(len(y))
    g, b, y = (g[per], b[per], y[per])
    X = pd.DataFrame({"g": g, "bin": b})
    targets = {
        "EGodds": EqualizedOdds,
        "EGopp": TruePositiveRateParity,
        "EGpar": DemographicParity,
    }
    history = []
    save = {}
    for name, cls in targets.items():
        tt = time.monotonic()
        eg = ExponentiatedGradient(
            Threshold(len(h)), cls(difference_bound=0.02), eps=0.01, max_iter=30
        )
        eg.fit(X, y, sensitive_features=g)
        weights = eg.weights_.reindex(range(len(eg.predictors_)), fill_value=0).values
        cuts = np.stack([m.t for m in eg.predictors_])
        prob = np.einsum(
            "i,ijk->jk", weights, np.arange(BINS)[None, None, :] >= cuts[:, :, None]
        )
        assert np.isclose(weights.sum(), 1) and np.all(np.diff(prob, axis=1) > -1e-08)
        save[name] = prob
        for i, (w, v) in enumerate(zip(weights, cuts)):
            history.append(
                (
                    task,
                    seed,
                    name,
                    i,
                    w,
                    " ".join(map(str, v)),
                    eg.best_gap_,
                    eg.best_iter_,
                    eg.last_iter_,
                    eg.n_oracle_calls_,
                    time.monotonic() - tt,
                )
            )
        eg.lambda_vecs_EG_.to_csv(directory / f"{name}_dual.csv")
    pd.DataFrame(
        history,
        columns="task seed method component weight bin_thresholds best_gap best_iteration last_iteration oracle_calls fit_seconds".split(),
    ).to_csv(directory / "EG.csv", index=False)
    return save
