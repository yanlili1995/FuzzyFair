import time

import numpy as np
import pandas as pd
from scipy.special import expit

from .classifier import hist
from .training import transform


def fairdro(task, seed, X, y, num, g, G, tr, ca, te, history):
    sets = {"cal": (0, ca, y, g), "test": (0, te, y, g)}
    Z = transform(X, num, tr, [X], True)
    T = Z[0][tr]
    Y = y[tr]
    class_group = g[tr] * 2 + Y
    counts = np.bincount(class_group)
    epochs = 70
    specs = [(kind, r) for kind in ("err", "ce") for r in (0.1, 1.0, 3.0)]
    L = len(specs)
    names = ["DRO" + k + str(r) for k, r in specs]
    rho = np.array([r for k, r in specs])[None, None, :]
    useerr = np.array([k == "err" for k, r in specs])[None, None, :]
    w = np.zeros((T.shape[1] + 1, L))
    m = 0.0
    v = 0.0
    q = np.ones((G, 2, L)) / G

    def means(loss):
        return np.stack(
            [np.bincount(class_group, weights=loss_vector) / counts for loss_vector in loss.T],
            1,
        ).reshape(G, 2, L)

    histlog = []
    t = time.monotonic()
    for epoch in range(epochs):
        vhat = T @ w[:-1] + w[-1]
        resid = (
            (expit(vhat) - Y[:, None]) * (q.reshape(-1, L) / counts[:, None])[class_group] * 0.5
        )
        grad = np.vstack([T.T @ resid, resid.sum(0)])
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        lr = 0.03
        w = w * (1 - lr * 0.0001) - lr * (m / (1 - 0.9 ** (epoch + 1))) / (
            np.sqrt(v / (1 - 0.999 ** (epoch + 1))) + 1e-08
        )
        logits = T @ w[:-1] + w[-1]
        ce = np.logaddexp(0, logits) - Y[:, None] * logits
        group_loss = np.where(useerr, means((logits >= 0) != Y[:, None]), means(ce))
        centered = group_loss - group_loss.mean(0)
        a = np.linalg.norm(centered, axis=0, keepdims=True)
        target = 1 / G + np.sqrt(2 * rho / G) * centered / np.where(a > 1e-12, a, np.inf)
        q += (1 - epoch / epochs) * (target - q)
        for j, name in enumerate(names):
            histlog.append(
                [
                    task,
                    seed,
                    name,
                    epoch + 1,
                    ce[:, j].mean(),
                    time.monotonic() - t,
                    *q[:, :, j].ravel(),
                ]
            )
    data = {}
    for part, (index, ii, Yp, Gp) in sets.items():
        p = expit(Z[index][ii] @ w[:-1] + w[-1])
        for j, name in enumerate(names):
            data[name + "_" + part] = hist(Gp[ii], Yp[ii], p[:, j], G)
    pd.DataFrame(
        histlog,
        columns="task seed method epoch training_logloss joint_fit_seconds".split()
        + ["q_%d_%d" % (i, y) for i in range(G) for y in range(2)],
    ).to_csv(history / "fairdro.csv", index=False)
    return data
