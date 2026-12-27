import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .classifier import FuzzFair, hist
from .metrics import binary_table


def split(y, g, seed):
    tr, remain = train_test_split(
        np.arange(len(y)), test_size=0.5, random_state=seed, stratify=2 * g + y
    )
    ca, te = train_test_split(
        remain, test_size=0.5, random_state=seed + 10000, stratify=(2 * g + y)[remain]
    )
    return (tr, ca, te)


def transform(X, num, tr, datasets, linear):
    cat = [j for j in X if j not in num]
    if linear:
        enc = OneHotEncoder(handle_unknown="ignore").fit(X[cat].iloc[tr])
        scale = StandardScaler().fit(X[num].iloc[tr])
        return [
            hstack([scale.transform(x[num]), enc.transform(x[cat])], format="csr")
            for x in datasets
        ]
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(
        X[cat].iloc[tr]
    )
    assert max(map(len, enc.categories_)) <= 255
    return [np.hstack([x[num].to_numpy(), enc.transform(x[cat])]) for x in datasets]


def partition(y, g, seed, ids=None):
    if ids is None:
        return split(y, g, seed)

    def cut(ix, key):
        left, right = next(
            GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=key).split(
                ix, groups=ids[ix]
            )
        )
        return (ix[left], ix[right])

    tr, other = cut(np.arange(len(y)), seed)
    ca, te = cut(other, seed + 10000)
    if set(ids[tr]) & set(ids[other]) or set(ids[ca]) & set(ids[te]):
        raise RuntimeError("Overlapping households.")
    return (tr, ca, te)


def train(data, task, seed, history, full=False):
    X, y, A, num, ids = data
    cells, g = binary_table(A)
    tr, ca, te = partition(y, g, seed, ids)
    yy = y[tr]
    gg = g[tr]
    train_count = np.bincount(2 * gg + yy, minlength=2 * len(cells)).reshape(-1, 2)
    if train_count.min() == 0:
        raise ValueError("Training requires both classes per group.")
    arrays = dict(cells=cells, attrs=A.columns.to_numpy(dtype="U30"), train=train_count)
    for part, idx in zip(["train", "cal", "test"], [tr, ca, te]):
        arrays["digest_" + part] = hashlib.sha256(
            np.asarray(idx, dtype="<i8").tobytes()
        ).hexdigest()
    history = Path(history)
    history.mkdir(exist_ok=True, parents=True)
    xx = transform(X, num, tr, [X], False)[0]
    ng = np.bincount(gg)[gg]
    ny = np.bincount(yy)[yy]
    joint = np.bincount(2 * gg + yy)[2 * gg + yy]
    jobs = {"HGB": np.ones(len(tr))}
    if full:
        jobs.update(RW=ng * ny / (len(tr) * joint), FB=ng / joint, FBV=1 / joint)
    log = []
    for name, sample in jobs.items():
        start = time.monotonic()
        model = FuzzFair(seed, categorical=list(range(len(num), X.shape[1])))._model(seed)
        model.fit(xx[tr], yy, sample_weight=sample / sample.mean() if ids is None else None)
        elapsed = time.monotonic() - start
        for step, value in enumerate(-model.train_score_):
            log.append((task, seed, name, step, value, elapsed))
        for part, idx in [("cal", ca), ("test", te)]:
            scores = model.predict_proba(xx[idx])[:, 1]
            arrays[name + "_" + part] = hist(g[idx], y[idx], scores, len(cells))
    pd.DataFrame(
        log, columns=["task", "seed", "method", "iteration", "log_loss", "fit_seconds"]
    ).to_csv(history / "trees.csv", index=False)
    if full:
        from .fairdro import fairdro
        from .neural import neural
        from .reductions import eg

        args = (task, seed, X, y, num, g, len(cells), tr, ca, te, history)
        arrays.update(fairdro(*args))
        arrays.update(neural(*args))
        arrays.update(eg(task, seed, arrays["HGB_cal"], history))
    return arrays
