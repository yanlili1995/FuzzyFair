from itertools import product

import numpy as np

from .metrics import incidence, measure, selected, semantic_product, utility, weights
from .solver import learn, posterior

RESOLUTIONS = (10, 20, 50, 100, 200)
TOLERANCES = (0.005, 0.01, 0.02, 0.03, 0.04)


def variants(data, scores=None):
    cells, cal, test = data["cells"], data["HGB_cal"], data["HGB_test"]
    w = weights(cells, data["train"])[0]
    equal = np.full_like(w, 1 / len(w))
    settings = {
        "Hard equal": (0.0, equal, "edge"),
        "Hard outcome": (0.0, w, "edge"),
        "Equal": (0.5, equal, "edge"),
        "FuzzFair": (0.5, w, "edge"),
        "Marg": (0.5, w, "marginal"),
        "Span": (0.5, w, "full"),
        "Pairs": (0.5, w, "pair"),
    }
    if scores is not None:
        settings["Product"] = (0.5, semantic_product(w, scores), "edge")
    soft = posterior(cal)
    for method, (eta, v, mode) in settings.items():
        q, _, info = learn(cal, cells, v, eta=eta, mode=mode, membership=soft)
        yield (
            dict(method=method, **measure(test, selected(test, q), cells, w)),
            dict(method=method, **info),
            q,
        )


def merge_bins(counts, bins):
    if bins <= 0 or bins % 2 or counts.shape[-1] % bins:
        raise ValueError("Use an even divisor of the original bin count.")
    return counts.reshape(*counts.shape[:2], bins, -1).sum(axis=-1, dtype=np.int64)


def sweep(data):
    cells = data["cells"]
    w = weights(cells, data["train"])[0]
    for bins in RESOLUTIONS:
        cal = merge_bins(data["HGB_cal"], bins)
        test = merge_bins(data["HGB_test"], bins)
        soft = posterior(cal)
        for budget in TOLERANCES:
            q, _, info = learn(cal, cells, w, budget=budget, membership=soft)
            row = measure(test, selected(test, q), cells, w)
            row["hit"] = int(max(row["dA"], row["dB"]) <= budget + 2e-6)
            yield dict(bins=bins, budget=budget, **row), dict(bins=bins, **info)


def sample_decisions(data, q, rng, repetitions=200):
    cells = data["cells"]
    w = weights(cells, data["train"])[0]
    test = data["HGB_test"].astype(np.int64)
    pred = rng.binomial(
        test, np.clip(q, 0, 1)[:, None, :], size=(repetitions,) + test.shape
    ).sum(3)
    n = test.sum(2)
    a, b, j, k = incidence(cells)

    def gap(rate):
        diff = np.abs(rate[:, a] - rate[:, b])
        return diff @ (w[j] / k[j])

    fe = gap(pred[:, :, 1] / n[:, 1])
    fp = gap(pred.sum(2) / n.sum(1))
    acc, bac = np.array([utility(n, z) for z in pred]).T
    return dict(
        FE=fe.mean(),
        FP=fp.mean(),
        J=0.5 * (fe.mean() + fp.mean()),
        ACC=acc.mean(),
        BAC=bac.mean(),
    )


def intersection_rates(data, q):
    h = data["HGB_test"]
    cells = data["cells"]
    names = data["attrs"]
    n = h[:, 1].sum(1)
    tp = selected(h, q)[:, 1]
    for k in range(1, len(names) + 1):
        for values in product((0, 1), repeat=k):
            idx = (cells[:, :k] == values).all(1)
            yield dict(
                depth=k,
                **dict(zip(names[:k], values)),
                positives=n[idx].sum(),
                expected_TP=tp[idx].sum(),
                TPR=tp[idx].sum() / n[idx].sum(),
            )
