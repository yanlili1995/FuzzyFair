import time
from itertools import product

import numpy as np

from .metrics import base_sel, incidence, measure, selected, utility, weights
from .solver import Sparse, caps, learn, posterior, weighted


def mix(h, c, w, counts, extra=None):
    base = base_sel(h)
    delta = counts - base
    den = h.sum(2)
    limit = caps(h, 0.02)
    losses = utility(den, base) - utility(den, counts)
    maxmix = min(1.0, np.min(limit / np.maximum(losses, 1e-14)))
    if extra is not None:
        sm = weighted(h, 0.5)
        d = utility(den, base_sel(sm)) - utility(den, extra)
        maxmix = min(maxmix, np.min(limit / np.maximum(d, 1e-14)))
    a, b, j, count = incidence(c)

    def contrasts(k):
        t = k[:, 1] / den[:, 1]
        p = k.sum(1) / den.sum(1)
        return np.r_[t[a] - t[b], p[a] - p[b]]

    first = contrasts(base)
    second = contrasts(delta)
    v = np.clip(-first[abs(second) > 1e-12] / second[abs(second) > 1e-12], 0, maxmix)
    points = np.unique(np.r_[0.0, v, maxmix])
    costs = np.abs(first[None, :] + points[:, None] * second[None, :]) @ np.tile(
        0.5 * w[j] / count[j], 2
    )
    i = costs.argmin()
    return (float(costs[i]), float(points[i]))


def optimize(h, mode, budget=0.02):
    if mode not in ("MD-E", "MD-P", "MD-J", "Odds"):
        raise ValueError(mode)
    eta = 0.5
    guard = mode == "Odds"
    stride = 1
    start = time.perf_counter()
    G, _, B = h.shape
    table = np.eye(G)
    ismd = mode in ("MD-E", "MD-P", "MD-J")
    if ismd:
        h = posterior(h, False)
        eta = 0.0
    H = weighted(h, eta)
    tot = h.sum(2)
    n = tot.sum(1)
    pos = tot[:, 1]
    neg = tot[:, 0]
    assert (tot > 0).all()
    N = n.sum()
    P = pos.sum()
    grid = np.arange(0, B + 1, stride)
    assert B // 2 in grid and grid[-1] == B

    def tails(x):
        return np.c_[np.cumsum(x[:, ::-1], 1)[:, ::-1], np.zeros(G)][:, grid]

    S = tails(h.sum(1)) / n[:, None]
    E = tails(h[:, 1]) / pos[:, None]
    D = tails(H[:, 1]) / pos[:, None]
    lp = Sparse()
    w = lp.var(G * len(grid)).reshape(G, -1)
    s = lp.var(G)
    e = lp.var(G)
    d = lp.var(G) if eta else e
    for i in range(G):
        lp.add([(w[i], 1)], 1, True)
        for j, a in [(s, S), (e, E)] + ([(d, D)] if eta else []):
            lp.add([(w[i], a[i]), (j[i], -1)], eq=True)

    def utility_terms(j, bal=False):
        if bal:
            return [(s, -0.5 * n / (N - P)), (j, 0.5 * pos * (1 / P + 1 / (N - P)))]
        return [(s, -n / N), (j, 2 * pos / N)]

    a0, b0 = utility(tot, base_sel(h))
    for bal, floor in [(False, a0 - (N - P) / N)] + ([] if ismd else [(True, b0 - 0.5)]):
        terms = utility_terms(e, bal)
        lp.add([(j, -a) for j, a in terms], budget - floor)
    if guard:
        assert eta == 0.5 and (not ismd)
        for hh, j in [(h, e), (H, d)]:
            a0, b0 = utility(tot, base_sel(hh))
            for bal, floor, reserve in [
                (False, a0 - (N - P) / N, 0.5 / np.sqrt(N)),
                (True, b0 - 0.5, 0.25 * np.sqrt(1 / P + 1 / (N - P))),
            ]:
                terms = utility_terms(j, bal)
                lp.add([(r, -a) for r, a in terms], max(0.0, budget - reserve) - floor)
    obj = []

    def family(event):
        if event == "E":
            return ([(d, pos)], pos)
        if event == "P":
            return ([(s, n)], n)
        return ([(s, n), (e, -pos)], neg)

    def interval(event):
        terms, den = family(event)
        x = lp.var(2)
        for row in table:
            coef = row / (row @ den)
            parts = [(j, coef * a) for j, a in terms]
            lp.add(parts + [(x[1], -1)])
            lp.add([(j, -a) for j, a in parts] + [(x[0], 1)])
        return [(x, np.array([-1.0, 1.0]))]

    if ismd:
        for event in ["E", "P"] if mode == "MD-J" else [mode[-1]]:
            y = lp.var(1)
            terms, den = family(event)
            for r in table:
                v = r / (r @ den) - 1 / den.sum()
                for sign in [1, -1]:
                    lp.add([(j, sign * v * a) for j, a in terms] + [(y, -1)])
            obj.append((y, 0.5 if mode == "MD-J" else 1.0))
    elif mode == "Odds":
        m = lp.var(1)
        for event in ["E", "N"]:
            lp.add(interval(event) + [(m, -1)])
        obj.append((m, 1.0))
    res, err = lp.solve(obj)
    mixture = np.maximum(0, res.x[w])
    mixture /= mixture.sum(1, keepdims=True)
    policy = mixture.cumsum(1)[:, np.arange(B) // stride]
    a0, b0 = utility(tot, base_sel(h))
    a, b = utility(tot, selected(h, policy))
    assert a >= a0 - budget - 1e-06 and (ismd or b >= b0 - budget - 1e-06)
    info = dict(
        objective=res.fun,
        iterations=res.nit,
        residual=err,
        seconds=time.perf_counter() - start,
        status=res.status,
        budget=budget,
        mode=mode,
    )
    return (policy, info)


METHODS = (
    "GBDT",
    "RW",
    "FB",
    "FBV",
    "NN",
    "FairDRO",
    "BAMFair",
    "EG",
    "MD plug-in",
    "Odds",
    "MD-G",
    "FuzzFair",
)
METRICS = ["FE", "FP", "J", "ACC", "BAC"]
FAMILIES = {
    "RW": ["RW"],
    "FB": ["FB"],
    "FBV": ["FBV"],
    "NN": ["NN"],
    "FairDRO": ["DRO" + k + str(r) for k in ("err", "ce") for r in (0.1, 1.0, 3.0)],
    "BAMFair": ["BAM100", "BAM300", "BAM550"],
}


def benchmark(data, full=True):
    h = data["HGB_cal"]
    cells = data["cells"]
    w = weights(cells, data["train"])[0]
    ref = np.tile((np.arange(h.shape[2]) >= h.shape[2] // 2).astype(float), (len(cells), 1))
    tables = {"GBDT": ref}
    history = []
    paths = []
    blends = {}
    for label, mode in [("FuzzFair", "edge"), ("MD-G", "md")]:
        q, _, log = learn(h, cells, w, mode=mode)
        tables[label] = q
        history.append(dict(method=label, **log))
    tables["Odds"], log = optimize(h, "Odds")
    history.append(dict(method="Odds", **log))

    def choose(label, options):
        soft = weighted(h, 0.5)
        vals = []
        for name, q in options.items():
            val, t = mix(h, cells, w, selected(h, q), selected(soft, q))
            vals.append((val, name, t))
        _, key, t = min(vals)
        for value, name, portion in vals:
            paths.append(
                dict(
                    method=label,
                    candidate=name,
                    calibration_J=value,
                    blend=portion,
                    chosen=name == key,
                )
            )
        tables[label] = ref + t * (options[key] - ref)

    if full:
        for label, keys in FAMILIES.items():
            candidates = []
            for k in keys:
                b = data[k + "_cal"]
                if not np.array_equal(h.sum(2), b.sum(2)):
                    raise ValueError(f"Inconsistent calibration partition for {k}.")
                val, t = mix(h, cells, w, base_sel(b))
                candidates.append((val, k, t))
            _, best, portion = min(candidates)
            blends[label] = (best, portion)
            for val, k, t in candidates:
                paths.append(
                    dict(
                        method=label, candidate=k, calibration_J=val, blend=t, chosen=k == best
                    )
                )
        choose("EG", {k: data[k] for k in ["EGodds", "EGopp", "EGpar"]})
        opts = {}
        for mode, budget in product(
            ("MD-E", "MD-P", "MD-J"), (0.005, 0.01, 0.02, 0.04, 0.08, 0.16)
        ):
            key = f"{mode}_{budget}"
            opts[key], log = optimize(h, mode, budget)
            history.append(dict(method=key, **log))
        choose("MD plug-in", opts)
    for rule in tables.values():
        for layer in (h, weighted(h, 0.5)):
            loss = utility(layer.sum(2), base_sel(layer)) - utility(
                layer.sum(2), selected(layer, rule)
            )
            if np.any(loss > caps(h, 0.02) + 2e-06):
                raise RuntimeError("Calibration constraint exceeded.")
    test = data["HGB_test"]
    results = []
    for method in METHODS:
        if method in tables:
            counts = selected(test, tables[method])
        elif method in blends:
            key, t = blends[method]
            other = data[key + "_test"]
            if not np.array_equal(other.sum(2), test.sum(2)):
                raise ValueError("Inconsistent test partitions.")
            anchor = base_sel(test)
            counts = anchor + t * (base_sel(other) - anchor)
        else:
            continue
        results.append(dict(method=method, **measure(test, counts, cells, w)))
    return (results, tables, history, paths)
