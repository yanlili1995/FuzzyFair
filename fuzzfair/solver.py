import time
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.special import expit, logit

from .metrics import base_sel, incidence, selected, utility


def posterior(h, match=True):
    n = h.sum(1)
    B = h.shape[-1]
    score = (np.arange(B) + 0.5) / B
    if match:
        w = logit(score)
        target = h[:, 1, :].sum(1)
        lo = np.full(len(h), -35.0)
        hi = -lo
        for _ in range(45):
            m = (lo + hi) / 2
            under = (n * expit(w + m[:, None])).sum(1) < target
            lo = np.where(under, m, lo)
            hi = np.where(under, hi, m)
        score = expit(w + m[:, None])
    return np.stack([n * (1 - score), n * score], 1)


def weighted(h, eta):
    return h if eta == 0 else (1 - eta) * h + eta * posterior(h)


class Sparse:
    def __init__(self):
        self.b = []
        self.eq = []
        self.ineq = []

    def var(self, n, b=(0.0, 1.0)):
        z = len(self.b)
        self.b.extend([b] * n)
        return np.arange(z, z + n)

    def add(self, parts, rhs=0.0, eq=False):
        (self.eq if eq else self.ineq).append((parts, rhs))

    def stack(self, rows):
        r = []
        cols = []
        v = []
        y = []
        for i, (parts, b) in enumerate(rows):
            for idx, a in parts:
                ii = np.atleast_1d(idx)
                w = np.broadcast_to(a, ii.shape)
                r.extend([i] * ii.size)
                cols.extend(ii.ravel())
                v.extend(w.ravel())
            y.append(b)
        A = coo_matrix((v, (r, cols)), shape=(len(rows), len(self.b))).tocsr()
        A.eliminate_zeros()
        return (A, np.array(y))

    def solve(self, obj):
        A, b = self.stack(self.ineq)
        E, f = self.stack(self.eq)
        c = np.zeros(len(self.b))
        for i, v in obj:
            np.add.at(c, i, v)
        res = linprog(
            c,
            A,
            b,
            E,
            f,
            bounds=self.b,
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-08,
                "dual_feasibility_tolerance": 1e-08,
            },
        )
        if not res.success:
            raise RuntimeError(str(res.message))
        return (res, max(np.max(np.abs(E @ res.x - f)), np.max(A @ res.x - b)))


@lru_cache(maxsize=16)
def basis(bins):
    return (np.arange(bins)[None, :] >= np.arange(bins + 1)[:, None]).astype(float)


def caps(h, budget):
    n0, n1 = h.sum((0, 2))
    return np.maximum(
        0.0, budget - np.array([0.5 / np.sqrt(n0 + n1), 0.25 * np.sqrt(1 / n0 + 1 / n1)])
    )


def costs(tot, sel0, sel1):
    n0, n1 = tot.sum(0)
    return [(-sel0 + sel1) / (n0 + n1), 0.5 * (-sel0 / n0 + sel1 / n1)]


def learn(h, c, w, eta=0.5, budget=0.02, mode="edge", membership=None):
    start = time.perf_counter()
    h = np.asarray(h)
    c = np.asarray(c)
    w = np.asarray(w, dtype=float)
    if (
        h.ndim != 3
        or h.shape[1] != 2
        or h.shape[2] < 2
        or h.shape[2] % 2
        or (not np.isfinite(h).all())
        or (h < 0).any()
    ):
        raise ValueError("Expected a nonnegative group by class by even bin count tensor.")
    G, _, B = h.shape
    if (
        c.ndim != 2
        or c.shape[0] != G
        or c.shape[1] != len(w)
        or (not np.isclose(w.sum(), 1))
        or (not np.all(w >= 0))
    ):
        raise ValueError("Check the group order and normalized weights.")
    if not np.isfinite(budget) or budget < 0 or (not 0 <= eta <= 1):
        raise ValueError("Invalid tolerance or membership strength.")
    trade = 0.5
    phi = basis(B)
    n = h.sum(2)
    if n.min() <= 0:
        raise ValueError("Each calibration group needs both labels.")
    lp = Sparse()
    V = lp.var(G * len(phi)).reshape(G, -1)
    for vi in V:
        lp.add([(vi, 1)], 1, True)
    soft = posterior(h) if membership is None else membership
    H = (1 - eta) * h + eta * soft
    lim = caps(h, budget)
    for layer in [h, 0.5 * (h + soft)]:
        d0 = layer.sum(2)
        ref = utility(d0, base_sel(layer))
        s0 = layer[:, 0] @ phi.T
        s1 = layer[:, 1] @ phi.T
        for idx, (gain, k) in enumerate(
            zip(costs(d0, s0, s1), [d0[:, 0].sum() / d0.sum(), 0.5])
        ):
            lp.add([(V.ravel(), -gain.ravel())], lim[idx] - ref[idx] + k)
    a, b, j, num = incidence(c)
    alpha = w[j] / num[j]
    obj = []
    for idx, (a0, scale) in enumerate([(H[:, 1], trade), (H.sum(1), 1 - trade)]):
        if scale == 0:
            continue
        den = a0.sum(1)
        tails = a0 @ phi.T / den[:, None]
        rates = lp.var(G)
        for i in range(G):
            lp.add([(V[i], tails[i]), (rates[i], -1)], eq=True)
        if mode == "edge":
            slack = lp.var(len(a))
            for i, (u, v) in enumerate(zip(a, b)):
                if w[j[i]] == 0:
                    continue
                for sign in (1.0, -1.0):
                    lp.add([(rates[u], sign), (rates[v], -sign), (slack[i], -1)])
            obj.append((slack, alpha * scale))
        elif mode == "marginal":
            for axis in range(len(w)):
                d = lp.var(1)
                left = den * (c[:, axis] == 0)
                right = den * (c[:, axis] == 1)
                coef = left / left.sum() - right / right.sum()
                for sgn in (-1, 1):
                    lp.add([(rates, coef * sgn), (d, -1)])
                obj.append((d, w[axis] * scale))
        elif mode in ("full", "pair", "md"):
            if mode == "full":
                x = lp.var(2)
                for v in rates:
                    lp.add([(v, 1), (x[1], -1)])
                    lp.add([(v, -1), (x[0], 1)])
                obj.append((x, np.array([-scale, scale])))
            elif mode == "pair":
                f, g = np.triu_indices(G, 1)
                s = lp.var(len(f))
                for i, (u, v) in enumerate(zip(f, g)):
                    for sign in (1.0, -1.0):
                        lp.add([(rates[u], sign), (rates[v], -sign), (s[i], -1)])
                obj.append((s, scale / len(s)))
            else:
                d = lp.var(1)
                for v in rates:
                    for sign in (-1, 1):
                        lp.add([(rates, -sign * den / den.sum()), (v, sign), (d, -1)])
                obj.append((d, scale))
        else:
            raise KeyError(mode)
    res, err = lp.solve(obj)
    coef = np.maximum(0, res.x[V])
    coef /= coef.sum(1)[:, None]
    pi = coef @ phi
    assert (
        err < 1e-06
        and np.diff(pi, axis=1).min() > -1e-07
        and (pi.min() >= 0)
        and (pi.max() < 1.000001)
    )
    for layer in [h, 0.5 * (h + soft)]:
        d = utility(n, base_sel(layer)) - utility(n, selected(layer, pi))
        assert (d - lim).max() < 2e-06
    manual = np.nan
    if mode == "edge":
        e = selected(H, pi)
        er = e[:, 1] / H[:, 1].sum(1)
        pr = e.sum(1) / H.sum((1, 2))
        manual = alpha @ (trade * np.abs(er[a] - er[b]) + (1 - trade) * np.abs(pr[a] - pr[b]))
        assert abs(manual - res.fun) < 1e-07
    info = dict(
        mode=mode,
        eta=eta,
        budget=budget,
        trade=trade,
        objective=res.fun,
        recomputed=manual,
        iterations=res.nit,
        status=res.status,
        n_variables=len(lp.b),
        n_constraints=len(lp.ineq) + len(lp.eq),
        residual=err,
        terms=(coef > 1e-08).sum(),
        seconds=time.perf_counter() - start,
    )
    return (pi, coef, info)
