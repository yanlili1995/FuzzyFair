from itertools import product

import numpy as np


def incidence(cells):
    a, b = np.triu_indices(len(cells), 1)
    diff = cells[a] != cells[b]
    ok = diff.sum(1) == 1
    a, b = (a[ok], b[ok])
    j = diff[ok].argmax(1)
    counts = np.bincount(j, minlength=cells.shape[1])
    if not (counts > 0).all():
        raise ValueError("Each attribute needs at least one matched edge.")
    return (a, b, j, counts)


def weights(cells, train_counts, floor=0.02):
    tr = np.asarray(train_counts)
    if (
        tr.ndim != 2
        or tr.shape != (len(cells), 2)
        or np.any(tr < 0)
        or (not np.all(np.isfinite(tr)))
    ):
        raise ValueError("Expected nonnegative counts for each cell and class.")
    if floor < 0 or not np.isfinite(floor):
        raise ValueError("Nonnegative finite offset required.")

    def gap(z):
        rates = []
        for v in np.unique(z):
            totals = tr[z == v].sum(0)
            if totals.sum() <= 0:
                raise ValueError("Empty training category")
            rates.append(totals[1] / totals.sum())
        return np.ptp(rates)

    d = np.array([gap(col) for col in cells.T])
    unnormalized = d + floor
    if not unnormalized.sum():
        raise ValueError("Zero priority mass. Use a positive offset.")
    return (unnormalized / unnormalized.sum(), d, unnormalized)


def semantic_product(w, scores):
    raw = np.asarray(w) * np.asarray(scores)
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        raise ValueError("Positive scores required")
    return raw / raw.sum()


def utility(tot, sel):
    n, p = tot.sum(0)
    fp, tp = sel.sum(0)
    return np.array([(n - fp + tp) / (n + p), 0.5 * (1 - fp / n + tp / p)])


def selected(h, q):
    return np.einsum("gyb,gb->gy", h, q)


def base_sel(h):
    return h[:, :, h.shape[-1] // 2 :].sum(2).astype(float)


def measure(h, sel, c, w):
    den = h.sum(2)
    if np.any(den[:, 1] <= 0) or den[:, 0].sum() <= 0:
        raise ValueError("Each group needs positive examples and BAC requires both classes.")
    tp = sel[:, 1] / den[:, 1]
    pos = sel.sum(1) / den.sum(1)
    a, b, j, count = incidence(c)

    def axis(v):
        return np.bincount(j, weights=np.abs(v[a] - v[b])) / count

    E = axis(tp)
    P = axis(pos)
    A, B = utility(den, sel)
    d = utility(den, base_sel(h)) - [A, B]
    out = dict(
        FE=w @ E,
        FP=w @ P,
        J=w @ ((E + P) * 0.5),
        ACC=A,
        BAC=B,
        dA=d[0],
        dB=d[1],
        hit=int(d.max() <= 0.020002),
        rangeE=np.ptp(tp),
        rangeP=np.ptp(pos),
    )
    return out


def binary_table(A):
    a = np.asarray(A)
    if a.ndim != 2 or a.shape[1] == 0 or (not np.isin(a, [0, 1]).all()):
        raise ValueError("A must be a matrix of binary columns.")
    if a.shape[1] > np.log2(max(1, len(a))):
        raise ValueError("Insufficient samples for a complete intersection table.")
    cells = np.array(list(product((0, 1), repeat=a.shape[1])))
    ids = a.astype(int) @ 2 ** np.arange(a.shape[1] - 1, -1, -1)
    if np.unique(ids).size != len(cells):
        raise ValueError("Missing intersection. Use a coarser coding.")
    return (cells, ids)


def training_weights(y, A, offset=0.02):
    c, g = binary_table(A)
    y = np.asarray(y)
    if y.shape != g.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Use one binary training label per row.")
    n = np.bincount(2 * g + y.astype(int), minlength=2 * len(c)).reshape(-1, 2)
    return weights(c, n, offset)[0]


def evaluate(y, probability, A, w):
    c, g = binary_table(A)
    y = np.asarray(y)
    probability = np.asarray(probability, float)
    w = np.asarray(w, float)
    if y.shape != g.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Use one binary label per row.")
    if probability.shape != g.shape or not np.all((probability >= 0) & (probability <= 1)):
        raise ValueError("Use one decision probability in [0,1] per row.")
    if w.shape != (c.shape[1],) or not np.isclose(w.sum(), 1) or (not np.all(w >= 0)):
        raise ValueError("Expected one nonnegative weight per axis summing to 1.")
    key = 2 * g + y.astype(int)
    n = np.bincount(key, minlength=len(c) * 2).reshape(-1, 2)
    sel = np.bincount(key, weights=probability, minlength=len(c) * 2).reshape(-1, 2)
    m = measure(n[:, :, None], sel, c, w)
    return {k: float(m[k]) for k in ["FE", "FP", "J", "ACC", "BAC"]}


def sharp_constant(w):
    w = np.sort(np.asarray(w, float))
    if w.ndim != 1 or not np.all(w > 0) or (not np.isclose(w.sum(), 1)):
        raise ValueError("Use a positive, normalized vector.")
    return float((np.cumsum(w) * np.exp2(-np.arange(len(w)))).min())
