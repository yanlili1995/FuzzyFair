import numpy as np

from .metrics import measure, selected, weights
from .solver import learn


def pooled_fit(cells, messages):
    incoming = list(messages)
    if not incoming:
        raise ValueError("At least one client is needed.")
    for train, cal in incoming:
        if train.shape != (len(cells), 2) or cal.ndim != 3 or cal.shape[:2] != train.shape:
            raise ValueError("Incompatible group dimensions.")
        for counts in (train, cal):
            if not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
                raise ValueError("Expected nonnegative integer counts.")
    train = np.sum([t for t, _ in incoming], axis=0, dtype=np.int64)
    cal = np.sum([h for _, h in incoming], axis=0, dtype=np.int64)
    w = weights(cells, train)[0]
    q, _, log = learn(cal, cells, w)
    return q, w, log


def retabulate(parts):
    idx = np.arange(parts[0].size)
    ids = np.concatenate([np.repeat(idx, h.ravel().astype(np.int64)) for h in parts])
    return np.bincount(ids, minlength=len(idx)).reshape(parts[0].shape)


def simulate(sites):
    names = list(sites)
    if not names:
        raise ValueError("Missing clients.")
    first = sites[names[0]]
    cells, attrs = first["cells"], first["attrs"]
    messages = []
    local = []
    logs = []
    for key in names:
        arrays = sites[key]
        if not np.array_equal(cells, arrays["cells"]) or not np.array_equal(
            attrs, arrays["attrs"]
        ):
            raise ValueError("Align client attributes and group order before pooling.")
        train, h = arrays["train"], arrays["HGB_cal"]
        if any(
            (x < 0).any()
            or (x > np.iinfo(np.uint32).max).any()
            or not np.issubdtype(x.dtype, np.integer)
            for x in [train, h]
        ):
            raise ValueError("The communication format requires unsigned 32-bit counts.")
        messages.append((train.astype(np.uint32), h.astype(np.uint32)))
        q, _, log = learn(h, cells, weights(cells, train)[0])
        local.append(q)
        logs.append(dict(client=key, **log))
    rule, w, log = pooled_fit(cells, messages)
    logs.append(dict(client="pooled", **log))
    train, cal = zip(*messages)
    avg = np.average(local, axis=0, weights=[h.sum(dtype=np.float64) for h in cal])
    baseline = np.broadcast_to(
        np.arange(rule.shape[1]) >= rule.shape[1] // 2, rule.shape
    ).astype(float)
    rules = {
        "GBDT": [baseline] * len(names),
        "Local-FuzzFair": local,
        "Avg-FuzzFair": [avg] * len(names),
        "Fed-FuzzFair": [rule] * len(names),
    }
    tr_ref, cal_ref = retabulate(train), retabulate(cal)
    w_ref = weights(cells, tr_ref)[0]
    central = learn(cal_ref, cells, w_ref)[0]
    np.testing.assert_allclose(rule, central, atol=1e-7, rtol=0)
    tests = [sites[key]["HGB_test"] for key in names]
    test = np.sum(tests, axis=0, dtype=np.int64)
    pooled = []
    site_results = []
    for label, tables in rules.items():
        selections = [selected(x, q) for x, q in zip(tests, tables, strict=True)]
        for key, x, sel in zip(names, tests, selections, strict=True):
            site_results.append(dict(site=key, method=label, **measure(x, sel, cells, w)))
        pooled.append(dict(method=label, **measure(test, sum(selections), cells, w)))
    central_j = measure(test, selected(test, central), cells, w_ref)["J"]
    check = dict(
        sites=len(names),
        cells=len(cells),
        bytes_up=train[0].nbytes + cal[0].nbytes,
        bytes_down=rule.nbytes,
        q_diff=np.max(np.abs(rule - central)),
        J_diff=abs(pooled[-1]["J"] - central_j),
    )
    tables = dict(
        federated=rule,
        average=avg,
        local=np.stack(local),
        clients=np.array(names),
        cells=cells,
        weights=w,
    )
    return pooled, site_results, logs, check, tables
