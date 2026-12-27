import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .classifier import hist
from .training import transform


def barycenter(s, groups, bins=16, eps=0.04):
    x = s.view(groups, -1).sort(1).values.reshape(groups, bins, -1).mean(-1)
    with torch.no_grad():
        z = x.detach().double()
        mu = z.mean(0)
        for r in range(4):
            kernel = torch.exp(-((z[:, :, None] - mu) ** 2) / eps)
            v = torch.ones_like(z)
            for i in range(12):
                u = 1 / bins / torch.bmm(kernel, v[:, :, None]).squeeze(-1)
                v = 1 / bins / torch.bmm(kernel.transpose(1, 2), u[:, :, None]).squeeze(-1)
            pi = u[:, :, None] * kernel * v[:, None, :]
            mu = (pi * z[:, :, None]).sum((0, 1)) / pi.sum((0, 1))
        ent = (pi * (pi.log() - 1)).sum() / groups
        residual = (pi.sum(-1) - 1 / bins).abs().max()
    return (
        (pi.float() * (x[:, :, None] - mu.float()) ** 2).sum() / groups + eps * ent.float(),
        float(residual),
    )


def nash(losses, params):
    vec = []
    for i, x in enumerate(losses):
        gr = torch.autograd.grad(x, params, retain_graph=i == 0, allow_unused=True)
        vec.append(
            torch.cat(
                [
                    (a if a is not None else torch.zeros_like(b)).ravel()
                    for a, b in zip(gr, params)
                ]
            )
        )
    grads = torch.stack(vec)
    arr = (grads @ grads.T).double().numpy()
    H = arr + np.eye(3) * max(np.trace(arr) * 1e-08, 1e-12)
    weights = 1 / np.sqrt(np.diag(H))
    for it in range(15):
        for j in range(3):
            v = H[j] @ weights - H[j, j] * weights[j]
            weights[j] = (np.sqrt(v * v + 4 * H[j, j]) - v) / (2 * H[j, j])
    w = weights / weights.sum()
    final = torch.tensor(w, dtype=torch.float32) @ grads
    offset = 0
    for p in params:
        p.grad = final[offset : offset + p.numel()].view_as(p)
        offset += p.numel()
    return w


def neural(task, seed, X, y, num, g, G, tr, ca, te, history):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sets = {"cal": (0, ca, y, g), "test": (0, te, y, g)}
    xx = [z.astype("float32") for z in transform(X, num, tr, [X], True)]
    Z = torch.from_numpy(xx[0][tr].toarray())
    Y = torch.tensor(y[tr], dtype=torch.float32)
    ids = torch.tensor(g[tr])
    pool = [np.flatnonzero(g[tr] == j) for j in range(G)]
    names = {"sex", "race", "RAC1P", "SEX", "age", "AGE", "AGEP", "MARRIAGE", "DIS"}
    keep = [j for j in X if j not in names or (task == "COMPAS" and j == "age")]
    other = X[keep]
    N = transform(other, [j for j in num if j in keep], tr, [other], True)[0][tr].astype(
        "float32"
    )
    N = F.normalize(torch.from_numpy(N.toarray()))
    model = nn.Sequential(
        nn.Linear(Z.shape[1], 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 1)
    )
    optim = torch.optim.Adam(model.parameters(), lr=0.002)
    log = []
    data = {}
    tt = time.monotonic()

    def save(name):
        model.eval()
        with torch.no_grad():
            for part, (i, j, yy, gg) in sets.items():
                p = np.concatenate(
                    [
                        model(torch.from_numpy(xx[i][jj].toarray())).ravel().sigmoid().numpy()
                        for jj in np.array_split(j, 1 + len(j) // 8192)
                    ]
                )
                data[name + "_" + part] = hist(gg[j], yy[j], p, G)
        model.train()

    for epoch in range(20):
        tot = 0.0
        for idx in torch.randperm(len(tr)).split(512):
            optim.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(Z[idx]).ravel(), Y[idx])
            loss.backward()
            optim.step()
            tot += float(loss.detach()) * len(idx)
        log.append(
            [
                task,
                seed,
                "warm",
                epoch + 1,
                tot / len(tr),
                0,
                0,
                1,
                0,
                0,
                0,
                time.monotonic() - tt,
            ]
        )
    save("NN")
    for i in range(550):
        idx = torch.from_numpy(rng.integers(len(tr), size=512))
        fairidx = np.concatenate([rng.choice(h, size=64, replace=True) for h in pool])
        optim.zero_grad()
        h = model[:2](Z[idx])
        score = model[2:](h).ravel()
        acc = F.binary_cross_entropy_with_logits(score, Y[idx])
        fair, err = barycenter(model(Z[fairidx]).ravel().sigmoid(), G)
        allow = (Y[idx, None] == Y[idx][None, :]) & (ids[idx, None] != ids[idx][None, :])
        j = (N[idx] @ N[idx].T).masked_fill(~allow, -torch.inf).argmax(1)
        ok = allow.any(1)
        hn = F.normalize(h)
        sim = (hn @ hn.T / 0.2).masked_fill(torch.eye(len(idx), dtype=torch.bool), -torch.inf)
        contrast = F.cross_entropy(sim[ok], j[ok])
        w = nash([acc, fair, contrast], list(model.parameters()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optim.step()
        log.append(
            [
                task,
                seed,
                "joint",
                i + 1,
                float(acc.detach()),
                float(fair.detach()),
                float(contrast.detach()),
                *w,
                err,
                time.monotonic() - tt,
            ]
        )
        if i + 1 in (100, 300, 550):
            save("BAM" + str(i + 1))
    pd.DataFrame(
        log,
        columns="task seed stage step bce transport contrast w_acc w_ot w_con row_residual fit_seconds".split(),
    ).to_csv(history / "neural.csv", index=False)
    assert np.isfinite(np.asarray([r[4:] for r in log])).all()
    return data
