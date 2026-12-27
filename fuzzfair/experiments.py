import numpy as np
import pandas as pd

from .baselines import METRICS, benchmark
from .counts import from_archive, from_checks, read_npz
from .datasets import STATES, load
from .federated import simulate
from .metrics import weights
from .selection import assess, cached_encoder, minilm, semantic_scores
from .studies import intersection_rates, sample_decisions, sweep, variants
from .training import train
from .vocabulary import ACTIVE, SCHEMAS, input_id


def encoder_for(args):
    if args.fixed_fields:
        return None
    if args.embeddings:
        return cached_encoder(args.embeddings)
    if args.archive:
        return cached_encoder(args.archive / "compact" / "schema_vectors.npz")
    if args.checks or args.counts:
        return None
    return minilm(args.raw)


def select_fields(args):
    embed = encoder_for(args)
    rows = []
    for task in args.tasks:
        results = assess(SCHEMAS[task], task, embed)
        for key, row in results.items():
            rows.append(
                dict(
                    task=task,
                    context=ACTIVE[task],
                    field=key,
                    score=row["score"],
                    selected=row["selected"],
                    concepts="|".join(row["terms"]),
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "fields.csv", index=False)
    print(frame[frame.selected].to_string(index=False))


def batches(args, task, embed, state=None, full=False):
    raw = None
    for seed in args.seeds:
        tag = f"{task}{state or ''}_{seed}"
        if args.archive:
            data = from_archive(args.archive, task, seed, state, full)
        elif args.checks:
            data = from_checks(args.checks, task, seed)
        elif args.counts:
            data = read_npz(args.counts / (tag + ".npz"))
        else:
            if raw is None:
                raw = load(task, args.raw, state, embed)
            data = train(raw, task, seed, args.out / "history" / tag, full)
            if embed is not None:
                data["semantic_scores"] = semantic_scores(task, data["attrs"], embed)
            folder = args.out / "counts"
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder / (tag + ".npz"), **data)
        if full and "EGodds" not in data:
            raise ValueError(
                "Full comparison needs candidate counts. Use central --core or train all methods."
            )
        yield seed, data


def export_summary(frame, groups, name):
    summary = frame.groupby(groups, sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(a) for a in summary.columns]
    summary.to_csv(name)
    return summary


def export_task_table(frame, folder):
    export_summary(frame, ["task", "method"], folder / "task_mean_sd.csv")
    means = frame.groupby(["task", "method"], sort=False)[METRICS].mean()
    ranks = means.copy()
    for metric in METRICS:
        ranks[metric] = (
            means[metric]
            .groupby(level=0)
            .rank(method="dense", ascending=metric not in ("ACC", "BAC"))
        )
    ranks.to_csv(folder / "task_ranks.csv")
    avg = means.groupby("method", sort=False).mean()
    avg.to_csv(folder / "macro.csv")
    print(avg.round(6).to_string())


def central(args):
    encoder = encoder_for(args)
    rows, logs, choices = [], [], []
    rules = args.out / "rules"
    rules.mkdir(exist_ok=True)
    saved = []
    for task in args.tasks:
        for seed, data in batches(args, task, encoder, full=not args.core):
            meta = dict(task=task, seed=seed)
            records, tables, solvers, paths = benchmark(data, full=not args.core)
            rows.extend(dict(**meta, **r) for r in records)
            logs.extend(dict(**meta, **r) for r in solvers)
            choices.extend(dict(**meta, **r) for r in paths)
            file = rules / f"{task}_{seed}.npz"
            w = weights(data["cells"], data["train"])[0]
            np.savez_compressed(
                file,
                cells=data["cells"],
                attrs=data["attrs"],
                weights=w,
                train=data["train"],
                HGB_test=data["HGB_test"],
                **tables,
            )
            if task == "Adult" and seed == 1101:
                pd.DataFrame(intersection_rates(data, tables["FuzzFair"])).to_csv(
                    args.out / "adult_rates.csv", index=False
                )
            saved.append((task, seed, file))
            print(task, seed, len(records), "methods", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "seven_tasks.csv", index=False)
    pd.DataFrame(logs).to_csv(args.out / "solvers.csv", index=False)
    if choices:
        pd.DataFrame(choices).to_csv(args.out / "mixtures.csv", index=False)
    export_task_table(frame, args.out)
    compare_with_odds(frame, args.out)
    if args.draws:
        rng = np.random.default_rng(1101)
        sample = []
        for task, seed, file in sorted(saved):
            data = read_npz(file)
            for method in ("FuzzFair", "Odds"):
                outcome = sample_decisions(data, data[method], rng, args.draws)
                sample.append(
                    dict(task=task, seed=seed, method=method, repetitions=args.draws, **outcome)
                )
        pd.DataFrame(sample).to_csv(args.out / "sampled.csv", index=False)


def field_scores(args, encoder, task, data):
    if args.fixed_fields:
        return None
    if encoder is not None:
        return semantic_scores(task, data["attrs"], encoder)
    if "semantic_scores" in data:
        return data["semantic_scores"]
    if args.checks:
        rows = pd.read_csv(args.checks / "term_scores.csv")
        df = rows[(rows.family == "Curated") & (rows.source == task)].copy()
        scores = (df.eligible * df["T"] * df.V).groupby(df.field).max()
        return np.array([scores[input_id(task, a)] for a in data["attrs"]])
    return None


def study(args):
    encoder = encoder_for(args)
    rows, logs, grid, grid_logs = [], [], [], []
    for task in args.tasks:
        for seed, data in batches(args, task, encoder):
            meta = dict(task=task, seed=seed)
            scores = field_scores(args, encoder, task, data)
            for row, log, _ in variants(data, scores):
                rows.append(dict(**meta, **row))
                logs.append(dict(**meta, **log))
            for row, log in sweep(data):
                grid.append(dict(**meta, **row))
                grid_logs.append(dict(**meta, **log))
            print(task, seed, "done", flush=True)
    variants_frame = pd.DataFrame(rows)
    variants_frame.to_csv(args.out / "variants.csv", index=False)
    pd.DataFrame(logs).to_csv(args.out / "variant_solvers.csv", index=False)
    export_summary(variants_frame, ["task", "method"], args.out / "variant_mean_sd.csv")
    per_seed = variants_frame.groupby(["method", "seed"])[METRICS].mean().reset_index()
    print(
        export_summary(per_seed, ["method"], args.out / "variant_macro.csv")
        .round(6)
        .to_string()
    )
    grid_frame = pd.DataFrame(grid)
    grid_frame.to_csv(args.out / "grid.csv", index=False)
    pd.DataFrame(grid_logs).to_csv(args.out / "grid_solvers.csv", index=False)
    keys = ["task", "bins", "budget"]
    export_summary(grid_frame, keys, args.out / "grid_mean_sd.csv")
    grid_frame.groupby(keys)[METRICS].mean().groupby(["bins", "budget"]).mean().to_csv(
        args.out / "grid_macro.csv"
    )
    high = grid_frame[grid_frame.bins == 200].set_index(["task", "seed", "budget"])
    changes = 100 * (
        high.xs(0.03, level="budget")[METRICS] - high.xs(0.02, level="budget")[METRICS]
    )
    changes.to_csv(args.out / "tradeoff_pp.csv")


def federated(args):
    encoder = encoder_for(args)
    pooled, local, logs, equivalence = [], [], [], []
    folder = args.out / "federated_rules"
    folder.mkdir(exist_ok=True)
    for task in args.tasks:
        per_seed = {s: {} for s in args.seeds}
        for state in STATES:
            for seed, data in batches(args, task, encoder, state=state):
                per_seed[seed][state] = data
        for seed, sites in per_seed.items():
            items, site_items, history, check, tables = simulate(sites)
            meta = dict(task=task, seed=seed, repeat=seed - 4100)
            pooled.extend(dict(**meta, **item) for item in items)
            local.extend(dict(**meta, **item) for item in site_items)
            logs.extend(dict(**meta, **item) for item in history)
            equivalence.append(dict(**meta, **check))
            np.savez_compressed(folder / f"{task}_{seed}.npz", **tables)
            print(task, seed, "pooled", flush=True)
    for label, records in [
        ("pooled", pooled),
        ("sites", local),
        ("solvers", logs),
        ("equivalence", equivalence),
    ]:
        pd.DataFrame(records).to_csv(args.out / f"five_states_{label}.csv", index=False)
    frame = pd.DataFrame(pooled)
    export_summary(frame, ["task", "method"], args.out / "five_states_mean_sd.csv")
    macro = frame.groupby(["task", "method"])[METRICS].mean().groupby("method").mean()
    macro.to_csv(args.out / "five_states_macro.csv")
    print(macro.round(6).to_string())


def demo():
    from .classifier import FuzzFair
    from .metrics import binary_table, evaluate
    from .training import split

    rng = np.random.default_rng(1101)
    A = rng.integers(0, 2, size=(8000, 3))
    X = rng.normal(size=(len(A), 5))
    z = X[:, 0] + 0.75 * X[:, 1] - 0.4 * X[:, 2] + (A - 0.5) @ np.array([0.9, -0.6, 0.4])
    y = (z + rng.logistic(size=len(A)) > 0).astype(int)
    X = np.c_[X, A]
    tr, ca, te = split(y, binary_table(A)[1], 1101)
    model = FuzzFair().fit(X[tr], y[tr], A[tr], X[ca], y[ca], A[ca])
    baseline = model.reference_.predict_proba(X[te])[:, 1] >= 0.5
    adjusted = model.selection_probability(X[te], A[te])
    results = {
        label: evaluate(y[te], p, A[te], model.weights_)
        for label, p in [("GBDT", baseline), ("FuzzFair", adjusted)]
    }
    print(pd.DataFrame(results).T.round(6).to_string())
    return results


def compare_with_odds(frame, out):
    by_split = frame.pivot(index=["task", "seed"], columns="method", values="J")
    paired = pd.DataFrame(
        {
            "J_reduction": by_split["Odds"] - by_split["FuzzFair"],
            "best_J": by_split.min(axis=1),
            "FuzzFair_is_best": by_split["FuzzFair"].eq(by_split.min(axis=1)),
        }
    )
    by_metric = frame.set_index(["task", "seed", "method"])
    for metric in ["ACC", "BAC"]:
        pivot = by_metric[metric].unstack("method")
        paired["loss_" + metric + "_pp"] = 100 * (pivot["GBDT"] - pivot["FuzzFair"])
    paired.to_csv(out / "paired.csv")
    means = by_split.groupby("task").mean()
    if len(means) > 1:
        omitted = []
        for task in means.index:
            other = means.drop(index=task)
            reduction = 100 * (1 - other["FuzzFair"].mean() / other["Odds"].mean())
            omitted.append(dict(omitted=task, reduction_percent=reduction))
        pd.DataFrame(omitted).to_csv(out / "leave_one_out.csv", index=False)
