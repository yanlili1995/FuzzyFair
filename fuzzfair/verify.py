from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import METRICS


def compare(actual, expected, keys, columns, label, atol):
    left = actual.set_index(keys, verify_integrity=True).sort_index()
    right = expected.set_index(keys, verify_integrity=True).sort_index()
    if not left.index.equals(right.index):
        raise ValueError(
            f"{label} has different tasks, seeds, or methods. Use the full experiment for this check."
        )
    diff = (left[columns] - right[columns]).abs()
    err = diff.to_numpy().max()
    if not np.isfinite(err) or err > atol:
        pos = np.unravel_index(np.argmax(diff.to_numpy()), diff.shape)
        row, metric = left.index[pos[0]], columns[pos[1]]
        raise ValueError(f"{label} differs by {err:.5g} at {row} for {metric}.")
    print(f"{label} passed for {len(left)} rows, maximum difference {err:.3g}")


def main():
    p = ArgumentParser()
    p.add_argument("--checks", type=Path, required=True)
    p.add_argument("--select", type=Path)
    p.add_argument("--central", type=Path)
    p.add_argument("--study", type=Path)
    p.add_argument("--federated", type=Path)
    p.add_argument("--atol", type=float, default=1e-9)
    a = p.parse_args()
    if not any([a.select, a.central, a.study, a.federated]):
        p.error("Specify at least one result directory.")
    if not np.isfinite(a.atol) or a.atol < 0:
        p.error("Use a finite nonnegative tolerance.")

    def read(name):
        return pd.read_csv(a.checks / (name + ".csv"))

    if a.select:
        raw = read("field_scores")
        ref = raw[raw.family == "Curated"].rename(
            columns={"source": "task", "Proposed": "score"}
        )
        results = pd.read_csv(a.select / "fields.csv")
        compare(results, ref, ["task", "field"], ["score"], "Field scores", a.atol)
        expected = ref[ref.score >= 0.25].set_index(["task", "field"]).index
        actual = results[results.selected].set_index(["task", "field"]).index
        if set(expected) != set(actual):
            raise ValueError("Different sensitive fields at the published cutoff.")
    if a.central:
        actual = pd.read_csv(a.central / "seven_tasks.csv")
        ref = read("seven_tasks")
        if set(actual.method) == {"GBDT", "Odds", "MD-G", "FuzzFair"}:
            ref = ref[ref.method.isin(actual.method)]
        compare(actual, ref, ["task", "seed", "method"], METRICS, "Centralized results", a.atol)
    if a.study:
        records = pd.read_csv(a.study / "variants.csv")
        ref = read("objective_results")
        actual = records[records.method.isin(ref.method)]
        compare(actual, ref, ["task", "seed", "method"], METRICS, "Graph objectives", a.atol)
        if "Product" in set(records.method):
            weights = records[records.method.isin(["FuzzFair", "Product"])].copy()
            weights["weight"] = weights.method.map(
                {"FuzzFair": "contrast", "Product": "product"}
            )
            compare(
                weights,
                read("weight_comparison"),
                ["task", "seed", "weight"],
                METRICS,
                "Weight comparison",
                a.atol,
            )
        grid = pd.read_csv(a.study / "grid.csv")
        main = grid[(grid.bins == 200) & (grid.budget == 0.02)]
        compare(
            main,
            ref[ref.method == "FuzzFair"],
            ["task", "seed"],
            METRICS,
            "Default grid point",
            a.atol,
        )
    if a.federated:
        for level in ("pooled", "sites"):
            tag = "five_states_" + level
            keys = ["task", "repeat", "method"] + (["site"] if level == "sites" else [])
            compare(
                pd.read_csv(a.federated / (tag + ".csv")), read(tag), keys, METRICS, tag, a.atol
            )


if __name__ == "__main__":
    main()
