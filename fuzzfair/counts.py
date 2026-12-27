from pathlib import Path

import numpy as np


def read_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in (keys if keys is not None else a.files)}


def from_archive(root, task, seed, state=None, full=False):
    root = Path(root)
    tag = f"ext_{task}{state}_{seed}" if state else f"{task}_{seed}"
    data = read_npz(root / "stats" / f"{tag}.npz", ("cells", "attrs", "HGB_cal", "HGB_test"))
    data["train"] = np.load(root / "fit_counts" / f"{tag}.npy", allow_pickle=False)
    if full:
        keys = [name + "_" + part for name in ["RW", "FB", "FBV"] for part in ["cal", "test"]]
        data.update(read_npz(root / "stats" / f"{tag}.npz", keys))
        for label in ["eg", "bam", "dro"]:
            arrays = read_npz(root / "stats" / f"{label}_{tag}.npz")
            data.update({k: x for k, x in arrays.items() if not k.endswith("_shift")})
    return data


def from_checks(root, task, seed):
    root = Path(root)
    tag = f"{task}_{seed}"
    axes = ["sex", "race", "age"]
    if task == "Credit":
        axes[1] = "marital"
    if task == "COMPAS":
        axes = axes[:2]
    if task in ("Employment", "Coverage"):
        axes.append("disability")
    with (
        np.load(root / "group_counts.npz", allow_pickle=False) as d,
        np.load(root / "objective_calibration.npz", allow_pickle=False) as c,
    ):
        return dict(
            attrs=np.array(axes),
            cells=d[tag + "_cells"],
            train=d[tag + "_train"],
            HGB_cal=c[tag],
            HGB_test=d[tag + "_test"],
        )
