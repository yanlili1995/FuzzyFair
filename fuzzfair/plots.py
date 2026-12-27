import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from .baselines import METHODS
from .datasets import TASKS
from .studies import RESOLUTIONS, TOLERANCES

LABELS = ["ADU", "COM", "CRE", "KDD", "INC", "EMP", "COV"]
BLUE = (18 / 255, 103 / 255, 199 / 255)
ORANGE = (238 / 255, 118 / 255, 20 / 255)
DARK = (0.045, 0.27, 0.49)
LIGHT = (0.62, 0.76, 0.86)


def radial(values):
    values = np.asarray(values)
    if np.min(values) < 0.01 or np.max(values) > 0.5:
        raise ValueError("Mean gaps fall outside the common paper scale [0.01,0.50].")
    return np.where(
        values <= 0.1,
        0.75 * np.log10(values / 0.01),
        0.75 + 0.25 * np.log(values / 0.1) / np.log(5),
    )


def radar(frame, path):
    means = frame.groupby(["method", "task"])[["FE", "FP"]].mean()
    angles = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    closed = np.r_[angles, 0]
    fig, axes = plt.subplots(3, 4, figsize=(8.1, 6.0), subplot_kw=dict(projection="polar"))
    fig.subplots_adjust(
        wspace=0.36, hspace=0.62, left=0.045, right=0.955, bottom=0.118, top=0.916
    )
    for i, (ax, method) in enumerate(zip(axes.flat, METHODS, strict=True)):
        series = means.loc[method].reindex(TASKS)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 1)
        ax.set_xticks(angles, LABELS, fontsize=8)
        ax.tick_params(axis="x", pad=-1.0)
        ax.set_yticks(radial([0.04, 0.10]), [])
        ax.grid(linewidth=0.44, color=".61")
        ax.spines["polar"].set_linewidth(0.72)
        for k, color in [("FE", BLUE), ("FP", ORANGE)]:
            radius = radial(series[k].to_numpy())
            values = np.r_[radius, radius[0]]
            ax.fill(closed, values, color=color, alpha=0.085)
            ax.plot(closed, values, color=color, lw=1)
        ax.set_title(f"({chr(97 + i)}) {method}", fontsize=10.5, fontweight="bold", pad=12)
    fig.legend(
        [Line2D([], [], color=c, lw=1.4) for c in (BLUE, ORANGE)],
        ["W-AEOD", "W-ASPD"],
        ncol=2,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.055, 0.002),
        fontsize=10,
    )
    fig.text(0.51, 0.037, "Piecewise log scale", ha="center", va="center", fontsize=9)
    scale = fig.add_axes([0.635, 0.036, 0.305, 0.001])
    scale.set_xlim(0, 1)
    scale.set_xticks(radial([0.01, 0.04, 0.10, 0.50]), ["0.01", "0.04", "0.10", "0.50"])
    scale.tick_params(axis="x", labelsize=8, pad=1)
    scale.set_yticks([])
    for side in ("top", "left", "right"):
        scale.spines[side].set_visible(False)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def bars(frame, path):
    cmap = LinearSegmentedColormap.from_list(
        "ink",
        np.array(
            [
                [246, 251, 255],
                [223, 239, 255],
                [201, 231, 253],
                [168, 214, 248],
                [123, 189, 236],
                [65, 154, 220],
                [18, 101, 181],
                [7, 60, 129],
                [6, 30, 73],
            ]
        )
        / 255,
    )
    fig = plt.figure(figsize=(7.6, 7.0))
    fig.subplots_adjust(
        left=0.035, right=0.97, top=0.955, bottom=0.04, wspace=0.08, hspace=0.18
    )
    bounds = {"ACC": (0.75, 0.80), "BAC": (0.67, 0.72), "FE": (0, 0.15), "FP": (0, 0.20)}
    bins = RESOLUTIONS[::-1]
    xx, yy = np.meshgrid(np.arange(5), np.arange(5))
    for i, (metric, label) in enumerate(
        [("ACC", "ACC"), ("BAC", "BAC"), ("FE", "W-AEOD"), ("FP", "W-ASPD")]
    ):
        matrix = (
            frame.pivot(index="bins", columns="budget", values=metric)
            .loc[list(bins), list(TOLERANCES)]
            .to_numpy()
        )
        lo, hi = bounds[metric]
        lo = min(lo, np.floor(100 * matrix.min()) / 100)
        hi = max(hi, np.ceil(100 * matrix.max()) / 100)
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        ax.set_proj_type("ortho")
        ax.zaxis.set_ticks_position("lower")
        ax.view_init(elev=28, azim=-52)
        ax.set_box_aspect((1, 1, 0.68), zoom=0.98)
        ax.bar3d(
            xx.ravel() - 0.255,
            yy.ravel() - 0.255,
            lo,
            0.51,
            0.51,
            matrix.ravel() - lo,
            color=cmap((matrix.ravel() - lo) / (hi - lo)),
            edgecolor="black",
            linewidth=0.16,
            shade=False,
        )
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(-0.5, 4.5)
        ax.set_zlim(lo, hi)
        ax.set_xticks(range(5), [f"{100 * t:g}" for t in TOLERANCES])
        ax.set_yticks(range(5), bins)
        ax.set_zticks(np.linspace(lo, hi, 5 if metric == "FP" else 6))
        ax.zaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(labelsize=9.5, pad=-2)
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor("white")
            axis.pane.set_edgecolor(".81")
            axis.line.set_linewidth(0.55)
        ax.set_title(f"({chr(97 + i)}) {label}", pad=-2, fontsize=13)
        ax.set_xlabel("Tolerance (pp)", labelpad=2, fontsize=11)
        ax.set_ylabel("Bins", labelpad=2, fontsize=11)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def tradeoff(frame, path):
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 5.5))
    fig.subplots_adjust(hspace=0.42)
    tasks = [t for t in TASKS if t in set(frame.task)]
    labels = [LABELS[TASKS.index(t)] for t in tasks]
    x = np.arange(len(tasks))
    for i, (ax, metric) in enumerate(zip(axes, ["J", "ACC"], strict=True)):
        groups = [frame[frame.task == t].sort_values("seed")[metric].to_numpy() for t in tasks]
        means = [g.mean() for g in groups]
        ax.bar(x, means, color=LIGHT, edgecolor=DARK, width=0.52, linewidth=0.62)
        for j, values in enumerate(groups):
            occupied = []
            gap = max(float(np.ptp(np.concatenate(groups))) * 0.032, 0.001)
            for val in sorted(values):
                candidates = [
                    0,
                    0.087,
                    -0.087,
                    0.174,
                    -0.174,
                    0.261,
                    -0.261,
                    0.348,
                    -0.348,
                    0.435,
                    -0.435,
                ]
                left = min(
                    candidates,
                    key=lambda m: sum(
                        abs(val - v) < gap and abs(m - u) < 0.075 for u, v in occupied
                    ),
                )
                occupied.append((left, val))
            ax.scatter(
                [j + u for u, _ in occupied],
                [v for _, v in occupied],
                marker="s",
                s=8,
                color=DARK,
                linewidths=0,
                zorder=5,
            )
        ax.axhline(0, color=".2", lw=0.65)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.4, color=".87")
        ax.spines[["right", "top"]].set_visible(False)
        span = max(0.01, np.max(np.abs(np.concatenate(groups))))
        ax.set_ylim(
            min(0, np.min(np.concatenate(groups))) - span * 0.09,
            max(0, np.max(np.concatenate(groups))) + span * 0.23,
        )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.set_xticks(x, labels)
        for j, v in enumerate(means):
            ax.text(
                j,
                0.95,
                f"{v:.3f}",
                ha="center",
                va="top",
                fontsize=9,
                color=DARK,
                transform=ax.get_xaxis_transform(),
            )
        ax.set_title(
            f"({chr(97 + i)}) Change in {metric} (pp)",
            loc="left",
            fontsize=11,
            pad=8,
            fontweight="bold",
        )
    axes[0].legend(
        handles=[
            Patch(facecolor=LIGHT, edgecolor=DARK, label="Mean"),
            Line2D([], [], marker="s", color=DARK, ms=4, ls="none", label="Individual split"),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9,
        borderaxespad=0,
        handlelength=1.2,
        columnspacing=1,
    )
    fig.savefig(path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def plot_results(central, study, out):
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "pdf.fonttype": 42,
        }
    ):
        data = pd.read_csv(central / "seven_tasks.csv")
        complete = data.groupby("method").task.nunique()
        if set(complete.index) != set(METHODS) or not complete.eq(7).all():
            raise ValueError("The radar grid requires all seven tasks and all twelve methods.")
        grid = pd.read_csv(study / "grid.csv")
        if set(grid.task) != set(TASKS):
            raise ValueError("Run the sensitivity study for all seven tasks.")
        macro = (
            grid.groupby(["task", "bins", "budget"])[["ACC", "BAC", "FE", "FP"]]
            .mean()
            .groupby(["bins", "budget"])
            .mean()
            .reset_index()
        )
        radar(data, out / "FuzzFair_PanelD.pdf")
        bars(macro, out / "FuzzFair_Bins.pdf")
        tradeoff(pd.read_csv(study / "tradeoff_pp.csv"), out / "FuzzFair_Tradeoff.pdf")
