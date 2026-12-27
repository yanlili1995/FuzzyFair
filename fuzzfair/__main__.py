from argparse import ArgumentParser
from pathlib import Path

from threadpoolctl import threadpool_limits

from . import experiments
from .datasets import TASKS


def main():
    parser = ArgumentParser(prog="python -m fuzzfair")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("demo", help="Fit and evaluate a synthetic binary task offline.")
    for name in ["select", "central", "study", "federated"]:
        p = sub.add_parser(name)
        p.set_defaults(checks=None)
        tasks = TASKS[4:] if name == "federated" else TASKS
        p.add_argument("--tasks", nargs="+", choices=tasks, default=tasks)
        p.add_argument("--out", type=Path, default=Path("runs") / name)
        p.add_argument("--raw", type=Path, default=Path("data"))
        enc = p.add_mutually_exclusive_group()
        enc.add_argument("--embeddings", type=Path)
        if name != "select":
            enc.add_argument("--fixed-fields", action="store_true")
            seeds = list(range(4101, 4106)) if name == "federated" else list(range(1101, 1111))
            p.add_argument("--seeds", nargs="+", type=int, choices=seeds, default=seeds)
            inputs = p.add_mutually_exclusive_group()
            inputs.add_argument("--archive", type=Path)
            inputs.add_argument("--counts", type=Path)
            if name != "federated":
                inputs.add_argument("--checks", type=Path)
            if name == "central":
                p.add_argument("--core", action="store_true")
                p.add_argument("--draws", type=int, default=200)
        else:
            p.set_defaults(fixed_fields=False, counts=None, checks=None, archive=None)
    plot = sub.add_parser("plot")
    plot.add_argument("--central", type=Path, default=Path("runs/central"))
    plot.add_argument("--study", type=Path, default=Path("runs/study"))
    plot.add_argument("--out", type=Path, default=Path("runs/figures"))
    args = parser.parse_args()
    if args.action == "demo":
        experiments.demo()
        return
    if args.action == "central":
        if args.checks and not args.core:
            parser.error(
                "Use --core with --checks. Candidate scores are absent from the manuscript checks."
            )
        if args.draws < 0:
            parser.error("Use a nonnegative draw count.")
    for name in ["seeds", "tasks"]:
        values = getattr(args, name, [])
        if len(values) != len(set(values)):
            parser.error("Specify each task and seed once.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "plot":
        from .plots import plot_results

        plot_results(args.central, args.study, args.out)
    elif args.action == "select":
        experiments.select_fields(args)
    else:
        getattr(experiments, args.action)(args)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
