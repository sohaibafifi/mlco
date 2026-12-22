"""Train and apply explainable routing rules."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from .routing import CONSTRUCTIONS
from .rule import load_rule, save_rule
from .solve import solve
from .train import train


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="xco", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Fit a portable rule on synthetic instances.")
    fit.add_argument("--problem", choices=CONSTRUCTIONS, required=True)
    fit.add_argument("--kind", choices=("linear", "mtree_linear"), default="linear")
    fit.add_argument("--size", type=int, default=10)
    fit.add_argument("--instances", type=int, default=32, help="Number of reference solutions.")
    fit.add_argument("--concepts", nargs="+", help="Ordered subset of named concepts.")
    fit.add_argument("--iters", type=int, default=2, help="TRPO updates; 0 for imitation only.")
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("solve", help="Construct and validate one solution.")
    run.add_argument("instance", type=Path)
    run.add_argument("--rule", type=Path, required=True)
    run.add_argument("--explain", action="store_true")
    bench = commands.add_parser("benchmark", help="Score one rule across JSON instances.")
    bench.add_argument("instances", type=Path, nargs="+")
    bench.add_argument("--rule", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            model = train(
                args.problem,
                kind=args.kind,
                size=args.size,
                instances=args.instances,
                concepts=args.concepts,
                iters=args.iters,
                seed=args.seed,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_rule(args.out, args.problem, model)
            print(model.describe())
            return
        rule = load_rule(args.rule)
        if args.command == "solve":
            result = asdict(solve(args.instance, rule, explain=args.explain))
        else:
            rows = [
                {"instance": str(path), "objective": solve(path, rule).objective}
                for path in args.instances
            ]
            result = {"cases": rows, "mean_objective": fmean(row["objective"] for row in rows)}
        print(json.dumps(result, indent=2, allow_nan=False))
    except ModuleNotFoundError as error:
        if error.name != "sklearn":
            raise
        parser.error("Install xco[train] to fit imitation models and trees")
    except (OSError, ValueError) as error:
        parser.error(str(error))
