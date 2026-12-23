"""Train and apply explainable routing rules."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from .insertion import train_insertion
from .interpretability import interpret, model_complexity
from .optim import OPTIMIZERS
from .routing import CONSTRUCTIONS
from .rule import load_rule, save_rule
from .solve import solve
from .train import train
from .vrptw import train_vrptw
from .vrptw_data import DISTRIBUTIONS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="xco", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Fit a portable rule on synthetic instances.")
    fit.add_argument(
        "--problem", choices=[c for c in CONSTRUCTIONS if not c.endswith("_empty")], required=True
    )
    fit.add_argument("--kind", choices=("linear", "mtree_linear"), default="linear")
    fit.add_argument("--size", type=int, default=10)
    fit.add_argument(
        "--instances", type=int, default=32, help="Synthetic cases for concept scaling."
    )
    fit.add_argument("--concepts", nargs="+", help="Ordered subset of named concepts.")
    fit.add_argument("--iters", type=int, default=2, help="Paired updates or CMA-ES generations.")
    fit.add_argument("--batch", type=int, default=8, help="Pairs or shared cases per update.")
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--out", type=Path, required=True)
    insert = commands.add_parser(
        "train-insertion", help="Fit the single-start, seven-leaf CVRP50 rule."
    )
    insert.add_argument(
        "--width", type=int, choices=(20, 21), default=21, help="Number of concepts."
    )
    insert.add_argument("--seed", type=int, default=6)
    insert.add_argument(
        "--updates", type=int, default=4000, help="Total updates across both phases."
    )
    insert.add_argument("--batch", type=int, default=64, help="Pairs or shared cases per update.")
    insert.add_argument("--workers", type=int, default=5, help="CPU threads for batch evaluation.")
    insert.add_argument("--out", type=Path, required=True)
    tw = commands.add_parser("train-vrptw", help="Fit an empty-start fleet-first CVRPTW50 rule.")
    tw.add_argument("--seed", type=int, default=6)
    tw.add_argument("--width", type=int, choices=(32, 39), default=39)
    tw.add_argument("--workers", type=int, default=5)
    tw.add_argument("--distribution", choices=DISTRIBUTIONS, default="solomon")
    tw.add_argument(
        "--steps", type=int, help="Default: 600 paired DFO steps or 150 CMA-ES generations."
    )
    tw.add_argument(
        "--adaptive",
        action="store_true",
        help="Fit up to eight extra tree splits during training only.",
    )
    tw.add_argument(
        "--cold-start",
        action="store_true",
        help="Use zeros instead of historical seed 6-15 initialization.",
    )
    tw.add_argument("--out", type=Path, required=True)
    for trainer in (fit, insert, tw):
        trainer.add_argument("--optimizer", choices=OPTIMIZERS, default="paired-dfo")
    run = commands.add_parser("solve", help="Construct and validate one solution.")
    run.add_argument("instance", type=Path)
    run.add_argument("--rule", type=Path, required=True)
    run.add_argument("--explain", action="store_true")
    explain = commands.add_parser(
        "interpret", help="Measure sparsity, tree depth and explanation size."
    )
    explain.add_argument("instance", nargs="?", type=Path, help="Omit for structural metrics only.")
    explain.add_argument("--rule", type=Path, required=True)
    bench = commands.add_parser("benchmark", help="Score one rule across JSON instances.")
    bench.add_argument("instances", type=Path, nargs="+")
    bench.add_argument("--rule", type=Path, required=True)
    for cmd in (run, bench):
        cmd.add_argument("--backend", choices=("python", "native"), default="python")
    args = parser.parse_args(argv)
    try:
        if args.command == "train-vrptw":
            rule = train_vrptw(
                seed=args.seed,
                optimizer=args.optimizer,
                steps=args.steps,
                width=args.width,
                workers=args.workers,
                distribution=args.distribution,
                cold_start=args.cold_start,
                adaptive=args.adaptive,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_rule(args.out, rule.construction, rule)
            print(rule.describe())
            return
        if args.command == "train-insertion":
            rule = train_insertion(
                width=args.width,
                seed=args.seed,
                updates=args.updates,
                batch=args.batch,
                workers=args.workers,
                optimizer=args.optimizer,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_rule(args.out, rule.construction, rule)
            print(rule.describe())
            return
        if args.command == "train":
            model = train(
                args.problem,
                kind=args.kind,
                size=args.size,
                instances=args.instances,
                concepts=args.concepts,
                iters=args.iters,
                optimizer=args.optimizer,
                batch=args.batch,
                seed=args.seed,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_rule(args.out, args.problem, model)
            print(model.describe())
            return
        rule = load_rule(args.rule)
        if args.command == "interpret":
            if args.instance is None:
                result = asdict(model_complexity(rule))
            else:
                profile = interpret(args.instance, rule)
                result = dict(summary=profile.summary(), counts=asdict(profile.counts))
        elif args.command == "solve":
            result = asdict(solve(args.instance, rule, explain=args.explain, backend=args.backend))
        else:
            rows = [
                {
                    "instance": str(path),
                    "objective": solve(path, rule, backend=args.backend).objective,
                }
                for path in args.instances
            ]
            result = {"cases": rows, "mean_objective": fmean(row["objective"] for row in rows)}
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))
