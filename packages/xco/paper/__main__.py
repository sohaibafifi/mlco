"""Run the XCO insertion study from the repository root."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from xco.optim import OPTIMIZERS, POPULATION

from . import panels, study

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT = Path("outputs/xco-paper")


def initialize(
    root: Path, problem: str, smoke: bool, external: bool, jobs: list[study.Job]
) -> None:
    """Prevent a partial run from silently mixing code, cases or training budgets."""
    package = HERE.parent
    sources = [ROOT / "uv.lock", package / "pyproject.toml", panels.REFERENCES, HERE / "run.sh"]
    sources.extend(package.glob("src/xco/**/*.py"))
    sources.extend(HERE.glob("*.py"))
    if problem == "vrptw" and any(j.parameters.get("cold_start") is False for j in jobs):
        sources.append(package / "src/xco/vrptw_starts.json")
    sources.extend(
        p for p in (package / "native").iterdir() if p.suffix in {".cpp", ".hpp", ".txt", ".toml"}
    )
    optimizer = next(job.parameters["optimizer"] for job in jobs if job.seed is not None)
    dependencies = ["xco", "numpy", "scipy"]
    if optimizer == "cma-es":
        dependencies.append("cma")
    plan = dict(
        problem=problem,
        profile="smoke" if smoke else "paper",
        literature=external,
        synthetic_per_size=2 if smoke else 128,
        optimizer=optimizer,
        population=POPULATION if optimizer == "cma-es" else None,
        objective="fleet_then_distance" if problem == "vrptw" else "distance",
        training_starts=1,
        inference_starts=1,
        post_search=False,
        jobs=[asdict(job) for job in jobs],
        sources={str(path.relative_to(ROOT)): study.digest(path) for path in sorted(sources)},
        environment={p: version(p) for p in dependencies},
        python=platform.python_version(),
        platform=platform.platform(),
    )
    manifest = root / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["plan"] != plan:
            raise ValueError(f"Protocol or environment changed for {root}. Use a fresh --out.")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Nonempty output without a manifest: {root}")
        root.mkdir(parents=True, exist_ok=True)
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        )
        study.write(
            manifest, json.dumps(dict(commit=commit.stdout.strip(), plan=plan), indent=2) + "\n"
        )


def run(args: argparse.Namespace) -> None:
    smoke = args.profile == "smoke"
    for problem in args.problems:
        print(f"{args.profile} / {problem} / {args.stage}", flush=True)
        cases = []
        if args.stage != "train":
            if not args.synthetic_only:
                cases = panels.literature(problem, args.cache, smoke=smoke, offline=args.offline)
                print(f"  {len(cases)} published instances verified", flush=True)
            if args.stage == "fetch":
                continue
            cases += panels.synthetic(problem, 2 if smoke else 128)
        jobs = study.jobs(problem, smoke, args.workers, args.optimizer, vrptw_init=args.vrptw_init)
        root = (args.out or DEFAULT / args.optimizer / args.profile) / problem
        initialize(root, problem, smoke, not args.synthetic_only, jobs)
        if args.stage in ("train", "all"):
            for job in jobs:
                study.train(job, root / "rules")
        if args.stage in ("infer", "all"):
            for job in jobs:
                study.infer(job, root, cases)
        if args.stage in ("report", "all"):
            from .report import report

            report(root, jobs, cases)
        if args.stage in ("interpret", "all"):
            from .interpret import interpret_study

            interpret_study(root, jobs, cases)
        print("  Output:", root, flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("smoke", "paper"))
    parser.add_argument(
        "--vrptw-init",
        choices=("cold", "historical"),
        default="cold",
        help="Start from zeros or reproduce the archived seed-specific warm starts.",
    )
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="paired-dfo")
    parser.add_argument(
        "--stage", choices=("fetch", "train", "infer", "report", "interpret", "all"), default="all"
    )
    parser.add_argument(
        "--problems", nargs="+", choices=list(panels.PANELS), default=list(panels.PANELS)
    )
    parser.add_argument(
        "--workers", type=int, default=5, help="CPU threads for CVRP and VRPTW training."
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Experiment directory; default outputs/xco-paper/OPTIMIZER/PROFILE.",
    )
    parser.add_argument("--cache", type=Path, default=DEFAULT / "data")
    parser.add_argument(
        "--offline", action="store_true", help="Use only previously verified local data."
    )
    parser.add_argument(
        "--synthetic-only", action="store_true", help="Exclude all literature cases."
    )
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 128:
        parser.error("Choose between 1 and 128 workers")
    if args.stage == "fetch" and args.synthetic_only:
        parser.error("Nothing to download for synthetic-only panels")
    try:
        run(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
