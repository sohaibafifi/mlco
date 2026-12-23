"""Run the matched XCO model-tree campaign from a Git checkout."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
from itertools import zip_longest
from pathlib import Path

from xco.optim import OPTIMIZERS, POPULATION
from xco.tree import BLOCK, PAIRS
from xco.tree_data import TASKS

from . import confirmation, panels, study, worker
from .interpret import interpret_study
from .report import report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT = Path("outputs/xco-paper")
PROTOCOL = "residual-v2"


def initialize(root: Path, problem: str, args: argparse.Namespace, jobs: list[study.Job]) -> None:
    """Reject a resume after any change of sources, cases, environment or budgets."""
    package = HERE.parent
    sources = [ROOT / "uv.lock", package / "pyproject.toml", panels.REFERENCES, HERE / "run.sh"]
    sources.extend(package.glob("src/xco/**/*.py"))
    sources.extend(HERE.glob("*.py"))
    sources.extend(
        p for p in (package / "native").iterdir() if p.suffix in {".cpp", ".hpp", ".txt", ".toml"}
    )
    dependencies = ["xco", "xco-native", "numpy", "scipy"]
    if args.optimizer != "paired-dfo":
        dependencies.append("cma")
    plan = dict(
        protocol=PROTOCOL,
        problem=problem,
        profile=args.profile,
        inference_backend=args.backend,
        equal_cost_edge_order="position" if args.backend == "native" else "numpy-default",
        savings_order="normalized-scalar" if args.backend == "native" else "normalized-blas",
        literature=not args.synthetic_only,
        synthetic_sizes=[20, 50],
        synthetic_per_size=2 if args.profile == "smoke" else 128,
        optimizer=args.optimizer,
        block=BLOCK,
        paired_directions=PAIRS,
        population=POPULATION,
        initialization="geometric (except zero arm)",
        budget_unit="coefficient fitting constructions; screening counted separately",
        parent_concepts=TASKS[problem].base_names,
        main_leaves=[2, 3, 4, 5, 6, 7],
        training_size=50,
        cvrp50_confirmation=confirmation.plan(args.profile == "smoke")
        if problem == "cvrp"
        else None,
        context=TASKS[problem].context,
        objective="fleet_then_distance" if problem == "vrptw" else "distance",
        training_starts=1,
        inference_starts=1,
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
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Nonempty output without a manifest: {root}")
    root.mkdir(parents=True, exist_ok=True)
    # The remote job uses a git archive and the revision recorded at export.
    if (ROOT / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    else:
        revision = ROOT / "REVISION"
        commit = revision.read_text().strip() if revision.is_file() else "unversioned"
    study.write(
        manifest,
        json.dumps(dict(commit=commit, parallel=args.parallel, plan=plan), indent=2) + "\n",
    )


def run(args: argparse.Namespace) -> None:
    smoke = args.profile == "smoke"
    folder = args.out or DEFAULT / PROTOCOL / args.profile / args.optimizer
    if args.out is None and args.backend == "native":
        folder = folder.with_name(f"{args.optimizer}-native")
    jobs = {}
    cases = {}
    for problem in args.problems:
        panel = []
        if args.stage not in ("train", "confirm"):
            if not args.synthetic_only:
                panel = panels.literature(problem, args.cache, smoke=smoke, offline=args.offline)
                print(f"{problem}: {len(panel)} published cases verified", flush=True)
            if args.stage == "fetch":
                continue
            panel += panels.synthetic(problem, 2 if smoke else 128)
        cases[problem] = panel
        jobs[problem] = study.jobs(
            problem, smoke, args.workers, args.optimizer, backend=args.backend
        )
        initialize(folder / problem, problem, args, jobs[problem])
    if args.stage == "fetch":
        return
    print(f"{PROTOCOL}: {folder}", flush=True)
    # Interleave the three tasks and the two optimizers. Never write one job twice.
    tasks = [
        (p, job, folder / p)
        for group in zip_longest(*jobs.values())
        for p, job in zip(jobs, group, strict=True)
        if job is not None
    ]
    phases = (
        ["main", "confirm", "ablations", "infer", "report", "interpret"]
        if args.stage == "all"
        else [args.stage]
    )
    worker.set_cases(cases)
    pool = (
        ProcessPoolExecutor(args.parallel, initializer=worker.set_cases, initargs=(cases,))
        if args.parallel > 1
        else None
    )
    try:
        for phase in phases:
            print(f"=== {phase} ===", flush=True)
            if phase == "confirm":
                if "cvrp" in jobs:
                    confirmation.confirm(
                        folder / "cvrp",
                        jobs["cvrp"],
                        smoke,
                        min(128, args.parallel * args.workers),
                    )
                continue
            stage = "train" if phase in ("main", "ablations") else phase
            if stage == "report":
                for problem in jobs:
                    report(folder / problem, jobs[problem], cases[problem])
                continue
            work = [task for task in tasks if stage == "infer" or task[1].seed is not None]
            if phase in ("main", "ablations"):
                work = [t for t in work if t[1].method.endswith(".full") == (phase == "main")]
            if pool is None:
                for task in work:
                    worker.run_job(stage, *task)
            else:
                futures = [pool.submit(worker.run_job, stage, *task) for task in work]
                for done, future in enumerate(as_completed(futures), 1):
                    future.result()
                    print(f"{phase} {done}/{len(work)}", flush=True)
            if stage == "interpret":
                for problem in jobs:
                    interpret_study(folder / problem, jobs[problem], cases[problem])
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        worker.set_cases({})
    if args.stage in ("all", "interpret"):
        from .tables import tables

        if all((folder / p / "summary.csv").exists() for p in jobs):
            tables(folder, jobs)
    print("Complete:", folder, flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("smoke", "paper"))
    parser.add_argument("--optimizer", choices=("both", *OPTIMIZERS), default="both")
    parser.add_argument(
        "--stage",
        choices=("fetch", "train", "confirm", "infer", "report", "interpret", "all"),
        default="all",
    )
    parser.add_argument(
        "--problems", nargs="+", choices=list(panels.PANELS), default=list(panels.PANELS)
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Native threads per training process."
    )
    parser.add_argument("--parallel", type=int, default=1, help="Concurrent independent jobs.")
    parser.add_argument(
        "--backend",
        choices=("python", "native"),
        default="python",
        help="Inference engine for both learned rules and controls.",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=DEFAULT / "data")
    parser.add_argument(
        "--offline", action="store_true", help="Use only previously verified local data."
    )
    parser.add_argument(
        "--synthetic-only", action="store_true", help="Exclude all literature cases."
    )
    args = parser.parse_args(argv)
    if len(set(args.problems)) != len(args.problems):
        parser.error("Each problem can appear only once")
    if not 1 <= args.workers <= 128 or not 1 <= args.parallel <= 128:
        parser.error("Choose between 1 and 128 workers and parallel jobs")
    if args.stage == "confirm" and "cvrp" not in args.problems:
        parser.error("The large savings comparison requires CVRP")
    if args.stage == "fetch" and args.synthetic_only:
        parser.error("Nothing to download for synthetic-only panels")
    try:
        run(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
