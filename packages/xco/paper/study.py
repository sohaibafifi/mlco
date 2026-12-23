"""Matched model-tree fits, deterministic controls and one inference per case."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import xco
from xco import native
from xco.optim import OPTIMIZERS
from xco.tree import BUDGET, SMOKE_BUDGET, arms
from xco.tree_data import TASKS

from .controls import CONTROLS, regret3, savings
from .panels import Case


@dataclass(frozen=True)
class Job:
    method: str
    seed: int | None
    construction: str
    parameters: dict
    backend: str = "python"

    @property
    def name(self) -> str:
        return self.method if self.seed is None else f"{self.method}-{self.seed}"


def jobs(
    problem: str, smoke: bool, workers: int, optimizer: str = "both", *, backend: str = "python"
) -> list[Job]:
    if backend not in ("python", "native"):
        raise ValueError(f"Unknown inference backend: {backend}")
    if optimizer not in (*OPTIMIZERS, "both"):
        raise ValueError(f"Unknown optimizer: {optimizer}")
    construction = TASKS[problem].construction
    result = [Job(method, None, construction, {}, backend) for method in CONTROLS[problem]]
    for arm in arms(problem):
        for seed in range(6, 7 if smoke else 16):
            for opt in OPTIMIZERS if optimizer == "both" else (optimizer,):
                params = dict(
                    problem=problem,
                    optimizer=opt,
                    arm=arm,
                    workers=workers,
                    budget=SMOKE_BUDGET if smoke else BUDGET,
                )
                result.append(Job(f"{opt}.{arm}", seed, construction, params, backend))
    return result


def write(path: Path, text: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(job: Job, folder: Path) -> None:
    if job.seed is None:
        return
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (job.name + ".json")
    metadata = path.with_suffix(".meta.json")
    if metadata.exists():
        check_model(job, folder)
        return
    print("Training", job.construction, job.name, flush=True)
    start = perf_counter()
    history: list[dict] = []
    model = xco.train_tree(seed=job.seed, trace=history, **job.parameters)
    elapsed = perf_counter() - start
    temp = path.with_suffix(".tmp")
    xco.save_rule(temp, job.construction, model)
    temp.replace(path)
    record = dict(seconds=elapsed, sha256=digest(path), history=history)
    write(metadata, json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(
        f"  {job.construction} {job.name} trained in {elapsed:.1f}s, {len(model.leaves)} leaves",
        flush=True,
    )


def check_model(job: Job, folder: Path) -> str:
    if job.seed is None:
        return "heuristic"
    path = folder / (job.name + ".json")
    metadata = path.with_suffix(".meta.json")
    if not metadata.exists():
        raise ValueError(f"Train {job.name} first: missing {metadata}")
    record = json.loads(metadata.read_text())
    history = record["history"]
    fitting = sum(r["fitting"] for r in history)
    screening = sum(r["screening"] for r in history)
    if (
        fitting != job.parameters["budget"]
        or history[-1]["scored"] != fitting + screening
        or screening != sum(d["screening"] for d in history[-1]["discovery"])
    ):
        raise ValueError(f"Incomplete training budget: {metadata}")
    expected = record["sha256"]
    if digest(path) != expected:
        raise ValueError(f"Modified rule: {path}")
    return expected


def baseline(method: str, case: Case) -> xco.Solution:
    instance = case.instance
    n = len(instance.xy)
    if method in ("cw", "generalized") and isinstance(instance, xco.routing.CVRPInstance):
        routes = savings(instance, generalized=method == "generalized")
    elif method == "regret3" and isinstance(instance, xco.routing.TimeWindowInstance):
        routes = regret3(instance, case.limit)
    elif method not in ("farthest", "regret"):
        raise ValueError(f"Unsupported control {method!r} for {case.panel}")
    elif isinstance(instance, xco.routing.TSPInstance):
        problem = xco.TSPInsertion(n)
        tour = problem.baseline(instance) if method == "farthest" else problem.regret(instance)
        routes = [tour[1:]]
    else:
        cls = xco.CVRPTW if isinstance(instance, xco.routing.TimeWindowInstance) else xco.CVRPEmpty
        problem = cls(n - 1, instance.Q)
        problem.need = {"tour_dist", "delta", "regret", "edge_excess"}
        routes = problem.baseline(instance) if method == "farthest" else problem.regret(instance)
    return xco.Solution(routes, xco.validate_routes(instance, routes))


def infer(job: Job, root: Path, cases: list[Case]) -> None:
    """One greedy trajectory per case. Read the exported rule, never the training object."""
    stamp = check_model(job, root / "rules")
    folder = root / "predictions"
    folder.mkdir(exist_ok=True)
    path = folder / (job.name + ".jsonl")
    if path.exists():
        return
    print("Solving", job.construction, job.name, len(cases), "cases", flush=True)
    cpp = job.backend == "native"
    path_rule = root / "rules" / (job.name + ".json")
    model = native.load_rule(path_rule) if cpp and job.seed is not None else None
    rule = xco.load_rule(path_rule) if not cpp and job.seed is not None else None
    lines = []
    for case in cases:
        # Both native arms receive the same prebuilt inputs. Time the solver and
        # its validation, not conversion, serialization or the independent replay.
        if cpp:
            instance = native.prepare(case.instance)
            start = perf_counter()
            solution = (
                instance.baseline(job.method, case.limit or 0)
                if model is None
                else model.solve(instance)
            )
        else:
            start = perf_counter()
            solution = (
                baseline(job.method, case) if rule is None else xco.solve(case.instance, rule)
            )
        ms = 1000 * (perf_counter() - start)
        lines.append(
            json.dumps(
                dict(
                    name=case.name,
                    panel=case.panel,
                    rule=stamp,
                    job=job.name,
                    backend=job.backend,
                    ms=ms,
                    routes=solution.routes,
                    distance=solution.objective,
                ),
                allow_nan=False,
            )
        )
    write(path, "\n".join(lines) + "\n")
