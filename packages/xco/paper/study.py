"""One fixed full and one retrained, matched concept ablation per problem."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import xco
from xco.optim import OPTIMIZERS, POPULATION

from .panels import Case


@dataclass(frozen=True)
class Job:
    method: str
    seed: int | None
    construction: str
    parameters: dict

    @property
    def name(self) -> str:
        return self.method if self.seed is None else f"{self.method}-{self.seed}"


def jobs(
    problem: str,
    smoke: bool,
    workers: int,
    optimizer: str = "paired-dfo",
    *,
    vrptw_init: str = "cold",
) -> list[Job]:
    construction = {"tsp": "tsp", "cvrp": "cvrp_empty", "vrptw": "cvrptw_empty"}[problem]
    if vrptw_init not in ("cold", "historical"):
        raise ValueError(f"Unknown VRPTW initialization {vrptw_init!r}")
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unknown XCO optimizer {optimizer!r}")
    # Match the number of scored constructions, not the number of distinct cases.
    budget = 128 if problem == "cvrp" and not smoke else 16
    batch = budget // (POPULATION if optimizer == "cma-es" else 2)
    result = [Job(method, None, construction, {}) for method in ("farthest", "regret")]
    for seed in range(6, 7 if smoke else 16):
        if problem == "cvrp":
            for method, width in [("full", 21), ("no_mutual", 20)]:
                result.append(
                    Job(
                        method,
                        seed,
                        construction,
                        dict(
                            optimizer=optimizer,
                            width=width,
                            workers=workers,
                            updates=14 if smoke else 4000,
                            batch=batch,
                        ),
                    )
                )
        elif problem == "vrptw":
            # Both arms have two leaves. Same bootstrap and same coefficient budget.
            steps = (1 if smoke else 150) * (4 if optimizer == "paired-dfo" else 1)
            for method, width in [("full", 39), ("no_impact", 32)]:
                result.append(
                    Job(
                        method,
                        seed,
                        construction,
                        dict(
                            optimizer=optimizer,
                            workers=workers,
                            steps=steps,
                            width=width,
                            cold_start=vrptw_init == "cold",
                            distribution="solomon",
                            adaptive=False,
                        ),
                    )
                )
        else:
            names = xco.TSPInsertion.concept_names
            ablation = ("no_regret", [name for name in names if name != "regret"])
            for method, columns in [("full", names), ablation]:
                result.append(
                    Job(
                        method,
                        seed,
                        construction,
                        dict(
                            optimizer=optimizer,
                            batch=batch,
                            kind="linear",
                            concepts=columns,
                            size=10 if smoke else 20,
                            instances=8 if smoke else 128,
                            iters=1 if smoke else 300,
                        ),
                    )
                )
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
    print("Training", job.name, flush=True)
    start = perf_counter()
    if job.construction == "cvrp_empty":
        model = xco.train_insertion(seed=job.seed, **job.parameters)
    elif job.construction == "cvrptw_empty":
        model = xco.train_vrptw(seed=job.seed, **job.parameters)
    else:
        model = xco.train(job.construction, seed=job.seed, **job.parameters)
    elapsed = perf_counter() - start
    xco.save_rule(path, job.construction, model)
    write(metadata, json.dumps({"seconds": elapsed, "sha256": digest(path)}, indent=2) + "\n")
    print(f"  {job.name} trained in {elapsed:.1f}s", flush=True)


def check_model(job: Job, folder: Path) -> str:
    if job.seed is None:
        return "heuristic"
    path = folder / (job.name + ".json")
    metadata = path.with_suffix(".meta.json")
    if not metadata.exists():
        raise ValueError(f"Train {job.name} first: missing {metadata}")
    expected = json.loads(metadata.read_text())["sha256"]
    if digest(path) != expected:
        raise ValueError(f"Modified rule: {path}")
    return expected


def baseline(method: str, case: Case) -> xco.Solution:
    instance = case.instance
    n = len(instance.xy)
    if isinstance(instance, xco.routing.TSPInstance):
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
    print("Solving", job.name, len(cases), "cases", flush=True)
    rule = None if job.seed is None else xco.load_rule(root / "rules" / (job.name + ".json"))
    lines = []
    for case in cases:
        start = perf_counter()
        solution = baseline(job.method, case) if rule is None else xco.solve(case.instance, rule)
        ms = 1000 * (perf_counter() - start)
        lines.append(
            json.dumps(
                dict(
                    name=case.name,
                    panel=case.panel,
                    rule=stamp,
                    job=job.name,
                    ms=ms,
                    routes=solution.routes,
                    distance=solution.objective,
                ),
                allow_nan=False,
            )
        )
    write(path, "\n".join(lines) + "\n")
