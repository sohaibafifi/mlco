"""Large CVRP50 distance check, independent of the smaller interpretability panels."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path

import numpy as np

import xco
from xco import native as inference
from xco.insertion import _pack
from xco.tree_data import TASKS

from .controls import savings
from .report import _csv
from .study import Job, check_model, digest, write

# The first stream regenerates the historical cases. Freeze the other before any fits.
STREAMS = {"replication": 15207050, "holdout": 261223505}
SMOKE_STREAMS = {"replication": 82231001, "holdout": 82231002}
CONTROLS = ("cw", "generalized")


def plan(smoke: bool) -> dict:
    return dict(streams=SMOKE_STREAMS if smoke else STREAMS, count=2 if smoke else 10000)


def _panel(seed: int, n: int, rules: list[xco.Rule], workers: int, *, backend: str = "python"):
    """One native pass per rule and instance. Recheck every route with the Python validator."""
    native = import_module("_xco_native")
    generator = xco.CVRP(50, 40)
    rng = np.random.default_rng(seed)
    trees = np.stack([_pack(rule) for rule in rules])
    costs = np.empty((len(rules) + 2, n))
    routes = np.zeros((*costs.shape, 102), dtype=np.uint8)
    for start in range(0, n, 250):
        cases = [generator.sample(rng) for _ in range(min(n - start, 250))]
        distance = np.stack([c.D for c in cases])
        demand = np.stack([c.demand for c in cases])
        objective, encoded = native.evaluate(distance, demand, 40, trees, workers)
        for j, case in enumerate(cases):
            col = start + j
            instance = inference.prepare(case) if backend == "native" else None
            for i, method in enumerate(CONTROLS):
                if instance is not None:
                    solution = instance.baseline(method).routes
                else:
                    solution = savings(case, generalized=method == "generalized")
                flat = [node for tour in solution for node in [*tour, 0]]
                routes[i, col, : len(flat)] = flat
                costs[i, col] = xco.validate_routes(case, solution)
            for i, row in enumerate(encoded[:, j], 2):
                solution = []
                tour = []
                for node in row.tolist():
                    if node:
                        tour.append(node)
                    elif tour:
                        solution.append(tour)
                        tour = []
                if tour:
                    raise ValueError("Missing depot return")
                costs[i, col] = xco.validate_routes(case, solution)
                routes[i, col] = row
        np.testing.assert_allclose(
            costs[2:, start : start + len(cases)], objective, atol=1e-10, rtol=0
        )
    return costs, routes


def _interval(diff: np.ndarray) -> tuple[float | None, float | None]:
    """Crossed bootstrap: resample seeds and case IDs independently, keep methods paired."""
    seeds, cases = diff.shape
    if seeds < 2:
        return None, None
    rng = np.random.default_rng(907331)
    draws = []
    for _ in range(2000):
        rows = rng.integers(seeds, size=seeds)
        cols = rng.integers(cases, size=cases)
        draws.append(diff[rows].mean(axis=0)[cols].mean())
    lo, hi = np.quantile(draws, (0.025, 0.975))
    return float(lo), float(hi)


def confirm(root: Path, jobs: list[Job], smoke: bool, workers: int) -> None:
    main = [job for job in jobs if job.method.endswith(".full")]
    names = [*CONTROLS, *(job.name for job in main)]
    stamps = [check_model(job, root / "rules") for job in main]
    rules = [xco.load_rule(root / "rules" / f"{job.name}.json") for job in main]
    if any(rule.names != list(TASKS["cvrp"].names) or len(rule.leaves) != 7 for rule in rules):
        raise ValueError("Expected the full seven-leaf CVRP50 rules")
    folder = root / "confirmation"
    folder.mkdir(exist_ok=True)
    results = []
    design = plan(smoke)
    count = design["count"]
    for panel, seed in design["streams"].items():
        path = folder / f"{panel}.npz"
        meta = path.with_suffix(".json")
        metadata = dict(seed=seed, count=count, names=names, rules=stamps, backend=main[0].backend)
        if meta.is_file():
            if json.loads(meta.read_text()) != dict(plan=metadata, sha256=digest(path)):
                raise ValueError(f"Changed confirmation data or models: {path}")
            with np.load(path) as saved:
                costs = saved["distance"]
        else:
            costs, routes = _panel(seed, count, rules, workers, backend=main[0].backend)
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez(stream, names=names, distance=costs, routes=routes)
            path.with_suffix(".tmp").replace(path)
            write(meta, json.dumps(dict(plan=metadata, sha256=digest(path)), indent=2) + "\n")
        for method in dict.fromkeys(j.method for j in main):
            learned = costs[[i for i, j in enumerate(main, 2) if j.method == method]]
            for i, control in enumerate(CONTROLS):
                diff = learned - costs[i]
                lo, hi = _interval(diff)
                results.append(
                    dict(
                        panel=panel,
                        cases=count,
                        method=method,
                        runs=len(learned),
                        control=control,
                        distance=learned.mean(),
                        baseline=costs[i].mean(),
                        delta=diff.mean(),
                        lo95=lo,
                        hi95=hi,
                        delta_pct=100 * diff.mean() / costs[i].mean(),
                        seeds_better=int((diff.mean(axis=1) < 0).sum()),
                    )
                )
        print(f"  {panel}: {count} CVRP50 cases, {costs.size} validated constructions", flush=True)
    _csv(folder / "comparisons.csv", results)
