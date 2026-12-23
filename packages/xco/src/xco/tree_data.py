"""Task adapters for the common model-tree trainer. No optimizer decisions here."""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib import import_module

import numpy as np
from scipy.spatial import ConvexHull

from . import vrptw_data
from .insertion import _BASE, _FIXED_OPENING, _SCALES
from .routing import CVRPEmpty, CVRPInstance, TSPImpact, TSPInsertion, TSPInstance
from .routing.time_insertion import IMPACT
from .vrptw import _OPENING, _SLOPES, COLUMNS

# Per-unit perturbation scales, in the order expected by each C++ kernel.
_TSP = (0.7, 0.3, 0.25, 0.55, 0.7, 0.7, 0.5, 0.25, 0.7, 1.0, 0.7, 1.0, 1.6)


def _uniform(key: list[int], count: int, n: int):
    rng = np.random.default_rng(key)
    xy = rng.random((count, n, 2))
    distances = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
    return xy, distances, rng


def _mixed_tsp(key: list[int], count: int) -> np.ndarray:
    """Interleave uniform, clustered and near-collinear 50-city training cases."""
    rng = np.random.default_rng(key)
    xy = rng.random((count, 50, 2))
    # Keep every third uniform instance identical to the impact-only experiment.
    clusters = xy[1::3]
    m = len(clusters)
    centers = rng.random((m, 5, 2))
    group = rng.integers(5, size=(m, 50))
    radius = np.exp(rng.uniform(np.log(0.01), np.log(0.08), size=(m, 1, 1)))
    clusters[:] = centers[np.arange(m)[:, None], group] + radius * rng.normal(size=clusters.shape)
    # Points on five parallel lines with small, continuous transverse jitter.
    transverse = xy[2::3, :, 0]
    jitter = rng.uniform(0.0005, 0.01, size=(len(transverse), 1))
    transverse[:] = rng.integers(5, size=transverse.shape) / 4 + jitter * rng.normal(
        size=transverse.shape
    )
    return xy


def _capacitated(key: list[int], count: int):
    xy, d, rng = _uniform(key, count, 51)
    demand = rng.integers(1, 10, (count, 51)).astype(float)
    demand[:, 0] = 0
    return xy, d, demand, 40


@dataclass(frozen=True)
class Task:
    construction: str
    names: tuple[str, ...]
    scales: tuple[float, ...]  # slopes, then intercept
    ablation: str
    omit: tuple[str, ...]
    opening_constants: frozenset[str] = frozenset()
    mixed_tsp: bool = False

    @property
    def context(self) -> str:
        return "progress" if self.construction in ("tsp", "tsp_impact") else "new_route"

    @property
    def base_names(self) -> list[str]:
        """Delay the partner, impact or regret features until after parent training."""
        if self.construction == "cvrp_empty":
            return list(_BASE)
        return [n for n in self.names if n not in self.omit]

    def scales_for(self, names: list[str], groups: np.ndarray, *, linear: bool) -> np.ndarray:
        scale = np.array(self.scales)[[self.names.index(n) for n in names] + [-1]]
        scales = np.tile(scale, (len(groups), 1))
        if linear:
            if "new_route" in names:
                scales[0, names.index("new_route")] = 1.0
            scales[0, -1] = 0
        else:
            scales[groups == 1] *= [float(n not in self.opening_constants) for n in names] + [1.0]
        return scales

    def screening(self, key: list[int], probes: int, rounds: tuple[int, ...]):
        """Fresh discovery streams. CVRP originally drew coordinates, then demands per case."""
        if self.construction != "cvrp_empty":
            return self.probes([*key, 0], probes), [
                self.sample([*key, phase], count) for phase, count in enumerate(rounds, 1)
            ]
        rng = np.random.default_rng(key)
        problem = CVRPEmpty(50, 40)
        cases = [problem.sample(rng) for _ in range(probes)]
        batches = []
        for count in rounds:
            batch = [problem.sample(rng) for _ in range(count)]
            batches.append(
                (np.stack([c.D for c in batch]), np.stack([c.demand for c in batch]), 40)
            )
        return cases, batches

    def sample(self, key: list[int], count: int):
        """Native arrays for one training batch. No benchmark inputs or expert labels."""
        if self.construction == "cvrptw_empty":
            return vrptw_data.sample("solomon", key, count)
        if self.construction == "cvrp_empty":
            return _capacitated(key, count)[1:]
        if self.mixed_tsp:
            xy = _mixed_tsp(key, count)
            d = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
        else:
            xy, d, _ = _uniform(key, count, 50)
        # Continuous training points are in general position almost surely.
        hull = np.zeros((count, 50))
        for i, points in enumerate(xy):
            hull[i, ConvexHull(points).vertices] = 1
        return d, xy, hull

    def probes(self, key: list[int], count: int):
        """Same distributions, as Python instances for observing proposed moves."""
        if self.construction == "cvrptw_empty":
            return vrptw_data.solomon_instances(key, count)
        if self.construction in ("tsp", "tsp_impact"):
            d, xy, hull = self.sample(key, count)
            assert isinstance(hull, np.ndarray)
            return [TSPInstance(xy[i], d[i], hull[i]) for i in range(count)]
        xy, d, demand, q = _capacitated(key, count)
        return [CVRPInstance(xy[i], d[i], demand[i], q) for i in range(count)]


TASKS = {
    "tsp": Task("tsp", tuple(TSPInsertion.concept_names), _TSP, "no_regret", ("regret",)),
    "cvrp": Task(
        "cvrp_empty",
        tuple(_SCALES),
        (*_SCALES.values(), 1.6),
        "no_mutual",
        ("gs_mutual",),
        frozenset(_FIXED_OPENING),
    ),
    "vrptw": Task(
        "cvrptw_empty", tuple(COLUMNS), tuple(_SLOPES), "no_impact", IMPACT, frozenset(_OPENING)
    ),
}


# An opt-in TSP experiment. It does not change the three frozen paper tasks.
TSP_IMPACT = Task(
    "tsp_impact",
    tuple(TSPImpact.concept_names),
    (0.16, 0.12, 0.10, 0.55, 0.75, 0.25, 0.15, 0.12, 0.25, 0.7, 0.75, 0.15, 0.45, 0.6, 0.25),
    "no_impact",
    (),
)

TSP_EXPERIMENTS = {"impact": TSP_IMPACT, "impact_mixed": replace(TSP_IMPACT, mixed_tsp=True)}


class Evaluator:
    """Return (vehicles, distance) for each greedy construction; only VRPTW ranks fleets."""

    def __init__(self, task: Task, names: list[str], workers: int):
        try:
            self.native = import_module("_xco_native")
            if not hasattr(self.native, "evaluate_tsp"):
                raise ImportError("old extension")
        except ImportError as error:
            raise ImportError("Rebuild xco-native: pip install ./packages/xco/native") from error
        self.task = task
        self.workers = workers
        self.columns = np.array([task.names.index(name) for name in names])
        # The CVRP kernel has dedicated 15-, 20- and 21-column specializations.
        self.compact = task.construction == "cvrp_empty" and names in (
            task.base_names,
            [n for n in task.names if n not in task.omit],
        )
        self.scored = 0

    def _expand(self, trees: np.ndarray) -> np.ndarray:
        """Ablated concepts cannot score or branch. Restore only the kernel's column layout."""
        if self.compact or len(self.columns) == len(self.task.names):
            return trees
        padded = np.zeros((*trees.shape[:-1], len(self.task.names) + 2))
        padded[..., 0] = trees[..., 0]
        padded[..., self.columns + 1] = trees[..., 1:-1]
        padded[..., -1] = trees[..., -1]
        branch = trees[..., 0] >= 0
        nodes = trees[branch]
        padded[..., 0][branch] = self.columns[nodes[:, 0].astype(int)]
        padded[..., 1:4][branch] = nodes[:, 1:4]
        return padded

    def score(self, key: list[int], count: int, trees: np.ndarray) -> np.ndarray:
        return self.evaluate(self.task.sample(key, count), trees)

    def evaluate(self, batch: tuple, trees: np.ndarray) -> np.ndarray:
        args = (*batch, self._expand(trees), self.workers)
        if self.task.construction == "cvrptw_empty":
            distances, routes, _ = self.native.evaluate_tw(*args, False)
            fleets = routes[:, :, -1]
        else:
            decode = (
                self.native.evaluate_tsp
                if self.task.construction in ("tsp", "tsp_impact")
                else self.native.evaluate
            )
            distances, _ = decode(*args)
            fleets = np.zeros_like(distances)
        self.scored += distances.size
        return np.stack((fleets, distances), axis=-1)
