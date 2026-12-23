"""Task adapters for the common model-tree trainer. No optimizer decisions here."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

import numpy as np
from scipy.spatial import ConvexHull

from . import vrptw_data
from .insertion import _FIXED_OPENING, _SCALES
from .routing import CVRPInstance, TSPInsertion, TSPInstance
from .routing.time_insertion import IMPACT
from .vrptw import _OPENING, _SLOPES, COLUMNS

# Per-unit perturbation scales, in the order expected by each C++ kernel.
_TSP = (0.7, 0.3, 0.25, 0.55, 0.7, 0.7, 0.5, 0.25, 0.7, 1.0, 0.7, 1.0, 1.6)


def _uniform(key: list[int], count: int, n: int):
    rng = np.random.default_rng(key)
    xy = rng.random((count, n, 2))
    distances = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
    return xy, distances, rng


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

    @property
    def context(self) -> str:
        return "progress" if self.construction == "tsp" else "new_route"

    def sample(self, key: list[int], count: int):
        """Native arrays for one training batch. No benchmark inputs or expert labels."""
        if self.construction == "cvrptw_empty":
            return vrptw_data.sample("solomon", key, count)
        if self.construction == "cvrp_empty":
            return _capacitated(key, count)[1:]
        xy, d, _ = _uniform(key, count, 50)
        # Continuous uniform training points are in general position almost surely.
        hull = np.zeros((count, 50))
        for i, points in enumerate(xy):
            hull[i, ConvexHull(points).vertices] = 1
        return d, xy, hull

    def probes(self, key: list[int], count: int):
        """Same distributions, as Python instances for observing proposed moves."""
        if self.construction == "cvrptw_empty":
            return vrptw_data.solomon_instances(key, count)
        if self.construction == "tsp":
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
        self.scored = 0

    def _expand(self, trees: np.ndarray) -> np.ndarray:
        """Ablated concepts cannot score or branch. Restore only the kernel's column layout."""
        if len(self.columns) == len(self.task.names):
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
        batch = self.task.sample(key, count)
        args = (*batch, self._expand(trees), self.workers)
        if self.task.construction == "cvrptw_empty":
            distances, routes, _ = self.native.evaluate_tw(*args, False)
            fleets = routes[:, :, -1]
        else:
            decode = (
                self.native.evaluate_tsp
                if self.task.construction == "tsp"
                else self.native.evaluate
            )
            distances, _ = decode(*args)
            fleets = np.zeros_like(distances)
        self.scored += distances.size
        return np.stack((fleets, distances), axis=-1)
