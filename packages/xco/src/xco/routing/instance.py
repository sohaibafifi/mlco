"""Validated routing inputs. Node zero is the origin or depot."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial import ConvexHull, QhullError


class TSPInstance(NamedTuple):
    xy: np.ndarray
    D: np.ndarray
    hull: np.ndarray


class CVRPInstance(NamedTuple):
    xy: np.ndarray
    D: np.ndarray
    demand: np.ndarray
    Q: float


class TimeWindowInstance(NamedTuple):
    xy: np.ndarray
    D: np.ndarray
    demand: np.ndarray
    Q: float
    ready: np.ndarray
    due: np.ndarray
    service: np.ndarray


Instance = TSPInstance | CVRPInstance | TimeWindowInstance


def _hull_flags(xy: np.ndarray) -> np.ndarray:
    """Include duplicate extreme points. Collinear sets have at most two vertices."""
    points, inverse = np.unique(xy, axis=0, return_inverse=True)
    flags = np.ones(len(points), dtype=bool)
    if len(points) > 2:
        try:
            vertices = ConvexHull(points).vertices
        except QhullError:
            vertices = [0, len(points) - 1]
        flags[:] = False
        flags[vertices] = True
    return flags[inverse.reshape(-1)]


def _array(value: Any, name: str, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return array


def _distances(xy: np.ndarray, convention: str, matrix: Any) -> np.ndarray:
    if convention == "explicit":
        costs = _array(matrix, "cost_matrix", (len(xy), len(xy)))
        if np.any(costs < 0) or np.any(np.diag(costs)) or not np.array_equal(costs, costs.T):
            raise ValueError("XCO requires nonnegative symmetric distances and a zero diagonal")
        return costs
    if matrix is not None or convention not in ("euclidean", "euc_2d"):
        raise ValueError("Use euclidean, euc_2d or explicit with a cost_matrix")
    distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    if not np.isfinite(distances).all():
        raise ValueError("Distances must be finite")
    return np.floor(distances + 0.5) if convention == "euc_2d" else distances


def make_instance(
    problem: str,
    coords,
    *,
    demand=None,
    capacity=None,
    time_windows=None,
    service_time=None,
    distance_convention: str = "euclidean",
    cost_matrix=None,
) -> Instance:
    """Use common, depot-first coordinates, demands and time arrays for all constructors."""
    xy = np.asarray(coords, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        raise ValueError("coords must contain at least two finite pairs")
    distances = _distances(xy, distance_convention, cost_matrix)
    if problem not in ("tsp", "cvrp", "cvrptw"):
        raise ValueError("Expected problem tsp, cvrp or cvrptw")
    if problem != "cvrptw" and (time_windows is not None or service_time is not None):
        raise ValueError("Time windows and service times require cvrptw")
    if problem == "tsp":
        if demand is not None or capacity is not None:
            raise ValueError("TSP has no demand or capacity")
        return TSPInstance(xy, distances, _hull_flags(xy))

    if (
        isinstance(capacity, bool)
        or not isinstance(capacity, Real)
        or not math.isfinite(float(capacity))
        or capacity <= 0
    ):
        raise ValueError("Vehicle capacity must be positive and finite")
    loads = _array(demand, "demand", (len(xy),))
    if loads[0] != 0 or np.any(loads < 0):
        raise ValueError("Demand must be nonnegative and zero at the depot")
    if np.any(loads > capacity):
        raise ValueError("A customer demand exceeds vehicle capacity")
    if problem == "cvrp":
        return CVRPInstance(xy, distances, loads, float(capacity))

    windows = _array(time_windows, "time_windows", (len(xy), 2))
    service = (
        np.zeros(len(xy))
        if service_time is None
        else _array(service_time, "service_time", (len(xy),))
    )
    ready, due = windows.T
    if np.any(ready < 0) or np.any(due < ready) or np.any(service < 0):
        raise ValueError("Invalid service times or time windows")
    return TimeWindowInstance(xy, distances, loads, float(capacity), ready, due, service)


def load_instance(source: str | Path | Mapping[str, Any]) -> Instance:
    """Read a JSON file or a mapping and validate it before construction."""
    data = json.loads(Path(source).read_bytes()) if isinstance(source, (str, Path)) else source
    if not isinstance(data, Mapping):
        raise ValueError("Expected a JSON object describing a routing instance")
    try:
        return make_instance(**data)
    except TypeError as exc:
        raise ValueError(f"Invalid routing instance: {exc}") from exc
