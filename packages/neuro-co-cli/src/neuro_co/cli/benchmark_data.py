"""Read a deterministic, named routing corpus and optional best-known costs."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from neuro_co.problems import RoutingInstance, load_instance, validate_routes

_EXTENSIONS = {".json", ".npz", ".tsp", ".vrp"}
_SCALARS = {"problem", "name", "schema", "distance_convention", "capacity"}


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Case identity is relative to the corpus, independent of the model and seed."""

    name: str
    instance: RoutingInstance
    bks: float | None
    sha256: str


def _positive(value: Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= sys.float_info.max
    ):
        raise ValueError(f"{label} must be a finite positive number")
    return float(value)


def _references(path: Path) -> dict[str, float]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, float]:
        result: dict[str, float] = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"Duplicate BKS for {name}")
            result[name] = _positive(value, f"BKS for {name}")
        return result

    data = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("BKS must be a JSON object mapping case names to costs")
    return data


def _solution_cost(path: Path, instance: RoutingInstance) -> float:
    """Read CVRPLIB Cost, replaying any routes in customer index order."""
    routes: list[list[int]] = []
    cost = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        route = re.fullmatch(r"Route\s+#?\d+\s*:\s*(.*)", line, re.I)
        if route:
            routes.append([int(token) for token in route[1].split()])
            continue
        match = re.fullmatch(r"Cost(?:\s*:\s*|\s+)(\S+)", line, re.I)
        if not match or cost is not None:
            raise ValueError(f"Invalid CVRPLIB solution line in {path.name}: {line}")
        cost = _positive(float(match[1]), f"Cost in {path.name}")
    if cost is None:
        raise ValueError(f"Missing Cost in {path.name}")
    if routes:
        report = validate_routes(instance, routes)
        if report.objective is None or not math.isclose(cost, report.objective):
            raise ValueError(f"Infeasible routes or incorrect Cost in {path.name}")
    return cost


def _npz_rows(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Accept solve's single-instance arrays and a leading batch dimension."""
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("Expected an NPZ archive")
        with archive:
            arrays = {key: archive[key] for key in archive.files}
            if len(arrays) != len(archive.files):
                raise ValueError("Repeated NPZ field")
    except (ValueError, EOFError, BadZipFile) as exc:
        raise ValueError(f"Invalid or object-bearing NPZ: {exc}") from exc
    coords = arrays.get("coords")
    if coords is None or coords.ndim not in {2, 3}:
        raise ValueError("Expected coords shaped (N, 2) or (B, N, 2)")
    batched = coords.ndim == 3
    count = len(coords) if batched else 1
    if not count:
        raise ValueError("Empty NPZ batch")
    shared: dict[str, Any] = {}
    per_case: dict[str, np.ndarray] = {}
    for key, values in arrays.items():
        if key in _SCALARS and values.ndim == 0:
            shared[key] = values.item()
        elif key in _SCALARS and (not batched or values.shape != (count,)):
            raise ValueError(f"{key} must be scalar or one value per batch row")
        elif not batched or (key == "node_ids" and values.ndim == 1):
            shared[key] = values
        elif values.ndim == 0 or len(values) != count:
            raise ValueError(f"{key} must have leading batch dimension {count}")
        else:
            per_case[key] = values
    for i in range(count):
        row = {
            key: values[i].item() if key in _SCALARS else values[i]
            for key, values in per_case.items()
        }
        yield f"#{i}" if batched else "", {**shared, **row}


def _instances(
    path: Path, problem: str | None, capacity: float | None
) -> Iterator[tuple[str, RoutingInstance]]:
    if path.suffix.lower() == ".npz":
        rows = _npz_rows(path)
    elif path.suffix.lower() == ".json" and capacity is not None:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("A routing instance JSON must be an object")
        rows = iter([("", data)])
    else:
        yield "", load_instance(path, problem=problem)
        return
    for suffix, data in rows:
        if capacity is not None:
            data.setdefault("capacity", capacity)
        if "capacity" not in data and "demand" in data:
            raise ValueError("Missing vehicle capacity, provide --capacity")
        yield suffix, RoutingInstance.from_mapping(data, path=path, problem=problem)


def load_cases(
    path: Path,
    *,
    problem: str | None = None,
    capacity: float | None = None,
    bks: Path | None = None,
) -> list[BenchmarkCase]:
    """Read a file or directory recursively. NPZ batch rows use a zero-based #index."""
    if capacity is not None:
        capacity = _positive(capacity, "--capacity")
    references = _references(bks) if bks is not None else {}
    if path.is_dir():
        root = path
        files = sorted(
            entry
            for entry in path.rglob("*")
            if entry.suffix.lower() in _EXTENSIONS
            and entry.is_file()
            and (bks is None or entry.resolve() != bks.resolve())
        )
    else:
        root, files = path.parent, [path]

    cases: list[BenchmarkCase] = []
    for file in files:
        name = file.relative_to(root).as_posix()
        try:
            for suffix, instance in _instances(file, problem, capacity):
                if capacity is not None and instance.capacity != capacity:
                    raise ValueError("--capacity differs from the instance capacity")
                key = name + suffix
                reference = references.pop(key, None)
                solution = file.with_suffix(".sol")
                if file.suffix.lower() == ".vrp" and solution.is_file():
                    cost = _solution_cost(solution, instance)
                    if reference is not None and reference != cost:
                        raise ValueError(f"BKS conflicts with {solution.name}")
                    reference = cost
                cases.append(BenchmarkCase(key, instance, reference, instance.fingerprint()))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    if not cases:
        raise ValueError(f"No routing instances in {path}")
    if references:
        raise ValueError(f"Unknown BKS case names: {', '.join(sorted(references))}")
    return cases
