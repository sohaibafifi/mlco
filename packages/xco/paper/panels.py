"""Frozen external test panels and disjoint, reproducible synthetic cases."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

from xco import CVRP, CVRPTW, TSPInsertion, make_instance
from xco.routing import Instance

REFERENCES = Path(__file__).with_name("references.csv")
TW_ARCHIVES = {
    "solomon": (
        "https://www.sintef.no/globalassets/project/top/vrptw/solomon/solomon-100.zip",
        "8a0a72cbe6b7f8f9988ace4ebde0378ec34943acaaac47f2c408915e41887747",
        100,
    ),
    "homberger": (
        "https://www.sintef.no/globalassets/project/top/vrptw/homberger/200/homberger_200_customer_instances.zip",
        "79092cc627135f370a6381b0c64afc8403e4d4ff74afa8808d28d208ac784571",
        200,
    ),
}
PANELS = {
    "tsp": ("tsplib",),
    "cvrp": ("cvrplib-a", "cvrplib-b", "cvrplib-x"),
    "vrptw": ("solomon", "homberger"),
}


@dataclass(frozen=True)
class Case:
    panel: str
    name: str
    instance: Instance
    reference: float | None = None
    vehicles: int | None = None  # fixed fleet for A/B, reference for time windows
    limit: int | None = None  # maximum available vehicles in a VRPTW instance


def _get(cache: Path, filename: str, url: str, digest: str, offline: bool) -> bytes:
    path = cache / filename
    cached = path.is_file()
    if cached:
        data = path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"Missing {filename}. Run the fetch stage online first.")
    else:
        for attempt in range(3):
            try:
                request = Request(
                    url, headers={"User-Agent": "XCO-research/0.2 (benchmark replication)"}
                )
                with urlopen(request, timeout=30) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {path} ({url})")
    if not cached:
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def _numbered(lines: list[str], count: int, columns: int, first_id: int) -> np.ndarray:
    table = np.loadtxt(lines[:count], usecols=range(columns), ndmin=2)
    if not np.array_equal(table[:, 0], np.arange(first_id, first_id + count)):
        raise ValueError("Missing or unordered benchmark node IDs")
    return table[:, 1:]


def _euclidean(data: bytes, problem: str) -> Instance:
    """Only the pinned TSPLIB/CVRPLIB subset, with rounded EUC_2D edge weights."""
    lines = [s.strip() for s in data.decode("latin1").splitlines() if s.strip()]
    start = lines.index("NODE_COORD_SECTION")
    header = {k.strip(): v.strip() for k, _, v in (s.partition(":") for s in lines[:start])}
    if header["EDGE_WEIGHT_TYPE"] != "EUC_2D" or header["TYPE"] != problem.upper():
        raise ValueError("Expected EUC_2D and matching problem type")
    n = int(header["DIMENSION"])
    coords = _numbered(lines[start + 1 :], n, 3, 1)
    if problem == "tsp":
        return make_instance("tsp", coords, distance_convention="euc_2d")
    if lines[lines.index("DEPOT_SECTION") + 1 :][:2] != ["1", "-1"]:
        raise ValueError("Expected a single depot at node 1")
    demand = _numbered(lines[lines.index("DEMAND_SECTION") + 1 :], n, 2, 1)[:, 0]
    return make_instance(
        "cvrp",
        coords,
        demand=demand,
        capacity=float(header["CAPACITY"]),
        distance_convention="euc_2d",
    )


def _windows(data: bytes, size: int) -> tuple[Instance, int]:
    rows = data.decode("latin1").splitlines()
    limit, capacity = map(int, rows[4].split())
    values = _numbered(rows[9:], size + 1, 7, 0)
    instance = make_instance(
        "cvrptw",
        values[:, :2],
        demand=values[:, 2],
        capacity=capacity,
        time_windows=values[:, 3:5],
        service_time=values[:, 5],
    )
    return instance, limit


def literature(problem: str, cache: Path, *, smoke: bool, offline: bool) -> list[Case]:
    with REFERENCES.open() as stream:
        references = list(csv.DictReader(stream))
    cases = []
    for panel in PANELS[problem]:
        refs = [row for row in references if row["panel"] == panel]
        if panel in TW_ARCHIVES:
            url, digest, size = TW_ARCHIVES[panel]
            raw = _get(cache, panel + ".zip", url, digest, offline)
            with ZipFile(io.BytesIO(raw)) as z:
                sources = {
                    Path(p).stem.upper(): z.read(p)
                    for p in z.namelist()
                    if p.lower().endswith(".txt")
                }
            if set(sources) != {r["name"] for r in refs}:
                raise ValueError(f"{panel}: archive does not match the reference table")
        for row in refs[:1] if smoke else refs:
            name = row["name"]
            limit = None
            if panel == "tsplib":
                file = name + ".tsp.gz"
                url = "https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/" + file
                inst = _euclidean(
                    gzip.decompress(_get(cache, file, url, row["sha256"], offline)), problem
                )
            elif panel.startswith("cvrplib"):
                url = (
                    "https://galgos.inf.puc-rio.br/cvrplib/en/download/instance/" + row["source_id"]
                )
                inst = _euclidean(_get(cache, name + ".vrp", url, row["sha256"], offline), problem)
            else:
                inst, limit = _windows(sources[name], size)
            vehicles = int(row["vehicles"]) if row["vehicles"] else None
            cases.append(Case(panel, name, inst, float(row["distance"]), vehicles, limit))
    return cases


def synthetic(problem: str, count: int) -> list[Case]:
    """A separate RNG stream per task and size, shared by every method and training seed."""
    constructor = {"tsp": TSPInsertion, "cvrp": CVRP, "vrptw": CVRPTW}[problem]
    cases = []
    for n in (50,) if problem == "cvrp" else (20, 50):
        generator = constructor(n)
        rng = np.random.default_rng([931704, list(PANELS).index(problem), n])
        for index in range(count):
            cases.append(Case(f"synthetic-{n}", f"{problem}{n}-{index:05d}", generator.sample(rng)))
    return cases
