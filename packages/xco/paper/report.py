"""Replay every route; compare methods within case, then across training seeds."""

from __future__ import annotations

import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from xco import validate_routes
from xco.routing import TimeWindowInstance

from .panels import Case
from .study import Job, check_model, write


def _csv(path: Path, rows: list[dict]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write(path, buffer.getvalue())


def score(case: Case, row: dict) -> dict:
    distance = validate_routes(case.instance, row["routes"])
    if not math.isclose(distance, row["distance"], rel_tol=1e-12, abs_tol=1e-10):
        raise ValueError(f"Objective mismatch on {case.name}")
    vehicles = len(row["routes"])
    windows = isinstance(case.instance, TimeWindowInstance)
    same_fleet = case.vehicles is None or vehicles == case.vehicles
    valid = (case.limit is None or vehicles <= case.limit) and (windows or same_fleet)
    gap = None
    if valid and same_fleet and case.reference is not None:
        gap = 100 * (distance / case.reference - 1)
    return dict(
        name=case.name,
        valid=valid,
        vehicles=vehicles,
        distance=distance,
        fleet_limit=case.limit,
        reference_vehicles=case.vehicles,
        reference_distance=case.reference,
        gap_pct=gap,
        ms=row["ms"],
    )


def _mean(values):
    present = [x for x in values if x is not None]
    return mean(present) if present else None


def _seed_summary(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["valid"]]
    return dict(
        cases=len(rows),
        valid=len(valid),
        gap_cases=sum(r["gap_pct"] is not None for r in rows),
        total_vehicles=sum(r["vehicles"] for r in valid) if len(valid) == len(rows) else None,
        mean_vehicles=_mean(r["vehicles"] for r in valid),
        mean_distance=_mean(r["distance"] for r in valid),
        mean_gap_pct=_mean(r["gap_pct"] for r in valid),
        mean_ms=mean(r["ms"] for r in rows),
    )


def paired(full: list[dict], control: list[dict], windows: bool) -> dict:
    """Use exactly the same cases; distance contrasts require common feasibility."""
    common = []
    for a, b in zip(full, control, strict=True):
        if a["name"] != b["name"]:
            raise ValueError("Mismatched paired cases")
        if a["valid"] and b["valid"]:
            common.append((a, b))
    equal = [(a, b) for a, b in common if not windows or a["vehicles"] == b["vehicles"]]
    return dict(
        common_valid=len(common),
        distance_pairs=len(equal),
        compliance_delta_pp=100
        * mean(a["valid"] - b["valid"] for a, b in zip(full, control, strict=True)),
        vehicles_delta=_mean(a["vehicles"] - b["vehicles"] for a, b in common) if windows else None,
        distance_delta_pct=_mean(100 * (a["distance"] / b["distance"] - 1) for a, b in equal),
    )


def _estimates(rows: list[dict], metrics: tuple[str, ...]) -> list[dict]:
    """Descriptive t intervals over seed means, conditional on the fixed test set."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["panel"], row["method"]].append(row)
    results = []
    for (panel, method), group in groups.items():
        for metric in metrics:
            values = [r[metric] for r in group if r[metric] is not None]
            n = len(values)
            # Never average a subset of seeds when the paired metric is undefined.
            avg = mean(values) if n == len(group) else None
            sd = stdev(values) if n > 1 and n == len(group) else None
            lo = hi = None
            if sd is not None and avg is not None:
                half = float(t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
                lo, hi = avg - half, avg + half
            results.append(
                dict(
                    panel=panel,
                    method=method,
                    metric=metric,
                    available=n,
                    runs=len(group),
                    mean=avg,
                    sd=sd,
                    lo95=lo,
                    hi95=hi,
                )
            )
    return results


def predictions(root: Path, job: Job, cases: list[Case]):
    """Verify the checkpoint, case order, solution and objective for each record."""
    stamp = check_model(job, root / "rules")
    path = root / "predictions" / (job.name + ".jsonl")
    with path.open() as stream:
        for line, case in zip(stream, cases, strict=True):
            record = json.loads(line)
            if record.get("backend") != job.backend:
                raise ValueError(f"Wrong inference backend in {path}")
            if (record["panel"], record["name"], record["rule"], record["job"]) != (
                case.panel,
                case.name,
                stamp,
                job.name,
            ):
                raise ValueError(f"Wrong case or checkpoint in {path} at {case.name}")
            yield case, record["routes"], score(case, record)


def report(root: Path, jobs: list[Job], cases: list[Case]) -> None:
    if len({(c.panel, c.name) for c in cases}) != len(cases):
        raise ValueError("Duplicate case IDs")
    windows = isinstance(cases[0].instance, TimeWindowInstance)
    by_job = defaultdict(dict)
    detail = []
    per_seed = []
    for job in jobs:
        for case, _, row in predictions(root, job, cases):
            by_job[case.panel].setdefault((job.method, job.seed), []).append(row)
            detail.append(dict(panel=case.panel, method=job.method, seed=job.seed, **row))
    contrasts = []
    for panel, runs in by_job.items():
        for (method, seed), rows in runs.items():
            per_seed.append(dict(panel=panel, method=method, seed=seed, **_seed_summary(rows)))
            if not method.endswith(".full"):
                continue
            for (other, s), control in runs.items():
                # Each full model vs its own controls, plus one cross-optimizer contrast.
                same_family = other.split(".")[0] == method.split(".")[0]
                cross = method == "paired-dfo.full" and other == "cma-es.full"
                if s is None or (s == seed and (cross or (same_family and other != method))):
                    contrasts.append(
                        dict(
                            panel=panel,
                            method=f"{method}_vs_{other}",
                            seed=seed,
                            **paired(rows, control, windows),
                        )
                    )
    _csv(root / "cases.csv", detail)
    _csv(root / "by_seed.csv", per_seed)
    _csv(
        root / "summary.csv",
        _estimates(
            per_seed,
            (
                "cases",
                "valid",
                "total_vehicles",
                "mean_vehicles",
                "mean_distance",
                "gap_cases",
                "mean_gap_pct",
                "mean_ms",
            ),
        ),
    )
    _csv(root / "paired_by_seed.csv", contrasts)
    _csv(
        root / "comparisons.csv",
        _estimates(
            contrasts,
            (
                "common_valid",
                "distance_pairs",
                "compliance_delta_pp",
                "vehicles_delta",
                "distance_delta_pct",
            ),
        ),
    )
    print(f"  Verified {len(detail)} solutions; see summary.csv and comparisons.csv.")
