"""One human-readable result table and flat exports for the entire campaign."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from .report import _csv
from .study import Job, write


def _fmt(value: str) -> str:
    return f"{float(value):.3f}".rstrip("0").rstrip(".") if value else "—"


def tables(folder: Path, jobs: dict[str, list[Job]]) -> None:
    results = []
    contrasts = []
    training = []
    for problem, group in jobs.items():
        root = folder / problem
        for job in group:
            if job.seed is None:
                continue
            meta = json.loads((root / "rules" / f"{job.name}.meta.json").read_text())
            history = meta["history"]
            training.append(
                dict(
                    problem=problem,
                    method=job.method,
                    seed=job.seed,
                    seconds=meta["seconds"],
                    sha256=meta["sha256"],
                    leaves=history[-1]["leaves"],
                    fitting=sum(s["fitting"] for s in history),
                    screening=sum(s["screening"] for s in history),
                    total=history[-1]["scored"],
                )
            )
        scores = defaultdict(dict)
        for name in ("summary", "interpretability"):
            with (root / f"{name}.csv").open() as f:
                for r in csv.DictReader(f):
                    row = scores[r["panel"], r["method"], r["runs"]]
                    row[r["metric"]] = r["mean"]
        with (root / "comparisons.csv").open() as f:
            contrasts.extend(dict(problem=problem, **r) for r in csv.DictReader(f))
        for (panel, method, runs), row in scores.items():
            metrics = [
                "cases",
                "valid",
                "mean_distance",
                "total_vehicles",
                "gap_cases",
                "mean_gap_pct",
                "mean_ms",
                "leaves",
                "max_depth",
                "slope_sparsity_pct",
                "concept_sparsity_pct",
                "msx_pct",
                "mean_msx_concepts",
            ]
            if problem != "vrptw":
                row["total_vehicles"] = ""
            results.append(
                dict(
                    problem=problem,
                    panel=panel,
                    method=method,
                    runs=runs,
                    **{k: row.get(k, "") for k in metrics},
                )
            )
    _csv(folder / "results.csv", results)
    _csv(folder / "contrasts.csv", contrasts)
    _csv(folder / "training.csv", training)
    manifest = json.loads((folder / next(iter(jobs)) / "manifest.json").read_text())
    plan = manifest["plan"]
    lines = [
        f"# XCO · {plan['protocol']} · {plan['profile']}",
        "",
        f"{len(training)} fits. Revision `{manifest['commit']}`. All available training seeds have equal weight.",
        "",
        "Valid and gap counts are means per seed. Distance and gaps exclude fleet violations. "
        "A VRPTW total requires a fully feasible panel; compare distance only at equal fleet size. "
        "MSX counts named concepts on trade-offs; the structure columns include all constructions.",
        "",
        "## Main models and deterministic controls",
        "",
    ]
    for title, main in [("", True), ("## Retrained ablations", False)]:
        if title:
            lines.extend(["", title, ""])
        lines.extend(
            [
                "| Task | Panel | Method | Runs | Valid/cases | Distance | Fleet total | Gap cases | Gap % | Leaves | Depth | Zero slopes % | MSX concepts |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in results:
            if (r["method"].endswith(".full") or r["method"] in ("farthest", "regret")) != main:
                continue
            values = [
                r["problem"],
                r["panel"],
                r["method"],
                r["runs"],
                f"{_fmt(r['valid'])}/{_fmt(r['cases'])}",
            ]
            values.extend(
                _fmt(r[k])
                for k in (
                    "mean_distance",
                    "total_vehicles",
                    "gap_cases",
                    "mean_gap_pct",
                    "leaves",
                    "max_depth",
                    "slope_sparsity_pct",
                    "mean_msx_concepts",
                )
            )
            lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "See `contrasts.csv` for paired differences, denominators and 95% intervals. "
            "See `training.csv` for budgets and `results.csv` for runtimes, coverage and global sparsity.",
        ]
    )
    write(folder / "RESULTS.md", "\n".join(lines) + "\n")
