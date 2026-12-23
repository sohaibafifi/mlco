"""Measure interpretability on learned decisions, separately from timed inference."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import xco

from .panels import Case
from .report import _csv, _estimates, predictions
from .study import Job, digest, write


def _profile(root: Path, job: Job, cases: list[Case], rule: xco.Rule):
    """Replay once per checkpoint. A changed prediction invalidates the entire cache."""
    path = root / "profiles" / (job.name + ".json")
    stamp = digest(root / "predictions" / (job.name + ".jsonl"))
    saved = json.loads(path.read_text()) if path.exists() else {}
    cached = saved.get("predictions_sha256") == stamp
    records = saved["counts"] if cached else []
    if cached and len(records) != len(cases):
        raise ValueError(f"Incomplete interpretability cache: {path}")
    for i, (case, routes, score) in enumerate(predictions(root, job, cases)):
        if cached:
            counts = xco.DecisionCounts(**records[i])
        else:
            profile = xco.interpret(case.instance, rule, stable_ranks=job.backend == "native")
            if profile.solution.routes != routes:
                raise ValueError(f"Interpretation changed the route for {job.name} / {case.name}")
            counts = profile.counts
            records.append(asdict(counts))
        yield case, score["valid"], counts
    if not cached:
        path.parent.mkdir(exist_ok=True)
        write(path, json.dumps(dict(predictions_sha256=stamp, counts=records), allow_nan=False))


def _table(estimates: list[dict]) -> str:
    columns = {
        "valid": "Valid",
        "cases": "Cases",
        "active_concepts": "Active",
        "concepts": "Width",
        "concept_sparsity_pct": "Unused %",
        "slope_sparsity_pct": "Zero slopes %",
        "leaves": "Leaves",
        "max_depth": "Max depth",
        "mean_winner_depth": "Winner depth",
        "msx_pct": "MSX %",
        "mean_msx_size": "MSX terms",
        "mean_msx_concepts": "MSX concepts",
    }
    rows = defaultdict(dict)
    for item in estimates:
        rows[item["panel"], item["method"], item["runs"]][item["metric"]] = item["mean"]
    header = ["Panel", "Method", "Seeds", *columns.values()]
    lines = [
        "# Interpretability of learned rules",
        "",
        "Means across seeds. All constructions are included, even on fleet violations. "
        "Valid counts fleet-compliant cases. Depth counts split tests (linear = 0). "
        "MSX terms include the intercept; MSX concepts exclude it. Both averages "
        "condition on trade-offs. A dash means no estimate across all seeds.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + " --- |" * len(header),
    ]
    for (panel, method, runs), row in rows.items():
        values = [
            "—" if row[k] is None else f"{row[k]:.2f}".rstrip("0").rstrip(".") for k in columns
        ]
        lines.append("| " + " | ".join([panel, method, str(runs), *values]) + " |")
    return "\n".join(lines) + "\n"


def interpret_study(root: Path, jobs: list[Job], cases: list[Case]) -> None:
    """Pool counts within a seed and panel, then give every seed equal weight."""
    if not cases or len({(c.panel, c.name) for c in cases}) != len(cases):
        raise ValueError("Expected a nonempty panel with distinct case IDs")
    detail = []
    seeds = []
    usage = []
    for job in jobs:
        if job.seed is None:
            continue  # Heuristics have no XCO coefficients or logit explanations.
        rule = xco.load_rule(root / "rules" / (job.name + ".json"))
        structure = asdict(xco.model_complexity(rule))
        key = dict(method=job.method, seed=job.seed)
        pooled = defaultdict(xco.DecisionCounts)
        totals = defaultdict(int)
        valid = defaultdict(int)
        print("  Profiling", job.name, flush=True)
        for case, ok, counts in _profile(root, job, cases, rule):
            pooled[case.panel].add(counts)
            totals[case.panel] += 1
            valid[case.panel] += int(ok)
            detail.append(
                dict(panel=case.panel, **key, name=case.name, valid=ok, **counts.summary())
            )
        for panel, counts in pooled.items():
            seeds.append(
                dict(
                    panel=panel,
                    **key,
                    cases=totals[panel],
                    valid=valid[panel],
                    **structure,
                    **counts.summary(),
                )
            )
            for name in rule.names:
                plus = counts.supporting.get(name, 0)
                minus = counts.opposing.get(name, 0)
                n = counts.kinds.get("msx", 0)
                usage.append(
                    dict(
                        panel=panel,
                        **key,
                        concept=name,
                        supporting=plus,
                        opposing=minus,
                        msx=n,
                        appearance_pct=100 * (plus + minus) / n if n else None,
                    )
                )
    if not seeds:
        raise ValueError("No learned rules to interpret")
    metrics = tuple(k for k in seeds[0] if k not in {"panel", "method", "seed"})
    estimates = _estimates(seeds, metrics)
    _csv(root / "interpretability_cases.csv", detail)
    _csv(root / "interpretability_by_seed.csv", seeds)
    _csv(root / "interpretability.csv", estimates)
    _csv(root / "concept_usage.csv", usage)
    write(root / "interpretability.md", _table(estimates))
    print(f"  Profiled {len(detail)} learned solutions; see interpretability.md.")
