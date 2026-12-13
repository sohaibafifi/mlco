"""Exports and paired comparisons for routing benchmarks (cost minimization)."""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from html import escape
from itertools import combinations
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from .artifacts import atomic_write_json

_Row = dict[str, Any]
_STATUSES = ("optimal", "feasible", "infeasible", "unknown", "invalid", "error")
_GROUP = ("problem", "distance_convention", "size", "capacity")
_RESAMPLES = 2000


def _counts(rows: list[_Row]) -> dict[str, int]:
    counts = Counter(row["status"] for row in rows)
    return {key: counts[key] for key in _STATUSES}


def _valid(row: _Row) -> bool:
    return (
        row["status"] in {"optimal", "feasible"}
        and row["feasible"] is True
        and row["objective"] is not None
    )


def _mean(values: Iterable[float | None]) -> float | None:
    data = [v for v in values if v is not None]
    return fmean(data) if data else None


def _method(rows: list[_Row]) -> _Row:
    valid = [r for r in rows if _valid(r)]
    gaps = [r["gap_bks_pct"] for r in valid if r["gap_bks_pct"] is not None]
    timings = [r["runtime_s"] for r in rows if r["runtime_s"] is not None]
    return {
        "method": rows[0]["method"],
        "n": len(rows),
        "status_counts": _counts(rows),
        "n_feasible": len(valid),
        "feasible_rate": len(valid) / len(rows),
        "mean_objective": _mean(r["objective"] for r in valid),
        "n_bks": len(gaps),
        "mean_gap_bks_pct": _mean(gaps),
        "mean_runtime_s": _mean(timings),
        "median_runtime_s": median(timings) if timings else None,
        "mean_first_runtime_s": _mean(r["runtime_s"] for r in rows if r.get("first_call") is True),
        "mean_subsequent_runtime_s": _mean(
            r["runtime_s"] for r in rows if r.get("first_call") is False
        ),
        "mean_peak_rss_mb": _mean(r["peak_rss_mb"] for r in rows),
    }


def _bootstrap(deltas: list[float]) -> list[float] | None:
    if len(deltas) < 2:
        return None
    data = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed=0)
    means = np.empty(_RESAMPLES)
    # Bound temporary draw arrays for large corpora instead of allocating 2000 x N.
    chunk = max(1, 262_144 // len(data))
    for start in range(0, _RESAMPLES, chunk):
        batch = means[start : start + chunk]
        batch[:] = rng.choice(data, (len(batch), len(data))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def _compare(groups: dict[str, list[_Row]], *, relative: bool) -> list[_Row]:
    # Only use intersections of checked incumbents. One timeout removes one pair.
    costs = {
        method: {
            (r["instance"], r["instance_sha256"], r["seed"]): r["objective"]
            for r in rows
            if _valid(r)
        }
        for method, rows in groups.items()
    }
    continuous = next(iter(groups.values()))[0]["distance_convention"] == "euclidean"
    comparisons = []
    for a, b in combinations(sorted(costs), 2):
        deltas = []
        for key in sorted(costs[a].keys() & costs[b].keys()):
            left, right = costs[a][key], costs[b][key]
            if relative and right <= 0:
                continue
            # Visiting the same edges in reverse can change the last bits of the sum.
            delta = left - right
            if continuous and math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12):
                delta = 0.0
            deltas.append(delta / right * 100 if relative else delta)
        comparisons.append(
            {
                "method_a": a,
                "method_b": b,
                "n": len(deltas),
                "wins": sum(d < 0 for d in deltas),
                "draws": deltas.count(0),
                "losses": sum(d > 0 for d in deltas),
                "mean_delta": _mean(deltas),
                "ci95": _bootstrap(deltas),
            }
        )
    return comparisons


def _summary(rows: list[_Row]) -> _Row:
    cases = {}
    seen = set()
    for r in rows:
        instance = r["instance"]
        identity = (r["instance_sha256"], *(r.get(k) for k in _GROUP), r["bks"])
        if cases.setdefault(instance, identity) != identity:
            raise ValueError(f"Inconsistent benchmark inputs for {instance}")
        key = (instance, r["method"], r["seed"])
        if key in seen:
            raise ValueError(f"Duplicate benchmark observation: {key}")
        seen.add(key)
        if r["status"] not in _STATUSES:
            raise ValueError(f"Unrecognized solve status: {r['status']}")
    methods = []
    absolute = []
    percent = []
    for relative in (False, True):
        # Relative differences remain comparable when corpus sizes vary.
        fields = _GROUP[:2] if relative else _GROUP
        strata: dict[tuple[Any, ...], dict[str, list[_Row]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for r in rows:
            strata[tuple(r.get(k) for k in fields)][r["method"]].append(r)
        for group, by_method in sorted(strata.items()):
            labels = dict(zip(fields, group, strict=True))
            if not relative:
                methods.extend({**labels, **_method(by_method[m])} for m in sorted(by_method))
            output = percent if relative else absolute
            output.extend({**labels, **c} for c in _compare(by_method, relative=relative))
    return {
        "schema": "neuro-co-benchmark-summary/v1",
        "n_rows": len(rows),
        "n_instances": len(cases),
        "status_counts": _counts(rows),
        "methods": methods,
        "comparisons": absolute,
        "comparisons_pct": percent,
        "bootstrap": {"confidence": 0.95, "resamples": _RESAMPLES, "seed": 0},
    }


def _display(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return escape(str(value))


def _table(headers: str, data: Iterable[Iterable[Any]]) -> str:
    labels = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers.split("|"))
    body = "".join(
        "<tr>" + "".join(f"<td>{_display(cell)}</td>" for cell in row) + "</tr>" for row in data
    )
    if not body:
        return "<p>No observations.</p>"
    return (
        '<div class="table"><table><thead><tr>' + labels + "</tr></thead>"
        "<tbody>" + body + "</tbody></table></div>"
    )


def _pairs(pairs: list[_Row]) -> str:
    return _table(
        "Group|A|B|Pairs|A wins|Draws|A losses|Mean delta|95% CI",
        (
            (
                _group(r),
                r["method_a"],
                r["method_b"],
                r["n"],
                r["wins"],
                r["draws"],
                r["losses"],
                r["mean_delta"],
                " to ".join(_display(v) for v in r["ci95"]) if r["ci95"] else None,
            )
            for r in pairs
        ),
    )


def _group(r: _Row) -> str:
    name = f"{r['problem']} / {r['distance_convention']}"
    if "size" in r:
        name += f" / n={r['size']}"
    if r.get("capacity") is not None:
        name += f" / Q={r['capacity']}"
    return name


def _html(summary: _Row, rows: list[_Row], parquet: bool) -> str:
    methods = summary["methods"]
    successes = sum(r["n_feasible"] for r in methods)
    links = '<a href="results.csv">CSV</a> <a href="summary.json">Summary JSON</a>'
    if parquet:
        links += ' <a href="results.parquet">Parquet</a>'
    settings = _table(
        "Method|Backend|Device|Model|Checkpoint SHA-256|Seed|Requested budget (s)",
        dict.fromkeys(
            (
                r["method"],
                r.get("backend"),
                r.get("device"),
                r.get("model"),
                r.get("checkpoint_sha256"),
                r["seed"],
                r.get("max_runtime_s"),
            )
            for r in rows
        ),
    )
    quality = _table(
        "Group|Method|Validated / runs|Rate (%)|Mean cost|With BKS|Mean gap (%)",
        (
            (
                _group(r),
                r["method"],
                f"{r['n_feasible']} / {r['n']}",
                r["feasible_rate"] * 100,
                r["mean_objective"],
                r["n_bks"],
                r["mean_gap_bks_pct"],
            )
            for r in methods
        ),
    )
    statuses = _table(
        "Group|Method|" + "|".join(_STATUSES),
        ((_group(r), r["method"], *r["status_counts"].values()) for r in methods),
    )
    resources = _table(
        "Group|Method|Mean (s)|Median (s)|First mean (s)|Subsequent mean (s)|Mean peak RSS (MB)",
        (
            (
                _group(r),
                r["method"],
                r["mean_runtime_s"],
                r["median_runtime_s"],
                r["mean_first_runtime_s"],
                r["mean_subsequent_runtime_s"],
                r["mean_peak_rss_mb"],
            )
            for r in methods
        ),
    )
    details = _table(
        "Instance|Method|Status|Cost|BKS|Gap (%)|Time (s)|Peak RSS (MB)|Error",
        (
            (
                r["instance"],
                r["method"],
                r["status"],
                r["objective"] if _valid(r) else None,
                r["bks"],
                r["gap_bks_pct"] if _valid(r) else None,
                r["runtime_s"],
                r["peak_rss_mb"],
                r.get("error") or "",
            )
            for r in rows
        ),
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Routing benchmark | neuro-co</title>
<style>
body {{margin:auto; padding:2rem 4%; max-width:76rem; background:#f6f7fa; color:#152944;
font:1rem/1.5 system-ui,sans-serif}}
h1,h2 {{line-height:1.2; margin:1.8rem 0 .6rem}}
a {{margin-right:1rem; color:#00665d}}
.table {{overflow-x:auto; background:white; border:1px solid #d5dee7; border-radius:.4rem}}
table {{border-collapse:collapse; width:100%; font-size:.875rem; font-variant-numeric:tabular-nums}}
th,td {{padding:.65rem; white-space:nowrap; text-align:right}}
th {{background:#173853; color:white}}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2) {{text-align:left}}
tr:nth-child(even) {{background:#eef3f6}}
tr:hover td {{background:#ddf6f1}}
</style></head>
<body><main><nav>{links}</nav>
<h1>Routing benchmark</h1>
<p>{summary["n_instances"]} instances · {summary["n_rows"]} attempts · {successes} validated solutions</p>
<h2>Configuration</h2>
{settings}
<h2>Solution quality</h2>
<p>Lower costs are better. Means use validated solutions in the instance's distance units.
Compare absolute costs only for instances using the same units.
The percentage gap uses the best known solution (BKS) where supplied. A BKS can be improved.</p>
{quality}
<h2>Solver outcomes</h2>
<p>Unknown includes searches that ended without a solution or an infeasibility proof.</p>
{statuses}
<h2>Paired cost differences</h2>
<p>Each pair uses the same instance and seed with two validated solutions.
A negative difference (A minus B) favors A. Continuous Euclidean costs within a relative or
absolute tolerance of 1e-12 count as ties. The 95% percentile bootstrap intervals use
{_RESAMPLES:,} resamples with seed 0 and require at least two pairs.</p>
{_pairs(summary["comparisons"])}
<h2>Paired differences across sizes (%)</h2>
<p>For each pair with positive cost B, the difference is 100 &times; (A &minus; B) / B.</p>
{_pairs(summary["comparisons_pct"])}
<h2>Latency and memory</h2>
<p>All measured attempts count. First includes the first call per method in each process
and model reloads after changes in size or capacity. Peak resident memory is sampled for
the process at 10 ms intervals, in decimal MB. It includes libraries and retained memory
from earlier calls, so it cannot isolate each method's allocations.</p>
{resources}
<h2>Individual attempts</h2>
{details}
</main></body></html>
"""


def write_report(out_dir: Path, rows: list[dict[str, Any]], *, parquet: bool) -> dict[str, Any]:
    """Stage complete exports together, then atomically replace each destination."""
    summary = _summary(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir, prefix=".reports-") as directory:
        stage = Path(directory)
        atomic_write_json(stage / "summary.json", summary)
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (stage / "results.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        if parquet:
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.table({k: [r.get(k) for r in rows] for k in columns})
            pq.write_table(table, stage / "results.parquet")
        (stage / "report.html").write_text(_html(summary, rows, parquet), encoding="utf-8")
        for path in stage.iterdir():
            path.replace(out_dir / path.name)
    return summary
