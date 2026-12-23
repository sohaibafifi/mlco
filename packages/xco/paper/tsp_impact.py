"""Standalone TSP impact follow-up. Never modifies the residual-v2 run."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import platform
import shutil
import tarfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

import xco
from xco import native
from xco.tree import BUDGET, SMOKE_BUDGET, _start
from xco.tree_data import TSP_IMPACT

from . import panels, study
from .confirmation import _interval
from .report import _csv

# TSPLIB95 TSP-BEST.html. All ordinary EUC_2D files with 151-500 nodes.
# linhp318 requires a fixed edge and duplicates the coordinates of lin318.
TRANSFER = {
    "a280": 2579,
    "d198": 15780,
    "d493": 35002,
    "fl417": 11861,
    "gil262": 2378,
    "kroA200": 29368,
    "kroB200": 29437,
    "lin318": 42029,
    "pcb442": 50778,
    "pr152": 73682,
    "pr226": 80369,
    "pr264": 49135,
    "pr299": 48191,
    "pr439": 107217,
    "rat195": 2323,
    "rd400": 15281,
    "ts225": 126643,
    "tsp225": 3916,
    "u159": 42080,
}
# The second stream was reserved before the distribution-only follow-up.
STREAMS = {
    "first": (918260421, dict(uniform20=2048, uniform50=2048, clustered50=512, rounded50=512)),
    "fresh": (
        182471057,
        dict(uniform20=2048, uniform50=2048, clustered50=2048, rounded50=512, lines50=512),
    ),
}
ARMS = ("full", "impact", "impact_mixed")
BASELINES = ("farthest", "regret")
CONTROLS = (*BASELINES, "initial")


def _transfer(cache: Path, offline: bool) -> list[panels.Case]:
    raw = panels._get(
        cache,
        "ALL_tsp.tar.gz",
        "https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/ALL_tsp.tar.gz",
        "0b0b9a2958ea0ac7c854bf2589b37b76b38b27bca04815d86489e4d76fa3ac61",
        offline,
    )
    cases = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for name, optimum in TRANSFER.items():
            record = archive.extractfile(f"{name}.tsp.gz")
            if record is None:
                raise ValueError(f"Missing TSPLIB record: {name}")
            data = gzip.decompress(record.read())
            if b"FIXED_EDGES_SECTION" in data:
                raise ValueError(f"Unsupported fixed edge: {name}")
            cases.append(panels.Case("transfer", name, panels._euclidean(data, "tsp"), optimum))
    return cases


def _synthetic(stream: str, smoke: bool):
    key, sizes = STREAMS[stream]
    for i, (label, count) in enumerate(sizes.items()):
        n = 20 if label == "uniform20" else 50
        rng = np.random.default_rng([key, i, n])
        sampler = xco.TSPInsertion(n, dist="clustered" if label == "clustered50" else "uniform")
        cases = []
        name = f"{stream}-{label}"
        for index in range(2 if smoke else count):
            if label == "rounded50":
                case = xco.make_instance(
                    "tsp", rng.integers(0, 100, (n, 2)), distance_convention="euc_2d"
                )
            elif label == "lines50":
                xy = rng.random((n, 2))
                xy[:, 0] = rng.integers(5, size=n) / 4 + rng.normal(0, 0.005, n)
                case = xco.make_instance("tsp", xy)
            else:
                case = sampler.sample(rng)
            cases.append(panels.Case(name, f"{name}-{index:05d}", case))
        yield cases


def _panels(cache: Path, offline: bool, smoke: bool, synthetic_only: bool):
    if not synthetic_only:
        yield panels.literature("tsp", cache, smoke=smoke, offline=offline)
        transfer = _transfer(cache, offline)
        yield transfer[:1] if smoke else transfer
    n = 2 if smoke else 128
    paper = panels.synthetic("tsp", n)
    yield paper[:n]
    yield paper[n:]
    for stream in STREAMS:
        yield from _synthetic(stream, smoke)


def _fit(args) -> str:
    """Never fall back to training or a subset of seeds in evaluation-only mode."""
    job, folder, archive = args
    if archive is None:
        study.train(job, folder)
    else:
        study.check_model(job, archive)
        for ext in (".json", ".meta.json"):
            shutil.copyfile(archive / (job.name + ext), folder / (job.name + ext))
    digest = study.check_model(job, folder)
    model = xco.load_rule(folder / (job.name + ".json"))
    if model.construction != job.construction or len(model.leaves) != 7:
        raise ValueError(f"Wrong architecture for {job.name}")
    return digest


def _batch(args):
    folder, names, cases = args
    models = {n: native.load_rule(folder / f"{n}.json") for n in names if n not in BASELINES}
    distances = np.empty((len(names), len(cases)))
    routes = []
    for i, case in enumerate(cases):
        x = native.prepare(case.instance)
        paths = []
        for j, name in enumerate(names):
            solution = x.baseline(name) if name in BASELINES else models[name].solve(x)
            tours = solution.routes
            cost = xco.validate_routes(case.instance, tours)
            if not np.isclose(solution.objective, cost, rtol=0, atol=1e-8) or (
                case.reference and cost < case.reference
            ):
                raise ValueError(f"Bad tour cost for {case.name}, {name}")
            distances[j, i] = cost
            paths.append(tours[0])
        routes.append(np.asarray(paths, dtype=np.uint16))
    return distances, routes


def _explain(args):
    """Require exact Python replay on the original TSPLIB panel before counting terms."""
    folder, name, cases, paths = args
    model = xco.load_rule(folder / f"{name}.json")
    counts = xco.DecisionCounts()
    for case, path in zip(cases, paths, strict=True):
        replay = xco.interpret(case.instance, model, stable_ranks=True)
        if replay.solution.routes != [path[path != 0].tolist()]:
            raise ValueError(f"Replay changed {case.name} / {name}")
        counts.add(replay.counts)
    return dict(
        model=name, cases=len(cases), **asdict(xco.model_complexity(model)), **counts.summary()
    )


def _summarize(panel, reference, costs, names, summary, comparisons, individual):
    is_gap = bool(np.isfinite(reference).all())
    metric = "gap_pct" if is_gap else "distance"
    values = 100 * (costs / reference - 1) if is_gap else costs
    for name, distance, score in zip(names, costs, values, strict=True):
        individual.append(
            dict(
                panel=panel,
                model=name,
                distance=distance.mean(),
                gap_pct=score.mean() if is_gap else None,
            )
        )
    # The rows are the three controls, then one contiguous seed block per arm.
    start = len(CONTROLS)
    groups: dict[str, np.ndarray] = {m: values[i : i + 1] for i, m in enumerate(CONTROLS)}
    groups.update(zip(ARMS, np.split(values[start:], len(ARMS)), strict=True))
    row = dict(
        panel=panel,
        cases=costs.shape[1],
        metric=metric,
        **{m: float(v.mean()) for m, v in groups.items()},
    )
    summary.append(row)
    for method in ("impact", "impact_mixed"):
        for control in (*CONTROLS, "full", "impact"):
            if method == control:
                continue
            diff = groups[method] - groups[control]
            lo, hi = _interval(diff)
            comparisons.append(
                dict(
                    panel=panel,
                    method=method,
                    control=control,
                    units="gap_pp" if is_gap else "distance",
                    delta=diff.mean(),
                    lo95=lo,
                    hi95=hi,
                    relative_pct=None if is_gap else 100 * diff.mean() / groups[control].mean(),
                    seeds_better=int(sum(diff.mean(1) < 0)),
                    cases_better=int(sum(diff.mean(0) < 0)),
                )
            )
    print(row, flush=True)


def _table(rows: list[dict]) -> str:
    lines = [
        "# TSP impact: direct insertion",
        "",
        "TSPLIB reports mean percentage gaps to optima. Other panels report mean distances. Lower is better. `initial` uses no training. `full` is the residual-v2 reference. All fitted arms include every final seed.",
        "",
        "| Panel | Cases | Metric | Farthest | Regret | Initial | Full | Impact | Mixed |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        scores = " | ".join(f"{row[m]:.5f}" for m in (*CONTROLS, *ARMS))
        lines.append(f"| {row['panel']} | {row['cases']} | {row['metric']} | {scores} |")
    lines.extend(
        [
            "",
            "The prespecified mixed-training comparison is against Regret on fresh-clustered50. Other contrasts are exploratory. See comparisons.csv for paired intervals and seeds.csv for individual fits. Smoke results are installation checks only.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("smoke", "paper"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("outputs/xco-paper/data"))
    parser.add_argument(
        "--rules",
        type=Path,
        help="Evaluation only: folder of all three sets of rules and their metadata.",
    )
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.parallel <= 128:
        parser.error("Choose 1 to 128 processes")
    smoke = args.profile == "smoke"
    out = args.out or Path("outputs/xco-paper/tsp-impact") / args.profile
    if out.exists():
        parser.error(f"Use a fresh --out directory: {out}")
    seeds = [6] if smoke else list(range(6, 16))
    jobs = []
    for arm in ARMS:
        for seed in seeds:
            params = dict(
                problem="tsp",
                arm=arm,
                optimizer="paired-dfo",
                workers=1,
                budget=SMOKE_BUDGET if smoke else BUDGET,
            )
            jobs.append(
                study.Job(
                    "paired-dfo." + arm,
                    seed,
                    "tsp" if arm == "full" else "tsp_impact",
                    params,
                    "native",
                )
            )
    # Validate the external data before starting any expensive fit.
    if not args.synthetic_only:
        panels.literature("tsp", args.cache, smoke=smoke, offline=args.offline)
        _transfer(args.cache, args.offline)
    folder = out / "rules"
    folder.mkdir(parents=True)
    xco.save_rule(folder / "initial.json", "tsp_impact", _start(TSP_IMPACT, "impact"))
    names = [*CONTROLS, *(j.name for j in jobs)]
    summary = []
    comparisons = []
    individual = []
    with ProcessPoolExecutor(args.parallel) as pool:
        hashes = dict(
            zip(
                names[len(CONTROLS) :],
                pool.map(_fit, [(job, folder, args.rules) for job in jobs]),
                strict=True,
            )
        )
        hashes["initial"] = study.digest(folder / "initial.json")
        plan = dict(
            profile=args.profile,
            streams=STREAMS,
            seeds=seeds,
            jobs={job.name: dict(seed=job.seed, **job.parameters) for job in jobs},
            python=platform.python_version(),
            dependencies={p: version(p) for p in ("numpy", "scipy")},
            reference_digest=study.digest(panels.REFERENCES),
            runner_digest=study.digest(Path(__file__)),
            rules=hashes,
            synthetic_only=args.synthetic_only,
            trained_here=args.rules is None,
            primary="impact_mixed minus regret, fresh-clustered50",
            backend="native",
        )
        study.write(out / "manifest.json", json.dumps(plan, indent=2) + "\n")
        for cases in _panels(args.cache, True, smoke, args.synthetic_only):
            panel = cases[0].panel
            batch = 1 if cases[0].reference else 64
            tasks = ((folder, names, cases[i : i + batch]) for i in range(0, len(cases), batch))
            results = list(pool.map(_batch, tasks))
            costs = np.concatenate([c for c, _ in results], axis=1)
            routes = np.zeros(
                (*costs.shape, max(len(c.instance.D) - 1 for c in cases)), dtype=np.uint16
            )
            for i, paths in enumerate(paths for _, chunk in results for paths in chunk):
                routes[:, i, : paths.shape[1]] = paths
            reference = np.array([c.reference or np.nan for c in cases])
            np.savez_compressed(
                out / (panel + ".npz"),
                costs=costs,
                routes=routes,
                methods=names,
                cases=[c.name for c in cases],
                reference=reference,
            )
            _summarize(panel, reference, costs, names, summary, comparisons, individual)
            if panel == "tsplib":
                checks = (
                    (folder, name, cases, routes[i])
                    for i, name in enumerate(names)
                    if name not in BASELINES
                )
                _csv(out / "explanations.csv", list(pool.map(_explain, checks)))
    _csv(out / "summary.csv", summary)
    _csv(out / "comparisons.csv", comparisons)
    _csv(out / "seeds.csv", individual)
    study.write(out / "RESULTS.md", _table(summary))
    print("Complete:", out, flush=True)


if __name__ == "__main__":
    main()
