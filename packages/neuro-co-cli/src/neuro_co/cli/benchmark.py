"""Compare routing methods on the same supplied instances and persist every outcome."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
import threading
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import psutil

from neuro_co.core.result import SOLVE_SCHEMA, SolveResult, SolveStatus
from neuro_co.problems import solve
from neuro_co.problems.solve import PreparedNeuralSolver

from .artifacts import RUN_SCHEMA, atomic_write_json, write_run
from .benchmark_data import BenchmarkCase, load_cases
from .benchmark_report import write_report
from .policy_options import Policy, add_policy_options, select_policy

_SCHEMA = "neuro-co-benchmark/v1"
_NN = "nearest_neighbour"
_SUPPORTED = {
    "tsp": {_NN, "neural"},
    "cvrp": {_NN, "neural", "pyvrp", "ortools"},
    "cvrptw": {_NN, "pyvrp", "cpsat"},
}
_FAILED = {"error", "invalid"}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _methods(args: argparse.Namespace) -> list[str]:
    has_weights = args.checkpoint is not None or args.model is not None
    if args.methods is None:
        return [_NN, "neural"] if has_weights else [_NN]
    aliases = {"nn": _NN, "nearest_neighbor": _NN}
    names: list[str] = [name.strip().lower() for name in args.methods.split(",")]
    methods = [aliases.get(name, name) for name in names]
    if not all(methods) or len(set(methods)) != len(methods):
        raise ValueError("--methods must contain distinct nonempty names")
    if ("neural" in methods) != has_weights:
        raise ValueError("Select neural and supply exactly one of --model or --ckpt together")
    return methods


def _check_inputs(args: argparse.Namespace, methods: list[str], cases: list[BenchmarkCase]) -> bool:
    if not math.isfinite(args.max_runtime) or args.max_runtime <= 0:
        raise ValueError("--max-runtime must be finite and positive")
    if not 0 <= args.seed < 2**31:
        raise ValueError("--seed must be an integer in [0, 2**31)")
    if "neural" not in methods and (args.backend or args.device != "cpu"):
        raise ValueError("--backend and --device select a neural policy")
    if "neural" in methods and len({c.instance.problem for c in cases}) != 1:
        raise ValueError("A neural checkpoint can benchmark only one problem at a time")
    for case in cases:
        instance = case.instance
        for method in methods:
            if method not in _SUPPORTED[instance.problem]:
                raise ValueError(
                    f"{case.name}: unsupported method {method!r} for {instance.problem}"
                )
            if method == "neural" and instance.cost_matrix is not None:
                raise ValueError(
                    f"{case.name}: neural policies cannot use explicit distance matrices"
                )
            if (
                instance.problem == "cvrptw"
                and method != _NN
                and instance.distance_convention != "euc_2d"
            ):
                raise ValueError(f"{case.name}: classical CVRPTW methods require euc_2d distances")
    for method in methods:
        if method in {"pyvrp", "cpsat", "ortools"}:
            dependency = "ortools" if method == "cpsat" else method
            if importlib.util.find_spec(dependency) is None:
                raise ImportError(f"Install neuro-co-problems[{dependency}] for {method}")
    parquet = args.parquet
    if parquet is None:
        parquet = importlib.util.find_spec("pyarrow") is not None
    if parquet:
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Install neuro-co-cli[report] for Parquet or use --no-parquet"
            ) from exc
    return parquet


def _versions(methods: list[str], policy: Policy) -> dict[str, str]:
    packages = {"neuro-co-core", "neuro-co-problems", "neuro-co-cli", "numpy", "psutil"}
    if "neural" in methods:
        packages.update(["jax", "jaxlib"] if policy.backend == "jax" else ["torch"])
    if "cpsat" in methods or "ortools" in methods:
        packages.add("ortools")
    if "pyvrp" in methods:
        packages.add("pyvrp")
    versions = {"python": platform.python_version()}
    for package in sorted(packages):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unknown"
    return versions


@dataclass(frozen=True)
class _Job:
    case: BenchmarkCase
    config: dict[str, Any]
    directory: Path

    @property
    def method(self) -> str:
        return self.config["method"]

    @property
    def solution(self) -> Path:
        return self.directory / "solution.json"


def _jobs(cases: list[BenchmarkCase], plan: dict[str, Any], out_dir: Path) -> list[_Job]:
    jobs = []
    for index, case in enumerate(cases):
        instance = case.instance
        for method in plan["methods"]:
            neural = method == "neural"
            config = {
                "instance": case.name,
                "instance_sha256": case.sha256,
                "problem": instance.problem,
                "size": instance.num_nodes - int(instance.problem != "tsp"),
                "distance_convention": instance.distance_convention,
                "capacity": instance.capacity,
                "bks": case.bks,
                "method": method,
                "seed": plan["seed"],
                "backend": plan["backend"] if neural else method,
                "device": plan["device"] if neural else "cpu",
                "model": plan.get("model") if neural else None,
                "checkpoint_sha256": plan["checkpoint_sha256"] if neural else None,
                "max_runtime_s": None if neural else plan["max_runtime_s"],
            }
            jobs.append(_Job(case, config, out_dir / "runs" / f"{index:06d}" / method))
    return jobs


class _MemorySample:
    """Process RSS at both endpoints and at 10 ms intervals during the call."""

    def __init__(self) -> None:
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.peak = 0

    def _sample(self) -> None:
        while not self.stop.wait(0.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self) -> _MemorySample:
        self.peak = self.process.memory_info().rss
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def _row(job: _Job, payload: dict[str, Any]) -> dict[str, Any]:
    meta = payload["metadata"]
    bks = job.case.bks
    objective = payload["objective"] if payload["status"] in {"optimal", "feasible"} else None
    if payload["status"] in {"optimal", "feasible"}:
        report = payload.get("validation") or {}
        if (
            objective is None
            or payload.get("feasible") is not True
            or report.get("feasible") is not True
            or report.get("objective") != objective
        ):
            raise ValueError(f"Missing independent validation for {job.case.name}/{job.method}")
    return {
        **job.config,
        "status": payload["status"],
        "solver_status": payload["solver_status"],
        "feasible": payload["feasible"],
        "objective": objective,
        "bound": payload["bound"],
        "gap": payload["gap"],
        "gap_bks_pct": 100 * (objective - bks) / bks if objective is not None and bks else None,
        "runtime_s": payload["runtime_s"],
        "peak_rss_mb": meta["peak_rss_mb"],
        "first_call": meta["first_call"],
        "error": meta.get("error"),
        "solution_path": job.solution.relative_to(job.directory.parents[2]).as_posix(),
    }


def _metrics(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row[key]
        for key in ("objective", "gap_bks_pct", "runtime_s", "peak_rss_mb", "bound", "gap")
    }


def _read_receipt(job: _Job, run_ids: set[str], *, complete: bool) -> dict[str, Any] | None:
    receipt = job.directory / "run.json"
    if not receipt.is_file():
        if complete:
            raise ValueError(f"Missing completed benchmark receipt: {receipt}")
        return None
    run = json.loads(receipt.read_text(encoding="utf-8"))
    expected = {
        "schema": RUN_SCHEMA,
        "kind": "benchmark",
        "problem": job.case.instance.problem,
        "seed": job.config["seed"],
        "backend": job.config["backend"],
    }
    if (
        not isinstance(run, dict)
        or not isinstance(run.get("run_id"), str)
        or not run["run_id"]
        or any(run.get(k) != v for k, v in expected.items())
    ):
        raise ValueError(f"Invalid benchmark receipt: {receipt}")
    if run["run_id"] in run_ids:
        raise ValueError(f"Duplicate benchmark run identity: {receipt}")
    run_ids.add(run["run_id"])
    config = run.get("config")
    if not isinstance(config, dict) or any(config.get(k) != v for k, v in job.config.items()):
        raise ValueError(f"Benchmark configuration changed: {receipt}")
    if run["status"] == "failed" and not complete:
        return None
    if run["status"] != "complete" or not job.solution.is_file():
        raise ValueError(f"Missing or incomplete benchmark result: {job.solution}")
    if _sha256(job.solution) != config.get("solution_sha256"):
        raise ValueError(f"Benchmark result checksum mismatch: {job.solution}")
    payload = json.loads(job.solution.read_text(encoding="utf-8"))
    if (
        payload["schema"] != SOLVE_SCHEMA
        or payload["status"] in _FAILED
        or payload["method"] != job.method
        or payload["problem"] != job.case.instance.problem
        or payload["metadata"]["instance_sha256"] != job.case.sha256
        or payload["metadata"]["instance_name"] != job.case.name
        or payload["metadata"]["seed"] != job.config["seed"]
        or payload["metadata"].get("checkpoint_sha256") != job.config["checkpoint_sha256"]
        or config.get("solve_status") != payload["status"]
        or run.get("artifacts") != {"solution": "solution.json"}
    ):
        raise ValueError(f"Benchmark result does not match the case: {job.solution}")
    row = _row(job, payload)
    if run.get("metrics") != _metrics(row):
        raise ValueError(f"Benchmark receipt metrics disagree with {job.solution}")
    return row


def _attempt(
    job: _Job, session: PreparedNeuralSolver | None, policy: Policy, first: bool
) -> dict[str, Any]:
    instance = job.case.instance
    neural = job.method == "neural"
    with _MemorySample() as memory:
        started = time.perf_counter()
        try:
            if neural:
                assert session is not None
                first = not session.is_warm(instance)
                result = session(instance, seed=job.config["seed"])
            else:
                result = solve(
                    instance,
                    method=job.method,
                    seed=job.config["seed"],
                    max_runtime=job.config["max_runtime_s"],
                )
        except Exception as exc:
            # One solver failure must not discard other methods or become infeasibility.
            result = SolveResult(
                instance.problem,
                job.method,
                SolveStatus.ERROR,
                metadata={"error": f"{type(exc).__name__}: {exc}"},
            )
        elapsed = time.perf_counter() - started
    payload = result.to_dict()
    meta = payload["metadata"]
    if neural:
        if (
            meta.get("checkpoint_sha256", job.config["checkpoint_sha256"])
            != job.config["checkpoint_sha256"]
        ):
            raise ValueError("Checkpoint changed after planning the benchmark")
        meta.update(policy.metadata())
        meta["checkpoint_sha256"] = job.config["checkpoint_sha256"]
    meta.update(
        {
            "first_call": first,
            "peak_rss_mb": memory.peak / 1e6,
            "instance_sha256": job.case.sha256,
            "instance_name": job.case.name,
            "seed": job.config["seed"],
            "solve_runtime_s": payload["runtime_s"],
        }
    )
    payload["runtime_s"] = elapsed
    row = _row(job, payload)
    atomic_write_json(job.solution, payload)
    write_run(
        job.directory,
        kind="benchmark",
        problem=instance.problem,
        seed=job.config["seed"],
        backend=job.config["backend"],
        config={
            **job.config,
            "solution_sha256": _sha256(job.solution),
            "solve_status": row["status"],
        },
        metrics=_metrics(row),
        artifacts={"solution": "solution.json"},
        status="failed" if row["status"] in _FAILED else "complete",
        error=row["error"],
    )
    return row


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = args.out_dir.resolve()
    manifest = out_dir / "manifest.json"
    if args.instances.is_dir() and out_dir.is_relative_to(args.instances.resolve()):
        raise ValueError("Choose --out-dir outside the input corpus")
    if args.cache_dir and (
        args.cache_dir.resolve().is_relative_to(out_dir)
        or (
            args.instances.is_dir()
            and args.cache_dir.resolve().is_relative_to(args.instances.resolve())
        )
    ):
        raise ValueError("Keep the model cache outside the corpus and output directory")
    if args.resume:
        if not manifest.is_file():
            raise ValueError(f"No benchmark manifest at {manifest}")
    elif out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError("--out-dir must be empty for a new benchmark, or use --resume")
    methods = _methods(args)
    cases = load_cases(args.instances, problem=args.problem, capacity=args.capacity, bks=args.bks)
    parquet = _check_inputs(args, methods, cases)
    policy = select_policy(args, (c.instance for c in cases))
    checkpoint = policy.checkpoint
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    if policy.backend == "jax" and importlib.util.find_spec("jax") is None:
        raise ImportError("Install neuro-co-core[jax] for JAX inference")
    device = args.device
    if checkpoint and device == "auto":
        import torch

        device = (
            "cpu"
            if policy.backend == "jax"
            else "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    config = checkpoint.parent / "config.json" if checkpoint else None
    plan = {
        "methods": methods,
        "seed": args.seed,
        "max_runtime_s": args.max_runtime,
        "backend": policy.backend if checkpoint else None,
        "device": device,
        "checkpoint_sha256": _sha256(checkpoint) if checkpoint else None,
        "config_sha256": _sha256(config) if config and config.is_file() else None,
        "parquet": parquet,
        "platform": {"os": platform.system(), "machine": platform.machine()},
        "versions": _versions(methods, policy),
        "cases": [{"instance": c.name, "sha256": c.sha256, "bks": c.bks} for c in cases],
        **policy.metadata(),
    }
    jobs = _jobs(cases, plan, out_dir)
    campaign = {"schema": _SCHEMA, "plan": plan, "status": "running", "n_jobs": len(jobs)}
    if args.resume:
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            not isinstance(previous, dict)
            or previous.get("schema") != _SCHEMA
            or previous.get("plan") != plan
            or previous.get("n_jobs") != len(jobs)
            or previous.get("status") not in {"running", "complete", "failed"}
        ):
            raise ValueError(
                "Cannot resume a different benchmark plan, corpus, model, or environment"
            )
        if any(
            job.directory.resolve() != job.directory
            or job.solution.is_symlink()
            or (job.directory / "run.json").is_symlink()
            for job in jobs
        ):
            raise ValueError("Benchmark job paths may not be symlinks")
        # Validate everything before changing even one job or the campaign status.
        run_ids: set[str] = set()
        restored = [
            _read_receipt(job, run_ids, complete=previous["status"] == "complete") for job in jobs
        ]
    else:
        restored = [None] * len(jobs)
    atomic_write_json(manifest, campaign)
    session = (
        PreparedNeuralSolver(checkpoint, backend=policy.backend, device=device)
        if checkpoint
        else None
    )
    seen = set()
    rows = []
    for index, (job, row) in enumerate(zip(jobs, restored, strict=True), 1):
        if row is None:
            row = _attempt(job, session, policy, job.method not in seen)
            seen.add(job.method)
            print(
                f"[{index}/{len(jobs)}] {job.case.name} {job.method}: {row['status']}",
                file=sys.stderr,
            )
        rows.append(row)
    summary = write_report(out_dir, rows, parquet=parquet)
    failed = sum(row["status"] in _FAILED for row in rows)
    campaign.update(status="failed" if failed else "complete", n_failed=failed)
    atomic_write_json(manifest, campaign)
    return summary


def main_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="neuroco benchmark", description=__doc__)
    parser.add_argument("instances", type=Path, help="Routing file, batched NPZ, or directory.")
    parser.add_argument(
        "--methods", help="Comma-separated: neural, nearest_neighbour, pyvrp, ortools, cpsat."
    )
    parser.add_argument("--problem", choices=["tsp", "cvrp", "cvrptw", "vrptw"])
    parser.add_argument(
        "--capacity", type=float, help="Supply missing capacity in NPZ/JSON or check it."
    )
    parser.add_argument("--bks", type=Path, help="JSON map from case names to best-known costs.")
    add_policy_options(parser)
    parser.add_argument("--out-dir", type=Path, required=True, help="Empty campaign directory.")
    parser.add_argument(
        "--parquet",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Default: write Parquet when PyArrow is installed.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse verified results and retry errors and invalid solutions.",
    )
    args = parser.parse_args(argv)
    try:
        summary = run_benchmark(args)
    except (ValueError, TypeError, OSError, ImportError, RuntimeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({"out_dir": str(args.out_dir), **summary}, indent=2, allow_nan=False))
    return int(any(summary["status_counts"][s] for s in _FAILED))


if __name__ == "__main__":
    raise SystemExit(main_cli())
