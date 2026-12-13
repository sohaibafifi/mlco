"""Solve a supplied instance and export a common, validated result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifacts import atomic_write_json, write_run
from .policy_options import add_policy_options, select_policy


def main_cli(argv: list[str] | None = None) -> int:
    from neuro_co.problems import load_instance, solve

    parser = argparse.ArgumentParser(prog="neuroco solve", description=__doc__)
    parser.add_argument("instance", type=Path, help="One JSON, NPZ, .tsp, or .vrp instance.")
    parser.add_argument("--problem", help="Problem name when it is absent from the input file.")
    parser.add_argument("--method", help="neural, nearest_neighbour, pyvrp, ortools, or cpsat.")
    add_policy_options(parser)
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--out", type=Path, help="Write the result as JSON (also printed to stdout)."
    )
    output.add_argument(
        "--out-dir", type=Path, help="Create an isolated solution.json and run.json bundle."
    )
    args = parser.parse_args(argv)
    if (
        args.out_dir is not None
        and args.out_dir.exists()
        and (not args.out_dir.is_dir() or any(args.out_dir.iterdir()))
    ):
        parser.error("--out-dir must be empty; choose a new solve directory")
    method = args.method or (
        "neural" if args.checkpoint is not None or args.model is not None else "nearest_neighbour"
    )
    try:
        if args.model is not None and method != "neural":
            raise ValueError("--model requires --method neural")
        supplied = (
            load_instance(args.instance, problem=args.problem) if args.model is not None else None
        )
        policy = select_policy(args, [supplied] if supplied is not None else [])
        result = solve(
            supplied if supplied is not None else args.instance,
            problem=args.problem,
            method=method,
            checkpoint=policy.checkpoint,
            backend=policy.backend,
            device=args.device,
            seed=args.seed,
            max_runtime=args.max_runtime,
        )
        payload = result.to_dict()
        if policy.model:
            payload["metadata"].update(policy.metadata())
            payload["metadata"]["capacity"] = supplied.capacity if supplied else None
    except (ValueError, TypeError, OSError, ImportError, KeyError, RuntimeError) as error:
        parser.error(str(error))
    if args.out is not None:
        atomic_write_json(args.out, payload)
    if args.out_dir is not None:
        atomic_write_json(args.out_dir / "solution.json", payload)
        write_run(
            args.out_dir,
            kind="solve",
            problem=result.problem,
            seed=args.seed,
            backend=policy.backend if method == "neural" else method,
            config={
                "method": result.method,
                "instance": str(args.instance.resolve()),
                "checkpoint": str(policy.checkpoint.resolve()) if policy.checkpoint else None,
                **policy.metadata(),
                "solve_status": payload["status"],
                "sense": result.sense,
                "device": args.device,
            },
            metrics={
                "objective": result.objective,
                "bound": result.bound,
                "gap": result.gap,
                "runtime_s": result.runtime_s,
            },
            artifacts={"solution": "solution.json"},
            status="failed" if payload["status"] in {"invalid", "error"} else "complete",
        )
    print(json.dumps(payload, indent=2, allow_nan=False))
    return {"optimal": 0, "feasible": 0, "infeasible": 2, "unknown": 3, "invalid": 1, "error": 1}[
        payload["status"]
    ]


if __name__ == "__main__":
    raise SystemExit(main_cli())
