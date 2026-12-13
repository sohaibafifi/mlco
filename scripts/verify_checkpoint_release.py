#!/usr/bin/env python3
"""Run portable CPU inference checks on staged checkpoint release bundles.

Each model directory contains release.json describing its loader, environment,
architecture and checkpoint filename. This verifier checks basic compatibility
and route feasibility. It does not establish model quality or full-size scaling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

SMOKE_SEED = 20261110
SCHEMA = "mlco-checkpoint-validation/v1"


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def _checkpoint(directory: Path, record: dict[str, Any]) -> Path:
    name = record["checkpoint"]
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("Checkpoint must be a plain filename in its model directory")
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Checkpoint must be a regular file: {name}")
    return path


def _finite_weights(state: dict[str, Any]) -> int:
    import torch

    if not state:
        raise ValueError("Empty model state dictionary")
    count = 0
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Non-tensor model state: {name}")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"Non-finite model state: {name}")
        count += value.numel()
    return count


def _tensor_digest(state: dict[str, Any], expected: str | None) -> str:
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        h.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        h.update(tensor.numpy().tobytes())
    actual = h.hexdigest()
    if expected is not None and actual != expected:
        raise ValueError("Checkpoint tensors differ from the recorded source tensor digest")
    return actual


def _input_digest(data: dict[str, Any]) -> str:
    import numpy as np

    h = hashlib.sha256()
    for key in sorted(data):
        value = np.ascontiguousarray(data[key])
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def _routing_checks(
    directory: Path,
    record: dict[str, Any],
    data: dict[str, Any],
    *,
    backend: str,
) -> dict[str, Any]:
    from neuro_co.problems.instances import RoutingInstance
    from neuro_co.problems.solve import solve

    problem = record["problem"]
    capacity = record.get("environment", {}).get("capacity")
    if problem == "cvrp" and capacity is None:
        raise ValueError("CVRP release metadata must specify its training capacity")
    costs = []
    for index in range(len(data["coords"])):
        kwargs = {}
        if problem == "cvrp":
            kwargs = {"demand": data["demand"][index], "capacity": float(capacity)}
        instance = RoutingInstance(problem=problem, coords=data["coords"][index], **kwargs)
        result = solve(
            instance,
            checkpoint=_checkpoint(directory, record),
            backend=backend,
            device="cpu",
            seed=SMOKE_SEED,
        )
        if not result.feasible or result.validation is None or not result.validation.feasible:
            raise RuntimeError(f"Independent route validation failed for {record['id']}")
        if result.objective is None or not math.isfinite(result.objective):
            raise RuntimeError("Independent route validation returned a non-finite objective")
        costs.append(float(result.objective))
    return {
        "independent_route_validation": "pass",
        "independently_validated_instances": len(costs),
        "independent_euclidean_costs": costs,
    }


def _torch(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    import torch

    from neuro_co.core.factory import make_env, make_model
    from neuro_co.core.inference import greedy_rollout_actions

    payload = torch.load(_checkpoint(directory, record), map_location="cpu", weights_only=True)
    weights = payload["model"]
    count = _finite_weights(weights)
    digest = _tensor_digest(weights, record.get("expected_tensor_sha256"))
    arch = record["architecture"]
    if payload.get("arch") != arch:
        raise ValueError("Exported architecture differs from release metadata")
    env = make_env(record["problem"], size=record["size"], **record.get("environment", {}))
    model = make_model(env, **arch)
    model.load_state_dict(weights, strict=True)
    state = env.reset(batch_size=2, generator=torch.Generator().manual_seed(SMOKE_SEED))
    actions = greedy_rollout_actions(model, env, state)
    result = {
        "strict_model_load": "pass",
        "finite_weight_values": "pass",
        "state_tensor_elements": count,
        "tensor_sha256": digest,
        "greedy_rollout_completion": "pass",
        "instances": 2,
        "size": record["size"],
        "seed": SMOKE_SEED,
        "decoded_action_counts": (actions >= 0).sum(dim=1).tolist(),
        "torch_version": str(torch.__version__),
    }
    config_path = directory / "config.json"
    if config_path.is_file():
        saved = _json(config_path)
        if saved.get("schema") == "neuro-co-training/v1":
            from neuro_co.cli.training import TrainingConfig, initial_weights, make_trainer

            config = TrainingConfig(**saved["training"])
            trainer = make_trainer(config, "torch", "cpu", initial_weights(config))
            step = trainer.load(_checkpoint(directory, record), resume=False)
            if step != record["selected_step"]:
                raise ValueError(
                    "Shared-protocol loader step differs from selected checkpoint step"
                )
            result.update(shared_protocol_load="pass", checkpoint_step=int(step))
    if record["problem"] in {"tsp", "cvrp"}:
        data = {"coords": state.coords.detach().cpu().numpy()}
        if record["problem"] == "cvrp":
            data["demand"] = state.demand.detach().cpu().numpy()
        result["input_sha256"] = _input_digest(data)
        result.update(_routing_checks(directory, record, data, backend="torch"))
    return result


def _jax(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    import jax
    import numpy as np

    from neuro_co.cli.training import TrainingConfig, batch, initial_weights, make_trainer

    saved = _json(directory / "config.json")
    config = TrainingConfig(**saved["training"])
    if config.problem != record["problem"] or config.size != record["size"]:
        raise ValueError("JAX configuration differs from release metadata")
    if config.problem == "cvrp" and config.capacity != record["environment"]["capacity"]:
        raise ValueError("JAX capacity differs from release metadata")
    trainer = make_trainer(config, "jax", "cpu", initial_weights(config))
    step = trainer.load(_checkpoint(directory, record))
    if "selected_step" in record and step != record["selected_step"]:
        raise ValueError("JAX loader step differs from selected checkpoint step")
    if not all(
        bool(np.isfinite(np.asarray(leaf)).all()) for leaf in jax.tree.leaves(trainer.state.params)
    ):
        raise ValueError("Non-finite JAX model weights")
    data = {key: value[:2] for key, value in batch(config, "test").items()}
    costs = trainer.evaluate(data)
    if costs.shape != (2,) or not np.isfinite(costs).all():
        raise RuntimeError("JAX inference returned invalid costs")
    result = {
        "checkpoint_load": "pass",
        "finite_weight_values": "pass",
        "greedy_inference": "pass",
        "instances": 2,
        "size": config.size,
        "seed": config.test_seed,
        "input_stream": "first two instances from saved test stream",
        "input_sha256": _input_digest(data),
        "checkpoint_step": int(step),
        "greedy_costs": costs.tolist(),
        "jax_version": jax.__version__,
    }
    result.update(_routing_checks(directory, record, data, backend="jax"))
    return result


def _scale(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    import torch

    from neuro_co.scale.cli import _build_policy, _make_instances, _partition_fn
    from neuro_co.scale.eval import evaluate_policy

    payload = torch.load(_checkpoint(directory, record), map_location="cpu", weights_only=True)
    config = payload["config"]
    weights = payload["state_dict"]
    count = _finite_weights(weights)
    digest = _tensor_digest(weights, record.get("expected_tensor_sha256"))
    policy = _build_policy(
        config["encoder"],
        hidden_dim=config["hidden_dim"],
        layers=config["layers"],
        heads=config["heads"],
        neighbor_span=config.get("neighbor_span", 0),
        reanchor=config.get("reanchor", False),
    )
    policy.load_state_dict(weights, strict=True)
    policy.to("cpu")
    capacity = record.get("environment", {}).get("capacity", config.get("capacity"))
    if capacity is None:
        raise ValueError("Scale release metadata must specify capacity")
    if "capacity" in config and float(config["capacity"]) != float(capacity):
        raise ValueError("Scale capacity differs from release metadata")
    size = record.get("smoke_size", 20)
    instances = _make_instances(config["problem"], size, 1, SMOKE_SEED, capacity=float(capacity))
    partition = _partition_fn(
        config["method"],
        max_customers=config["max_customers"],
        capacity_fraction=config.get("capacity_fraction", 0.95),
    )
    evaluation = evaluate_policy(policy, instances, partition)
    if evaluation.feasible_rate != 1.0 or not math.isfinite(evaluation.mean_cost):
        raise RuntimeError("Scale policy failed independent solution feasibility check")
    return {
        "strict_model_load": "pass",
        "finite_weight_values": "pass",
        "state_tensor_elements": count,
        "tensor_sha256": digest,
        "independent_solution_feasibility": "pass",
        "feasible_rate": evaluation.feasible_rate,
        "greedy_costs": list(evaluation.costs),
        "instances": 1,
        "size": size,
        "training_size": config["size"],
        "seed": SMOKE_SEED,
        "capacity": float(capacity),
        "scope": "small-instance inference smoke check; no full-size benchmark claim",
        "torch_version": str(torch.__version__),
    }


def verify_model(directory: Path, *, write: bool = False) -> dict[str, Any]:
    record = _json(directory / "release.json")
    runner = {"torch": _torch, "jax": _jax, "scale": _scale}.get(record.get("kind"))
    if runner is None:
        raise ValueError("Unknown checkpoint loader kind")
    checks = runner(directory, record)
    report = {
        "schema": SCHEMA,
        "model_id": record["id"],
        "status": "pass",
        "device": "cpu",
        "python_version": platform.python_version(),
        "checks": checks,
        "limits": "Basic loader and inference compatibility only; no convergence or quality claim.",
    }
    if write:
        (directory / "validation.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-root", type=Path, required=True)
    parser.add_argument(
        "--write", action="store_true", help="Write deterministic per-model validation.json"
    )
    args = parser.parse_args(argv)
    paths = sorted(args.payload_root.glob("*/models/*/release.json"))
    if not paths:
        parser.error("No bundle/models/*/release.json metadata found")
    count = 0
    for path in paths:
        try:
            report = verify_model(path.parent, write=args.write)
        except Exception as exc:
            print(
                f"FAIL {path.parent.name}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True
            )
            return 1
        count += 1
        print(f"PASS {report['model_id']}", flush=True)
    print(json.dumps({"status": "pass", "models_verified": count}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
