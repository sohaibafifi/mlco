"""Common neural policy selection for solve and benchmark."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from neuro_co.problems import RoutingInstance

    from .models import ResolvedModel


def add_policy_options(parser: argparse.ArgumentParser) -> None:
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--ckpt", "--ckpt-path", dest="checkpoint", type=Path)
    policy.add_argument(
        "--model", help="Pretrained model name or alias from 'neuroco models list'."
    )
    parser.add_argument("--source", type=Path, help="Local archive directory for --model.")
    parser.add_argument("--cache-dir", type=Path, help="Model cache root for --model.")
    parser.add_argument(
        "--allow-capacity-mismatch",
        action="store_true",
        help="Evaluate a catalogue model at a different CVRP capacity, keeping the input capacity.",
    )
    parser.add_argument(
        "--backend", choices=["torch", "jax"], help="Default: catalogue backend or torch."
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-runtime",
        type=float,
        default=5.0,
        help="Search budget per heuristic/classical call in seconds. Neural inference runs to completion.",
    )


@dataclass(frozen=True)
class Policy:
    checkpoint: Path | None
    backend: str
    model: ResolvedModel | None = None

    def metadata(self) -> dict[str, Any]:
        if self.model is None:
            return {}
        return {
            "model": self.model.name,
            "model_tag": self.model.tag,
            "training_size": self.model.size,
            "training_capacity": self.model.capacity,
            "checkpoint_sha256": self.model.sha256,
        }


def select_policy(args: argparse.Namespace, instances: Iterable[RoutingInstance]) -> Policy:
    """Check all cases before installing a catalogue pack or starting a campaign."""
    if args.model is None:
        if args.source is not None or args.cache_dir is not None or args.allow_capacity_mismatch:
            raise ValueError("--source, --cache-dir and --allow-capacity-mismatch require --model")
        return Policy(args.checkpoint, args.backend or "torch")

    from .models import model_info, resolve_model

    info = model_info(args.model)
    if not info.solve_supported:
        raise ValueError(
            f"{info.name} does not support neural solve. See 'neuroco models list --solve-only'."
        )
    if args.backend and args.backend != info.backend:
        raise ValueError(f"{info.name} requires --backend {info.backend}")
    for instance in instances:
        if info.problem != instance.problem:
            raise ValueError(f"Model {info.name} expects {info.problem}, got {instance.problem}")
        if instance.cost_matrix is not None:
            raise ValueError("Coordinate neural policies do not support explicit distance matrices")
        if info.capacity != instance.capacity and not args.allow_capacity_mismatch:
            raise ValueError(
                f"Model {info.name} was trained at capacity {info.capacity}, got {instance.capacity}. "
                "Use --allow-capacity-mismatch to keep the instance capacity for this comparison."
            )
    model = resolve_model(info.name, source=args.source, cache_dir=args.cache_dir)
    return Policy(model.checkpoint, model.backend, model)
