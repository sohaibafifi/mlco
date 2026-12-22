"""Fit XCO on synthetic instances with heuristic reference solutions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import trpo
from .core import dataset
from .models import Linear, ModelTree
from .routing import CONSTRUCTIONS


def train(
    construction: str,
    *,
    kind: str = "linear",
    concepts: Sequence[str] | None = None,
    size: int = 10,
    instances: int = 32,
    iters: int = 2,
    seed: int = 0,
) -> Linear | ModelTree:
    """Learn by imitation (iters=0) or train logits with fixed splits using TRPO."""
    if construction == "cvrp_empty":
        raise ValueError("Use train_insertion() for empty-start CVRP50 training")
    if construction not in CONSTRUCTIONS or kind not in ("linear", "mtree_linear"):
        raise ValueError("Unknown XCO construction or scorer")
    if size < 4 or instances < 1 or iters < 0 or seed < 0:
        raise ValueError("Use size >= 4, positive instances and nonnegative iters and seed")
    problem = CONSTRUCTIONS[construction](size)
    names = list(problem.concept_names if concepts is None else concepts)
    if not names or len(set(names)) != len(names) or not set(names).issubset(problem.concept_names):
        raise ValueError(f"Choose distinct concepts from {problem.concept_names}")
    columns = [problem.concept_names.index(name) for name in names]
    rng = np.random.default_rng(seed)
    samples = [problem.sample(rng) for _ in range(instances)]
    references = [problem.baseline(inst) for inst in samples]
    follow = np.random.default_rng(1000 + seed)
    X, y, _ = dataset(problem, samples, references, lambda rows: follow.random(len(rows)))
    X = X[:, columns]
    tree = ModelTree(names).fit(X, y) if kind == "mtree_linear" else None
    if not iters:
        return tree or Linear(names).fit(X, y)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    return trpo.fit(
        [problem], names, columns, X.mean(axis=0), scale, seed=2000 + seed, tree=tree, iters=iters
    )
