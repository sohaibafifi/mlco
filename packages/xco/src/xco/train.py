"""Single-start derivative-free fitting of standard XCO construction rules."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .core import rollout
from .models import Leaf, Linear, ModelTree, Split
from .optim import OPTIMIZERS, cma_mean, paired_dfo
from .policy import XCOPolicy
from .routing import CONSTRUCTIONS, CVRPTW


def _structure(names: list[str], kind: str) -> tuple[Linear | ModelTree, int]:
    """Optional fixed context tree. Splits must never reintroduce a removed concept."""
    if kind == "linear":
        return Linear(names), 1
    model = ModelTree(names)
    # Opening and insertion have different cost scales. Progress is available
    # on all standard constructions and partitions early vs late decisions.
    contexts = [name for name in ("new_route", "progress") if name in names]
    if not contexts:
        return model, 1
    if len(contexts) == 1:
        model.root = Split(names.index(contexts[0]), 0.5, 0, 1)
        return model, 2
    phase = names.index("progress")
    model.root = Split(
        names.index("new_route"), 0.5, Split(phase, 0.5, 0, 1), Split(phase, 0.5, 2, 3)
    )
    return model, 4


def _paired_gap(plus: np.ndarray, minus: np.ndarray) -> np.ndarray:
    """Each row holds (fleet, distance). A fleet win dominates any distance loss."""
    fleet = minus[:, 0] - plus[:, 0]
    distance = (minus[:, 1] - plus[:, 1]) / np.maximum(minus[:, 1] + plus[:, 1], 1e-12)
    return np.where(fleet != 0, fleet, distance)


def _loss(totals: np.ndarray) -> np.ndarray:
    """Rank a shared batch by total vehicles, then total distance, preserving ties."""
    fleet, distance = totals.T
    return fleet + (distance - distance.min()) / (1 + np.ptp(distance))


def train(
    construction: str,
    *,
    kind: str = "linear",
    concepts: Sequence[str] | None = None,
    size: int = 10,
    instances: int = 32,
    iters: int = 2,
    seed: int = 0,
    optimizer: str = "paired-dfo",
    batch: int = 8,
) -> Linear | ModelTree:
    """Fit logits from complete greedy routes. Calibration needs no expert labels."""
    if construction == "cvrptw_empty":
        raise ValueError("Use train_vrptw() for empty-start CVRPTW training")
    if construction == "cvrp_empty":
        raise ValueError("Use train_insertion() for empty-start CVRP50 training")
    if construction not in CONSTRUCTIONS or kind not in ("linear", "mtree_linear"):
        raise ValueError("Unknown XCO construction or scorer")
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Choose an optimizer from {OPTIMIZERS}")
    if size < 4 or min(instances, iters, batch) < 1 or seed < 0:
        raise ValueError("Use size >= 4, positive instances, iters and batch, and nonnegative seed")
    problem = CONSTRUCTIONS[construction](size)
    names = list(problem.concept_names if concepts is None else concepts)
    if not names or len(set(names)) != len(names) or not set(names).issubset(problem.concept_names):
        raise ValueError(f"Choose distinct concepts from {problem.concept_names}")
    model, leaves = _structure(names, kind)
    policy = XCOPolicy(problem, model)
    calibration, cases, noise = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    ]
    rows = []
    for _ in range(instances):
        rollout(
            problem,
            problem.sample(calibration),
            problem.baseline_score,
            observe=lambda x, _: rows.append(x[:, policy.columns]),
        )
    X = np.vstack(rows)
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale == 0] = 1.0

    # An intercept is identifiable only when comparing actions in different leaves.
    width = len(names) + int(leaves > 1)
    dimension = leaves * width
    fleet_first = isinstance(problem, CVRPTW)

    def install(values: np.ndarray) -> None:
        model.leaves = [
            Leaf(mean, scale, row[: len(names)], float(row[-1]) if leaves > 1 else 0.0)
            for row in values.reshape(leaves, width)
        ]

    def evaluate(values: np.ndarray, instance) -> tuple[int, float]:
        install(values)
        state = policy.solve(instance, starts=1)
        return len(state) if fleet_first else 0, problem.cost(instance, state)

    if optimizer == "cma-es":

        def generation(step: int, candidates: np.ndarray) -> np.ndarray:
            shared = [problem.sample(cases) for _ in range(batch)]
            totals = [
                np.sum([evaluate(params, case) for case in shared], axis=0) for params in candidates
            ]
            return _loss(np.asarray(totals))

        final = cma_mean(generation, dimension=dimension, steps=iters, sigma=0.125, rng=noise)
    else:

        def matched(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
            plus, minus = np.empty((2, batch, 2))
            for i, (a, b) in enumerate(zip(positive, negative, strict=True)):
                case = problem.sample(cases)
                plus[i] = evaluate(a, case)
                minus[i] = evaluate(b, case)
            return _paired_gap(plus, minus)

        final = paired_dfo(
            matched,
            steps=iters,
            batch=batch,
            rng=noise,
            leaves=leaves,
            vocabulary=len(problem.concept_names) + 1,
            columns=policy.columns + ([len(problem.concept_names)] if leaves > 1 else []),
        )
    install(final)
    return model
