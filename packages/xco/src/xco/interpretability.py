"""Structural sparsity and per-decision interpretability of exported XCO rules."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .models import Scorer, Split
from .routing import Instance, load_instance
from .rule import Rule, load_rule
from .solve import Solution, _solution, routing_policy


@dataclass(frozen=True, slots=True)
class Complexity:
    concepts: int
    active_concepts: int
    concept_sparsity_pct: float
    nonzero_slopes: int
    slope_sparsity_pct: float
    split_concepts: int
    splits: int
    leaves: int
    nodes: int
    max_depth: int
    mean_leaf_depth: float


def _structure(model: Scorer) -> tuple[list[int], set[int]]:
    """Count tests on the root-to-leaf path, with depth zero for linear rules."""
    depths = [-1] * len(model.leaves)
    tests = set()

    def walk(node: Split | int, depth: int):
        if isinstance(node, Split):
            tests.add(node.column)
            walk(node.left, depth + 1)
            walk(node.right, depth + 1)
        elif 0 <= node < len(depths) and depths[node] == -1:
            depths[node] = depth
        else:
            raise ValueError("Expected a fitted XCO tree with distinct leaves")

    walk(model.root, 0)
    if -1 in depths:
        raise ValueError("Unreachable XCO leaf")
    return depths, tests


def model_complexity(model: Scorer | str | Path) -> Complexity:
    """Exact structural zeros. A split alone is enough to use a concept."""
    if isinstance(model, (str, Path)):
        model = load_rule(model)
    depths, tests = _structure(model)
    slopes = np.stack([leaf.weights for leaf in model.leaves])
    active = set(np.flatnonzero(np.any(slopes != 0, axis=0))) | tests
    width = len(model.names)
    nonzero = int(np.count_nonzero(slopes))
    leaves = len(depths)
    return Complexity(
        concepts=width,
        active_concepts=len(active),
        concept_sparsity_pct=100 * (width - len(active)) / width,
        nonzero_slopes=nonzero,
        slope_sparsity_pct=100 * (slopes.size - nonzero) / slopes.size,
        split_concepts=len(tests),
        splits=leaves - 1,
        leaves=leaves,
        nodes=2 * leaves - 1,
        max_depth=max(depths),
        mean_leaf_depth=sum(depths) / leaves,
    )


@dataclass(slots=True)
class DecisionCounts:
    """Add counts before taking ratios, so each decision in a panel gets one vote."""

    kinds: dict[str, int] = field(default_factory=dict)
    supporting: dict[str, int] = field(default_factory=dict)
    opposing: dict[str, int] = field(default_factory=dict)
    positive_bias: int = 0
    negative_bias: int = 0
    path_tests: int = 0

    def add(self, other: DecisionCounts) -> None:
        for dest, src in (
            (self.kinds, other.kinds),
            (self.supporting, other.supporting),
            (self.opposing, other.opposing),
        ):
            for k, v in src.items():
                dest[k] = dest.get(k, 0) + v
        self.positive_bias += other.positive_bias
        self.negative_bias += other.negative_bias
        self.path_tests += other.path_tests

    def summary(self) -> dict[str, int | float | None]:
        """MSX sizes are conditional on genuine trade-offs, never padded with zeros."""
        total = sum(self.kinds.values())
        count = self.kinds.get("msx", 0)
        plus = sum(self.supporting.values())
        minus = sum(self.opposing.values())
        bias = self.positive_bias + self.negative_bias
        return dict(
            decisions=total,
            single=self.kinds.get("single", 0),
            tie=self.kinds.get("tie", 0),
            dominance=self.kinds.get("dominance", 0),
            msx=count,
            msx_pct=100 * count / total if total else None,
            mean_msx_size=(plus + minus + bias) / count if count else None,
            mean_msx_concepts=(plus + minus) / count if count else None,
            mean_positive=(plus + self.positive_bias) / count if count else None,
            mean_negative=(minus + self.negative_bias) / count if count else None,
            msx_with_bias_pct=100 * bias / count if count else None,
            mean_winner_depth=self.path_tests / total if total else None,
        )


@dataclass(frozen=True, slots=True)
class Interpretation:
    solution: Solution
    model: Complexity
    counts: DecisionCounts

    def summary(self) -> dict[str, int | float | None]:
        return {**asdict(self.model), **self.counts.summary()}


def interpret(
    instance: Instance | Mapping[str, Any] | str | Path,
    rule: Rule | str | Path,
    *,
    stable_ranks: bool = False,
) -> Interpretation:
    """Profile the same single greedy trajectory as solve(..., explain=True)."""
    if isinstance(instance, (str, Path, Mapping)):
        instance = load_instance(instance)
    if not isinstance(rule, Rule):
        rule = load_rule(rule)
    policy = routing_policy(instance, rule, stable_ranks=stable_ranks)
    depths, _ = _structure(rule)
    counts = DecisionCounts()
    winners = []

    def observe(row, plus, minus):
        winners.append(row[policy.columns])
        for terms, tally in ((plus, counts.supporting), (minus, counts.opposing)):
            for index in terms:
                if index < len(rule.names):
                    name = rule.names[index]
                    tally[name] = tally.get(name, 0) + 1
        counts.positive_bias += int(len(rule.names) in plus)
        counts.negative_bias += int(len(rule.names) in minus)

    state, profile = policy.explain(instance, observe=observe)
    counts.kinds = dict(Counter(kind for _, _, kind in profile))
    if winners:
        counts.path_tests = sum(depths[i] for i in rule.apply(np.stack(winners)))
    return Interpretation(_solution(instance, state, profile), model_complexity(rule), counts)
