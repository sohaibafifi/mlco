"""Apply a portable rule and independently check the complete routes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from .policy import XCOPolicy
from .routing import (
    CONSTRUCTIONS,
    CVRP,
    CVRPTW,
    TSP,
    Instance,
    TimeWindowInstance,
    TSPInsertion,
    TSPInstance,
    load_instance,
)
from .rule import Rule, load_rule


@dataclass(frozen=True, slots=True)
class Solution:
    """Routes exclude the implicit legs to and from node zero."""

    routes: list[list[int]]
    objective: float
    explanations: list[tuple[int, int, str]] | None = None


def routing_policy(instance: Instance, rule: Rule, *, stable_ranks: bool = False) -> XCOPolicy:
    """Bind the construction recorded in the rule to a compatible problem."""
    constructor = CONSTRUCTIONS.get(rule.construction)
    if constructor is None:
        raise ValueError(f"Unsupported XCO construction: {rule.construction!r}")
    n = len(instance.xy)
    if isinstance(instance, TSPInstance) and issubclass(constructor, TSP):
        problem = constructor(n)
        if isinstance(problem, TSPInsertion):
            problem.stable_ranks = stable_ranks or problem.stable_ranks
    elif (
        not isinstance(instance, TSPInstance)
        and issubclass(constructor, CVRP)
        and (issubclass(constructor, CVRPTW) == isinstance(instance, TimeWindowInstance))
    ):
        problem = constructor(n - 1, instance.Q)
        problem.need = set(rule.names) | {"tour_dist", "delta"}
    else:
        raise ValueError(f"XCO construction {rule.construction!r} does not match the instance")
    return XCOPolicy(problem, rule)


def validate_routes(instance: Instance, routes: list[list[int]]) -> float:
    """Check coverage, load, deadlines and return to depot. Return the recomputed cost."""
    if isinstance(instance, TSPInstance) and len(routes) != 1:
        raise ValueError("TSP requires a single cycle")
    customers = [i for route in routes for i in route]
    if not all(routes) or sorted(customers) != list(range(1, len(instance.xy))):
        raise ValueError("Routes must cover each customer exactly once")
    objective = 0.0
    for route in routes:
        if not isinstance(instance, TSPInstance):
            tolerance = 1e-9 * max(1.0, instance.Q)
            if math.fsum(instance.demand[route]) > instance.Q + tolerance:
                raise ValueError("Route exceeds vehicle capacity")
        legs = [0, *route, 0]
        if isinstance(instance, TimeWindowInstance):
            tolerance = 1e-9 * max(1.0, float(instance.D.max()), float(instance.due.max()))
            time = instance.ready[0]
            for i, j in pairwise(legs):
                arrival = time + instance.service[i] + instance.D[i, j]
                time = max(arrival, instance.ready[j])
                if time > instance.due[j] + tolerance:
                    raise ValueError(f"Time window missed at node {j}")
        objective += sum(float(instance.D[i, j]) for i, j in pairwise(legs))
    return objective


def solve(
    instance: Instance | Mapping[str, Any] | str | Path,
    rule: Rule | str | Path,
    *,
    explain: bool = False,
    backend: str = "python",
) -> Solution:
    """Run one greedy construction. Pass a loaded rule to reuse it across instances."""
    if isinstance(instance, (str, Path, Mapping)):
        instance = load_instance(instance)
    if backend == "native":
        from . import native

        result = native.load_rule(rule).solve(native.prepare(instance))
        routes = result.routes
        objective = validate_routes(instance, routes)
        if not math.isclose(objective, result.objective, rel_tol=1e-12, abs_tol=1e-10):
            raise ValueError("Native objective does not match the returned routes")
        if not explain:
            return Solution(routes, objective)
        # Explanations are an independent reference replay, never a fallback solution.
        model = rule if isinstance(rule, Rule) else load_rule(rule)
        state, profile = routing_policy(instance, model, stable_ranks=True).explain(instance)
        if _solution(instance, state, profile).routes != routes:
            raise ValueError("Explanation replay changed the native route")
        return Solution(routes, objective, profile)
    if backend != "python":
        raise ValueError(f"Unknown inference backend: {backend!r}")
    if not isinstance(rule, Rule):
        rule = load_rule(rule)
    policy = routing_policy(instance, rule)
    profile = None
    if explain:
        state, profile = policy.explain(instance)
    else:
        state = policy.solve(instance)
    return _solution(instance, state, profile)


def _solution(instance: Instance, state, profile) -> Solution:
    routes = [state[1:]] if isinstance(instance, TSPInstance) else list(state)
    return Solution(routes, validate_routes(instance, routes), profile)
