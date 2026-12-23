"""Deterministic single-pass controls. They never receive or modify a learned solution."""

from __future__ import annotations

import numpy as np

import xco
from xco.routing import CVRPInstance, TimeWindowInstance

CONTROLS = {
    "tsp": ("farthest", "regret"),
    "cvrp": ("farthest", "regret", "cw", "generalized"),
    "vrptw": ("farthest", "regret", "regret3"),
}


def savings(inst: CVRPInstance, *, generalized: bool, stable: bool = False) -> list[list[int]]:
    """Parallel savings with one static ordering, including all capacity-compatible pairs."""
    solver = xco.CVRPMerge(len(inst.D) - 1, inst.Q)
    routes = solver.initial(inst)
    # ends[i] is the other endpoint of i's route, or zero if i is internal.
    ends = list(range(len(inst.D)))
    load = inst.demand.tolist()
    pairs = solver.actions(inst, routes)
    i, j = pairs.T
    # The native reference uses left-to-right float64 reductions and no BLAS.
    mean = np.cumsum(inst.D)[-1] / inst.D.size if stable else inst.D.mean()
    d = inst.D / (2 * mean or 1.0)
    link = d[i, j]
    saving = d[0, i] + d[0, j] - link
    gap = abs(d[0, i] - d[0, j])
    if stable:
        scores = saving - 0.4 * link + 0.4 * gap if generalized else saving
    else:
        weights = [1.0, -0.4, 0.4] if generalized else [1.0, 0.0, 0.0]
        scores = np.stack([saving, link, gap]).T @ np.array(weights)
    for i, j in pairs[np.lexsort((saving, scores))[::-1]].tolist():
        a, b = ends[i], ends[j]
        if a == 0 or b == 0 or a == j or load[i] + load[j] > inst.Q + 1e-9:
            continue
        routes = solver.step(inst, routes, (i, j))
        ends[i] = ends[j] = 0
        ends[a], ends[b] = b, a
        load[a] = load[b] = load[i] + load[j]
    return routes


def _seeds(inst: TimeWindowInstance) -> list[int]:
    """One greedy incompatibility clique; farthest additions up to the load bound."""
    d, q, travel = inst.demand, inst.Q, inst.D
    a, b, service = inst.ready, inst.due, inst.service
    first = np.maximum(a, travel[0])
    second = np.maximum(first[:, None] + service[:, None] + travel, a[None, :])
    ok = (second <= b + 1e-8) & (second + service + travel[0] <= b[0] + 1e-8)
    ok &= d[:, None] + d[None, :] <= q
    incompatible = ~(ok | ok.T)
    np.fill_diagonal(incompatible, False)
    customers = list(range(1, len(d)))
    remaining = customers
    seeds = []
    while remaining:
        count = incompatible[:, remaining].sum(axis=1)
        client = max(remaining, key=lambda i, count=count: (count[i], travel[0, i], -i))
        seeds.append(client)
        remaining = [i for i in remaining if incompatible[client, i]]
    left = [i for i in customers if i not in seeds]
    while len(seeds) < int(np.ceil(d.sum() / q)):
        client = max(left, key=lambda i: (travel[i, seeds].min(), travel[0, i], -i))
        seeds.append(client)
        left.remove(client)
    return seeds


def regret3(inst: TimeWindowInstance, limit: int | None) -> list[list[int]]:
    """Parallel regret-3 with the historical incompatibility and capacity seeds."""
    n = len(inst.D) - 1
    solver = xco.CVRPTWEmpty(n, inst.Q)
    routes = solver._with(inst, [[i] for i in _seeds(inst)])
    penalty = (n + (limit or n)) * inst.D.max() + 1
    for _ in range(n - len(routes)):
        moves = solver.actions(inst, routes)
        clients, inverse = np.unique(moves[:, 0], return_inverse=True)
        cost = np.full((len(clients), len(routes) + 3), np.inf)
        cost[:, len(routes) :] = (penalty + 2 * inst.D[0, clients])[:, None]
        existing = moves[:, 1] < len(routes)
        k, r, e = moves[existing].T
        tails, heads, start = solver._edges(routes)
        edge = start[r] + e
        u, v = tails[edge], heads[edge]
        delta = inst.D[u, k] + inst.D[k, v] - inst.D[u, v]
        np.minimum.at(cost, (inverse[existing], r), delta)
        best = np.sort(cost, axis=1)[:, :3]
        regret = (best[:, 1:] - best[:, :1]).sum(1)
        idx = (
            np.lexsort((clients, best[:, 0], -regret))[0]
            if regret.max() > 0
            else np.argmax(inst.D[0, clients])
        )
        route = int(cost[idx].argmin())
        position = 0
        if route < len(routes):
            same = (k == clients[idx]) & (r == route)
            position = int(e[same][np.argmin(delta[same])])
        routes = solver.step(inst, routes, (clients[idx], route, position))
    return list(routes)
