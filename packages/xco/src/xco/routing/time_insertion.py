"""Parallel, empty-start insertion for the 32/39-concept CVRPTW policies."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from .geometry import distance_scale
from .insertion import CVRPEmpty
from .vrptw import CVRPTW, Routes

TIME = (
    "start_frac",
    "end_frac",
    "window_width",
    "wait",
    "push",
    "slack",
    "consumed",
    "depot_delay",
    "positions",
    "own_slack",
    "suffix_slack",
    "append",
)
IMPACT = (
    "tw_self_impact",
    "tw_external_impact",
    "tw_incompatible",
    "tw_mean_detour",
    "tw_mean_push",
    "tw_regret",
    "tw_lost",
)


class CVRPTWEmpty(CVRPTW, CVRPEmpty):
    """Use CVRPTW's scheduled routes and CVRPEmpty's depot self-loop and lookahead."""

    concept_names: ClassVar[list[str]] = [*CVRPEmpty.concept_names, *TIME, *IMPACT]

    def starts(self, inst) -> list[Routes]:
        return [self.initial(inst)]

    def actions(self, inst, routes) -> np.ndarray:
        actions = super().actions(inst, routes)
        k, r, _ = actions.T
        existing = r < len(routes)
        count = np.bincount(k[existing], minlength=len(inst.D))
        # A new vehicle may compete only for a customer with no feasible insertion.
        return actions[existing | (count[k] == 0)]

    def concepts(self, inst, routes, A: np.ndarray) -> np.ndarray:
        if not len(A):
            return np.empty((0, len(self.concept_names)))
        k, r, e = A.T
        existing = r < len(routes)
        # A suppressed singleton is still the fallback for regret and opportunity
        # cost, but must never become the winner or the explanation's runner-up.
        fallback = np.unique(k[existing])
        virtual = np.column_stack(
            (fallback, np.full_like(fallback, len(routes)), np.zeros_like(fallback))
        )
        base = CVRPEmpty.concepts(self, inst, routes, np.vstack((A, virtual)))[: len(A)]
        feasible = np.zeros((len(inst.D), len(routes) + 1), dtype=bool)
        feasible[k, r] = existing
        base[:, self._col("fit_routes")] = np.minimum(self.CAP, feasible.sum(1)[k])

        arrival, start, push, slack = self._insert(inst, routes, A)
        delay = np.maximum(0.0, push)
        available = np.maximum(0.0, slack)
        own = np.maximum(0.0, inst.due[k] - start)
        remaining = np.maximum(0.0, available - delay)
        horizon = float(inst.due[0]) or 1.0
        scale = distance_scale(inst.D)
        options = np.bincount(k[existing], minlength=len(inst.D))[k]
        tails, heads, offset = self._edges(routes)
        edge = offset[r] + e
        wait_after = []
        for trip, (times, _) in zip(routes, routes.schedules, strict=True):
            nodes = np.array([0, *trip, 0])
            wait = np.maximum(
                0, np.diff(times) - inst.service[nodes[:-1]] - inst.D[nodes[:-1], nodes[1:]]
            )
            wait_after.extend(np.r_[wait[:0:-1].cumsum()[::-1], 0.0])
        absorbed = np.array([*wait_after, 0.0])[edge]
        temporal = np.column_stack(
            (
                inst.ready[k] / horizon,
                inst.due[k] / horizon,
                np.log1p((inst.due[k] - inst.ready[k]) / scale),
                np.log1p((start - arrival) / scale),
                np.log1p(delay / scale),
                np.log1p(np.minimum(own, remaining) / scale),
                delay / (scale + available),
                np.log1p(np.maximum(0.0, delay - absorbed) / scale),
                np.log1p(options),
                np.log1p(own / scale),
                np.log1p(remaining / scale),
                existing & (heads[edge] == 0),
            )
        )
        impact = np.zeros((len(k), len(IMPACT)))
        if self.need is None or not self.need.isdisjoint(IMPACT):
            next_start = np.concatenate([t[1:] for t, _ in routes.schedules] + [[0.0]])[edge]
            impact = _impact(
                inst,
                k,
                existing,
                tails[edge],
                heads[edge],
                start,
                delay,
                next_start + slack,
                scale,
                horizon,
            )
        return np.column_stack((base, temporal, impact))


def _impact(inst, k, existing, u, v, start, delay, latest, scale, horizon):
    """Effects on unrouted customers, insertion alternatives and predecessor slack."""
    a, b, s, D = inst.ready, inst.due, inst.service, inst.D
    left, ix = np.unique(k, return_inverse=True)
    rest = max(1, len(left) - 1)
    travel = D[np.ix_(left, left)]
    margin = b[left][None, :] - a[left, None] - travel
    gap = np.maximum(margin, margin.T)
    np.fill_diagonal(gap, 0)
    external = gap.sum(1) / (rest * horizon)
    # Can either ordering satisfy the two windows and return to the depot?
    tol = 1e-9 * horizon
    first = np.maximum(a[left], a[0] + s[0] + D[0, left])
    second = np.maximum(a[left][None, :], first[:, None] + s[left, None] + travel)
    order = (
        (first[:, None] <= b[left, None] + tol)
        & (second <= b[left] + tol)
        & (second + s[left] + D[left, 0] <= b[0] + tol)
    )
    conflict = ~(order | order.T)
    np.fill_diagonal(conflict, False)
    incompatible = conflict.sum(1) / rest

    detour = D[u, k] + D[k, v] - D[u, v]
    customers = k[existing]
    count = np.bincount(customers, minlength=len(a))

    def mean(z):
        return np.bincount(customers, weights=z[existing], minlength=len(a)) / np.maximum(1, count)

    choices = (detour + delay)[existing]
    order = np.lexsort((choices, customers))
    regret = np.zeros(len(a))
    many = count > 1
    best = (count.cumsum() - count)[many]
    regret[many] = choices[order[best + 1]] - choices[order[best]]
    before = np.minimum(b[u], latest - s[u] - D[u, v])
    after = np.minimum(b[u], np.minimum(b[k], latest - s[k] - D[k, v]) - s[u] - D[u, k])

    def logged(x):
        return np.log1p(np.maximum(0.0, x) / scale)

    return np.column_stack(
        (
            logged(start - a[k]),
            external[ix],
            incompatible[ix],
            logged(mean(detour)[k]),
            logged(mean(delay)[k]),
            logged(regret[k]),
            logged(before - after),
        )
    )
