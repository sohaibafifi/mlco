"""XCO capacitated vehicle routing with service windows.

Travel time equals distance. A vehicle leaves after depot service at its
earliest time and must return by closing. Random windows follow RouteFinder
(Liu et al. 2024) with a 4.6 depot horizon.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from .instance import TimeWindowInstance, make_instance
from .vrp import CVRP

H = 4.6


class Routes(list[list[int]]):
    """Routes with a cached schedule per route.

    Service starts include the departure and return depot. At every stop
    after departure, maxshift is the delay allowed by all remaining windows.
    """

    def __init__(self, routes, schedules):
        super().__init__(routes)
        self.schedules = schedules


class CVRPTW(CVRP):
    """Offer both directions and retain only time-feasible insertions.

    A candidate must meet its own deadline and impose at most the allowed
    delay at the following stop.
    """

    DIRECTED = True
    concept_names: ClassVar[list[str]] = [
        *CVRP.concept_names,
        "tw_start",  # ready time of k / H (when its window opens)
        "tw_end",  # due time of k / H (when its window closes)
        "options",  # k's feasible insertions into the open routes, capped (same for all of k's actions)
        "wait",  # waiting at k before its window opens / H
        "push",  # delay of the next node: of the rest of the route, or of the return to the depot / H
        "slack",  # least time margin left, at k or on the rest of the route / H
    ]

    def sample(self, rng: np.random.Generator) -> TimeWindowInstance:
        xy, demand = rng.random((self.n + 1, 2)), self._sample_demand(rng)
        service, width = rng.uniform(0.15, 0.18, self.n), rng.uniform(0.18, 0.2, self.n)
        d0 = np.linalg.norm(xy[1:] - xy[0], axis=1)
        ready = d0 + (H - service - width - 2 * d0) * rng.random(self.n)
        windows = np.vstack(([0.0, H], np.column_stack((ready, ready + width))))
        data = make_instance(
            "cvrptw",
            xy,
            demand=demand,
            capacity=self.Q,
            time_windows=windows,
            service_time=np.r_[0.0, service],
        )
        assert isinstance(data, TimeWindowInstance)
        return data

    def schedule(self, inst: TimeWindowInstance, r) -> tuple[np.ndarray, np.ndarray]:
        """(start, maxshift) of route r from scratch: forward, then backward
        (maxshift_i = min(due_i - start_i, wait_next + maxshift_next))."""
        s, D, nodes = inst.service, inst.D, [0, *r, 0]
        start = [inst.ready[0]]
        for p in range(1, len(nodes)):
            start.append(
                max(start[-1] + s[nodes[p - 1]] + D[nodes[p - 1], nodes[p]], inst.ready[nodes[p]])
            )
        ms = [inst.due[0] - start[-1]]
        for p in range(len(nodes) - 2, 0, -1):
            wait = start[p + 1] - (start[p] + s[nodes[p]] + D[nodes[p], nodes[p + 1]])
            ms.append(min(inst.due[nodes[p]] - start[p], wait + ms[-1]))
        return np.array(start), np.array(ms[::-1])

    def _with(self, inst: TimeWindowInstance, routes) -> Routes:
        return Routes(routes, [self.schedule(inst, r) for r in routes])

    @staticmethod
    def _tolerance(inst) -> float:
        return 1e-9 * max(1.0, float(inst.D.max()), float(inst.due.max()))

    def initial(self, inst) -> Routes:
        # Every customer can open a new route. This also guarantees a valid first seed.
        arrival = inst.ready[0] + inst.service[0] + inst.D[0, 1:]
        start = np.maximum(arrival, inst.ready[1:])
        back = start + inst.service[1:] + inst.D[1:, 0]
        tol = self._tolerance(inst)
        if np.any(start > inst.due[1:] + tol) or np.any(back > inst.due[0] + tol):
            raise ValueError("XCO requires each customer to be feasible on a route of its own")
        return self._with(inst, super().initial(inst))

    def starts(self, inst) -> list[Routes]:
        return [self._with(inst, s) for s in super().starts(inst)]

    def step(self, inst, routes, a) -> Routes:
        """Keep the cached schedules of all unchanged routes."""
        new = super().step(inst, routes, a)
        route = int(a[1])
        schedules = list(routes.schedules)
        schedules[route : route + 1] = [self.schedule(inst, new[route])]
        return Routes(new, schedules)

    def _insert(self, inst, routes: Routes, A):
        """Compute arrival, service start, induced delay and allowable delay."""
        K, R, E = A.T
        a, b, off = self._edges(routes)
        sched = routes.schedules
        # edge-aligned with _edges(), the depot self-loop represents a new route
        tail = np.concatenate([st[:-1] for st, _ in sched] + [[inst.ready[0]]])
        head = np.concatenate([st[1:] for st, _ in sched] + [[0.0]])
        shift = np.concatenate([ms for _, ms in sched] + [[inst.due[0]]])
        i = off[R] + E
        u, v = a[i], b[i]
        arrive = tail[i] + inst.service[u] + inst.D[u, K]
        tk = np.maximum(arrive, inst.ready[K])
        push = np.maximum(tk + inst.service[K] + inst.D[K, v], inst.ready[v]) - head[i]
        return arrive, tk, push, shift[i]

    def actions(self, inst, routes) -> np.ndarray:
        A = super().actions(inst, routes)
        _, tk, push, ms = self._insert(inst, routes, A)
        tol = self._tolerance(inst)
        return A[(tk <= inst.due[A[:, 0]] + tol) & (push <= ms + tol)]

    def concepts(self, inst, routes, A: np.ndarray) -> np.ndarray:
        if not len(A):
            return np.empty((0, len(self.concept_names)))
        horizon = float(inst.due[0]) or 1.0
        arrive, tk, push, ms = self._insert(inst, routes, A)
        K = A[:, 0]
        options = np.bincount(K[A[:, 1] < len(routes)], minlength=len(inst.D))[K]
        return np.column_stack(
            [
                super().concepts(inst, routes, A),
                inst.ready[K] / horizon,
                inst.due[K] / horizon,
                np.minimum(options, self.CAP),
                (tk - arrive) / horizon,
                push / horizon,
                np.minimum(inst.due[K] - tk, ms - push) / horizon,
            ]
        )
