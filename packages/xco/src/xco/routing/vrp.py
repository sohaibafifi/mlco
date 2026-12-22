"""XCO customer insertion and route merging for capacitated vehicle routing.

Node zero is the depot. A solution is a list of customer lists with depot legs
implicit. A new route is an insertion into the depot's self-loop.
"""

from __future__ import annotations

from itertools import pairwise
from typing import ClassVar

import numpy as np

from ..core import lexicographic, rollout
from .geometry import crossings, distance_scale
from .instance import CVRPInstance, make_instance

CAPACITY_BY_SIZE = {10: 20.0, 20: 30.0, 50: 40.0, 100: 50.0}


def instance(xy, demand, Q) -> CVRPInstance:
    data = make_instance("cvrp", xy, demand=demand, capacity=Q)
    assert isinstance(data, CVRPInstance)
    return data


def _load_limit(capacity: float) -> float:
    # Match validate_routes when decimal inputs sum to a few ulps above capacity.
    return capacity + 1e-9 * max(1.0, capacity)


def _ranks(groups: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Stable zero-based rank of each value within its group."""
    order = np.lexsort((values, groups))
    first = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1]
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)]))
    return rank


def _end_potential(inst, routes, actions, left, load) -> np.ndarray:
    """Change in the best saving from appending another customer at either route end.

    Compare exactly the same remaining customers before and after the insertion.
    The extra depot pair represents a new route, whose initial saving is zero.
    """
    distance, demand = inst.D, inst.demand
    savings = distance[0, :, None] + distance[0, left] - distance[:, left]
    first = np.array([route[0] for route in routes] + [0])
    last = np.array([route[-1] for route in routes] + [0])
    lengths = np.array([len(route) for route in routes] + [0])
    result = np.empty(len(actions))

    # Bound temporary matrices to a block of candidates by remaining customers.
    for start in range(0, len(actions), 512):
        block = slice(start, start + 512)
        customer, route, position = actions[block].T
        available = (_load_limit(inst.Q) - load[route])[:, None]
        other = left != customer[:, None]
        before = np.maximum(savings[first[route]], savings[last[route]])
        old = np.where(other & (demand[left] <= available), before, 0).max(1)

        new_first = np.where(position == 0, customer, first[route])
        new_last = np.where(position == lengths[route], customer, last[route])
        after = np.maximum(savings[new_first], savings[new_last])
        remaining = available - demand[customer, None]
        new = np.where(other & (demand[left] <= remaining), after, 0).max(1)
        result[block] = new - old
    return result


def _contested_demand(demand, left, best, customers, routes) -> np.ndarray:
    """Demand of other customers whose cheapest insertion uses the same route."""
    preferred = np.full(len(demand), -1)
    preferred[left] = np.argmin(best[left], axis=1)
    total = np.bincount(preferred[left], weights=demand[left], minlength=best.shape[1])
    return total[routes] - np.where(preferred[customers] == routes, demand[customers], 0)


class CVRP:
    """Insert customer k at edge e of route r, respecting capacity.

    Depot legs count as edges. Selecting r equal to the route count opens a new route.
    """

    concept_names: ClassVar[list[str]] = [
        "delta",  # insertion cost (d(u,k)+d(k,v)-d(u,v)) / scale
        "delta_gap",  # (delta - smallest delta over all candidates) / scale
        "edge_rank",  # rank of the action among k's actions by delta (0 = k's cheapest), capped
        "edge_excess",  # (delta - k's cheapest delta) / scale
        "regret",  # k's cheapest insertion into its 2nd-best route minus into its best route / scale
        # (a new route counts as a route; same for all of k's actions)
        "tour_dist",  # distance from k to the partial solution, depot included / scale
        "isolation",  # distance from k to its nearest other unrouted customer / scale
        "edge_len",  # d(u, v) / scale (0 for a new route)
        "near_end",  # min(d(u,k), d(k,v)) / scale
        "crossings",  # edges of the partial solution crossed by the new edges (u,k), (k,v), capped
        "depot_dist",  # d(0, k) / scale
        "new_route",  # 1 if the action opens a route
        "demand",  # demand of k / Q
        "load_after",  # load of the route after the insertion / Q
        "fit_routes",  # open routes k still fits in, capped (same for all of k's actions)
        "angle_gap",  # angle at the depot between k and the route's mean direction / pi (0 for a new route)
        "pressure",  # unrouted demand / free capacity of the open routes, capped (same for every candidate)
        "progress",  # share of customers routed (same for every candidate)
        "saving",  # cost saved over serving k alone / scale
        "follow_gain",  # best next-insertion gain among k's five nearest customers / scale
        "contested",  # competing demand for this route / its remaining capacity, capped
        "potential",  # change in the best feasible saving at either route end / scale
    ]
    CAP = 10  # cap of raw counts and ranks
    NEIGHBOURS = 5  # follow_gain looks at k's nearest unrouted customers
    DIRECTED = False  # a route and its reverse are the same solution
    # An explicit set lets a rule skip costly unused columns, leaving them zero.
    need: set[str] | None = None

    def __init__(self, n: int = 20, Q: float | None = None) -> None:
        if n < 1:
            raise ValueError("CVRP requires at least one customer")
        self.n = n
        self.Q = CAPACITY_BY_SIZE.get(n, 30.0) if Q is None else Q
        if not np.isfinite(self.Q) or self.Q <= 0:
            raise ValueError("Vehicle capacity must be positive and finite")

    def _sample_demand(self, rng: np.random.Generator) -> np.ndarray:
        # Keep small capacities feasible while preserving the original 1..9 draws.
        maximum = max(1, min(9, int(self.Q)))
        return np.r_[0, rng.integers(1, maximum + 1, self.n) * min(1.0, self.Q)]

    def sample(self, rng: np.random.Generator):
        return instance(rng.random((self.n + 1, 2)), self._sample_demand(rng), self.Q)

    def initial(self, inst):
        return [[1 + int(np.argmax(inst.D[0, 1:]))]]

    def starts(self, inst):
        first = self.initial(inst)[0][0]
        return [[[first]]] + [[[c]] for c in range(1, len(inst.D)) if c != first]

    def _edges(self, routes):
        """Return edge endpoints and the first edge index of each route.

        The final edge is the depot self-loop for opening a route.
        """
        nodes = [([0, *r], [*r, 0]) for r in routes] + [([0], [0])]
        a = np.concatenate([u for u, _ in nodes])
        b = np.concatenate([v for _, v in nodes])
        return a, b, np.cumsum([0] + [len(r) + 1 for r in routes])

    def actions(self, inst, routes) -> np.ndarray:
        left = np.setdiff1d(np.arange(1, len(inst.D)), [c for r in routes for c in r])
        _, _, off = self._edges(routes)
        R = np.repeat(np.arange(len(routes)), np.diff(off))
        E = np.arange(off[-1]) - off[R]  # route, position
        # A two-customer route and its reverse are equivalent unless directed.
        lone = (np.diff(off) == 2)[R] & (E == 1) & (not self.DIRECTED)
        R, E = R[~lone], E[~lone]
        load = np.array([inst.demand[r].sum() for r in routes])
        K, j = np.repeat(left, len(R)), np.tile(np.arange(len(R)), len(left))
        ok = load[R[j]] + inst.demand[K] <= _load_limit(inst.Q)
        new = np.column_stack(
            [left, np.full(len(left), len(routes)), np.zeros(len(left), dtype=int)]
        )
        return np.vstack([np.column_stack([K[ok], R[j][ok], E[j][ok]]), new])

    def step(self, inst, routes, a) -> list[list[int]]:
        k, r, e = (int(x) for x in a)
        if r == len(routes):
            return [*routes, [k]]
        route = [*routes[r][:e], k, *routes[r][e:]]
        return [*routes[:r], route, *routes[r + 1 :]]

    def cost(self, inst, routes) -> float:
        return float(sum(inst.D[[0, *r], [*r, 0]].sum() for r in routes))

    def concepts(self, inst, routes, A: np.ndarray) -> np.ndarray:
        if not len(A):
            return np.empty((0, len(self.concept_names)))
        D, d, Q, xy, (K, R, E) = inst.D, inst.demand, inst.Q, inst.xy, A.T
        nr, n = len(routes), len(D)
        scale = distance_scale(D)
        a, b, off = self._edges(routes)
        old = nr > R
        i = off[R] + E
        u, v = a[i], b[i]  # a new route is an insertion into the depot's self-loop (0, 0)
        delta = D[u, K] + D[K, v] - D[u, v]
        # Cheapest insertion of each customer into each route, including a new one.
        best = np.full((n, nr + 1), np.inf)
        np.minimum.at(best, (K, R), delta)
        s = np.sort(best, axis=1)
        regret = (
            np.subtract(s[:, 1], s[:, 0], out=np.zeros(n), where=np.isfinite(s[:, 1]))
            if nr
            else np.zeros(n)
        )
        rank = _ranks(K, delta)
        routed = [0, *(c for r in routes for c in r)]
        left = np.setdiff1d(np.arange(1, n), routed)
        near = np.zeros(n)
        near[left] = D[np.ix_(left, routed)].min(1)
        iso = np.full(n, 0.0)
        distances = D[np.ix_(left, left)].astype(float, copy=False)
        np.fill_diagonal(distances, np.inf)
        if len(left) > 1:
            iso[left] = distances.min(1)
        load = np.array([d[r].sum() for r in routes] + [0])
        limit = _load_limit(Q)
        fits = (load[None, :nr] + d[:, None] <= limit).sum(1)
        ang = np.arctan2(xy[:, 1] - xy[0, 1], xy[:, 0] - xy[0, 0])
        mean_dir = np.array([np.angle(np.exp(1j * ang[r]).mean()) for r in routes] + [0.0])
        gap = np.where(old, np.abs(np.angle(np.exp(1j * (ang[K] - mean_dir[R])))) / np.pi, 0.0)

        def use(c: str) -> bool:
            return self.need is None or c in self.need

        cross = np.zeros(len(A), dtype=int)
        if use("crossings"):
            edges = np.column_stack([a, b])
            cross = crossings(
                xy, np.r_[np.column_stack([u, K]), np.column_stack([K, v])], edges
            )  # (u,k), (k,v)
            cross = cross[: len(A)] + cross[len(A) :]
        pressure = d[left].sum() / max(nr * Q - load.sum(), 1)
        follow = np.zeros(len(A))
        if use("follow_gain") and (m := min(self.NEIGHBOURS, len(left) - 1)) > 0:
            nearest = left[np.argsort(distances, axis=1, kind="stable")[:, :m]]
            J = nearest[np.searchsorted(left, K)]
            kc, uc, vc = K[:, None], u[:, None], v[:, None]
            nxt = np.minimum(D[uc, J] + D[J, kc] - D[uc, kc], D[kc, J] + D[J, vc] - D[kc, vc])
            fit = load[R][:, None] + d[kc] + d[J] <= limit
            follow = np.maximum(np.where(fit, s[J, 0] - nxt, 0).max(1), 0)
        contested = np.zeros(len(A))
        if use("contested"):
            others = _contested_demand(d, left, best, K, R)
            contested = np.where(
                old, np.minimum(others / np.maximum(Q - load[R] - d[K], 1), self.CAP), 0.0
            )
        potential = (
            _end_potential(inst, routes, A, left, load) if use("potential") else np.zeros(len(A))
        )
        return np.column_stack(
            [
                delta / scale,
                (delta - delta.min()) / scale,
                np.minimum(rank, self.CAP),
                (delta - s[K, 0]) / scale,
                regret[K] / scale,
                near[K] / scale,
                iso[K] / scale,
                D[u, v] / scale,
                np.minimum(D[u, K], D[K, v]) / scale,
                np.minimum(cross, self.CAP),
                D[0, K] / scale,
                (~old).astype(float),
                d[K] / Q,
                (load[R] + d[K]) / Q,
                np.minimum(fits[K], self.CAP),
                gap,
                np.full(len(A), min(pressure, self.CAP)),
                np.full(len(A), (len(routed) - 1) / (n - 1)),
                (2 * D[0, K] - delta) / scale,
                follow / scale,
                contested,
                potential / scale,
            ]
        )

    def _col(self, name: str) -> int:
        return self.concept_names.index(name)

    def baseline_score(self, X: np.ndarray) -> np.ndarray:
        """Prioritise the farthest customer at its cheapest insertion position."""
        return X[:, self._col("tour_dist")] * 1e6 - X[:, self._col("delta")]

    def baseline(self, inst):
        return rollout(self, inst, self.baseline_score)

    def regret_score(self, X: np.ndarray) -> np.ndarray:
        """Prioritise the customer with greatest regret at its cheapest position."""
        return np.where(X[:, self._col("edge_excess")] == 0, X[:, self._col("regret")], -np.inf)

    def regret(self, inst):
        return rollout(self, inst, lexicographic(self.regret_score, self.baseline_score))

    def expert_mask(self, inst, routes, A: np.ndarray, sol) -> np.ndarray:
        """Keep each partial route a subsequence of its reference route.

        An unseen reference route starts a new route. For undirected routes,
        either orientation is allowed until a second customer is inserted.
        """
        n, (K, R, E) = len(inst.D), A.T
        # Reference route and one-based position for each customer.
        ref, pos = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        for j, s in enumerate(sol):
            ref[list(s)], pos[list(s)] = j, np.arange(1, len(s) + 1)
        size = np.array([len(s) for s in sol])
        rref = np.array([ref[r[0]] for r in routes], dtype=int)
        back = np.array(
            [not self.DIRECTED and len(r) > 1 and pos[r[0]] > pos[r[1]] for r in routes]
        )
        length = np.array([len(r) for r in routes])
        mask = np.zeros(len(A), dtype=bool)
        new = len(routes) == R
        mask[new] = ~np.isin(ref[K[new]], rref)
        o = np.flatnonzero(~new)
        k, r = K[o], R[o]
        a, b, off = self._edges(routes)
        u, v = a[off[r] + E[o]], b[off[r] + E[o]]
        end = size[rref[r]] + 1  # position of the depot at the end of the reference route

        def along(x):
            return np.where(back[r], end - pos[x], pos[x])

        pu, pv = np.where(u == 0, 0, along(u)), np.where(v == 0, end, along(v))
        lone = (length[r] == 1) & (not self.DIRECTED)
        mask[o] = (ref[k] == rref[r]) & (lone | ((pu < along(k)) & (along(k) < pv)))
        return mask


class CVRPMerge(CVRP):
    """Join route ends i and j if the combined load fits in one vehicle.

    The initial state has one trip per customer. Reverse routes as needed
    to link their ends, and stop when no more merges are feasible.
    """

    concept_names: ClassVar[list[str]] = [
        "saving",  # (d(0,i) + d(0,j) - d(i,j)) / scale: what the merge saves
        "saving_gap",  # (largest saving over all candidates - saving) / scale
        "saving_rank",  # smaller of the two ends' saving ranks, capped
        "saving_excess",  # (best saving of i - saving) / scale, or of j if smaller
        "regret",  # greatest lost saving for an end whose best merge this is / scale
        "link",  # d(i, j) / scale
        "depot_sum",  # (d(0,i) + d(0,j)) / scale
        "depot_gap",  # |d(0,i) - d(0,j)| / scale
        "load_after",  # load of the merged route / Q
        "load_min",  # load of the lighter of the two routes / Q
        "singles",  # how many of the two routes are a single customer (0, 1, 2)
        "fit_after",  # other routes that would still fit with the merged route, capped
        "angle_gap",  # angle at the depot between i and j / pi
        "crossings",  # edges of the routes (depot edges included) the link i-j crosses, capped
        "progress",  # share of the merges done: (customers - routes) / (customers - 1) (same for every candidate)
        "fill",  # total demand / (routes * Q) (same for every candidate)
    ]

    def initial(self, inst):
        return [[c] for c in range(1, len(inst.D))]

    def starts(self, inst):
        """Offer the initial state, then force each customer's best feasible merge."""
        s0 = self.initial(inst)
        A = self.actions(inst, s0)
        first = {}
        # Only the saving is needed to choose the first merge for each customer.
        i, j = A.T
        saving = inst.D[0, i] + inst.D[0, j] - inst.D[i, j]
        for k in np.argsort(-saving, kind="stable"):
            for x in A[k]:
                first.setdefault(int(x), k)
        return [s0] + [self.step(inst, s0, A[k]) for k in dict.fromkeys(first.values())]

    def actions(self, inst, routes) -> np.ndarray:
        ends = [
            (k, e) for k, r in enumerate(routes) for e in dict.fromkeys((r[0], r[-1]))
        ]  # a single customer once
        rid, end = (
            np.array([k for k, _ in ends], dtype=int),
            np.array([e for _, e in ends], dtype=int),
        )
        load = np.array([inst.demand[r].sum() for r in routes])
        i, j = np.triu_indices(len(end), 1)
        ok = (rid[i] != rid[j]) & (load[rid[i]] + load[rid[j]] <= _load_limit(inst.Q))
        a, b = end[i[ok]], end[j[ok]]
        return np.column_stack([np.minimum(a, b), np.maximum(a, b)])

    def step(self, inst, routes, a) -> list[list[int]]:
        i, j = (int(x) for x in a)
        ra, rb = (next(k for k, r in enumerate(routes) if x in (r[0], r[-1])) for x in (i, j))
        A, B = routes[ra], routes[rb]
        return [r for k, r in enumerate(routes) if k not in (ra, rb)] + [
            (A if A[-1] == i else A[::-1]) + (B if B[0] == j else B[::-1])
        ]

    def concepts(self, inst, routes, A: np.ndarray) -> np.ndarray:
        if not len(A):
            return np.empty((0, len(self.concept_names)))
        D, d, Q, xy = inst.D, inst.demand, inst.Q, inst.xy
        i, j, n, m = A[:, 0], A[:, 1], len(D), len(A)
        scale = distance_scale(D)
        s = D[0, i] + D[0, j] - D[i, j]
        E, S = np.r_[i, j], np.r_[s, s]  # every merge once per end
        rank = _ranks(E, -S)
        best, second = np.zeros(n), np.zeros(n)
        best[E[rank == 0]], second[E[rank == 1]] = S[rank == 0], S[rank == 1]
        ri, rj, reg = rank[:m], rank[m:], best - second
        of = np.zeros(n, dtype=int)
        for k, r in enumerate(routes):
            of[r] = k
        load, size = np.array([d[r].sum() for r in routes]), np.array([len(r) for r in routes])
        la, lb = load[of[i]], load[of[j]]
        after = la + lb
        available = _load_limit(Q) - after
        fit = (
            np.searchsorted(np.sort(load), available, side="right")
            - (la <= available)
            - (lb <= available)
        )
        ang = np.arctan2(xy[:, 1] - xy[0, 1], xy[:, 0] - xy[0, 0])
        edges = np.array(
            [e for r in routes for e in (pairwise([0, *r, 0]) if len(r) > 1 else [(0, r[0])])]
        )
        return np.column_stack(
            [
                s / scale,
                (s.max() - s) / scale,
                np.minimum(np.minimum(ri, rj), self.CAP),
                np.minimum(best[i] - s, best[j] - s) / scale,
                np.maximum(np.where(ri == 0, reg[i], 0), np.where(rj == 0, reg[j], 0)) / scale,
                D[i, j] / scale,
                (D[0, i] + D[0, j]) / scale,
                np.abs(D[0, i] - D[0, j]) / scale,
                after / Q,
                np.minimum(la, lb) / Q,
                (size[of[i]] == 1).astype(float) + (size[of[j]] == 1),
                np.minimum(fit, self.CAP),
                np.abs(np.angle(np.exp(1j * (ang[i] - ang[j])))) / np.pi,
                np.minimum(crossings(xy, A, edges), self.CAP),
                np.full(m, (n - 1 - len(routes)) / max(n - 2, 1)),
                np.full(m, d.sum() / (len(routes) * Q)),
            ]
        )

    def baseline_score(self, X: np.ndarray) -> np.ndarray:
        """Clarke-Wright: prefer the largest saving."""
        return X[:, self._col("saving")]

    def regret_score(self, X: np.ndarray) -> np.ndarray:
        """Match the end that loses most by waiting to its best partner."""
        return np.where(X[:, self._col("saving_rank")] == 0, X[:, self._col("regret")], -np.inf)

    def expert_mask(self, inst, routes, A: np.ndarray, sol) -> np.ndarray:
        """A merge is consistent if its new link occurs in a reference route."""
        adj = np.zeros((len(inst.D),) * 2, dtype=bool)
        for r in sol:
            adj[list(r[:-1]), list(r[1:])] = True
        return (adj | adj.T)[A[:, 0], A[:, 1]]
