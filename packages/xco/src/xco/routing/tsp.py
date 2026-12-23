"""XCO next-city and insertion decisions for a symmetric Euclidean TSP.

A state is a partial tour. The closing edge back to its first city is implicit.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np

from ..core import lexicographic, rollout
from .geometry import crossings, distance_scale
from .instance import TSPInstance, make_instance


def instance(xy) -> TSPInstance:
    data = make_instance("tsp", xy)
    assert isinstance(data, TSPInstance)
    return data


class TSP:
    """Append one unvisited city per decision, starting at city zero."""

    concept_names: ClassVar[list[str]] = [
        "dist",  # distance to the candidate / scale
        "dist_ratio",  # d(c, j) / nearest candidate distance
        "dist_rank",  # j is the k-th nearest candidate of c (k from 0, capped at RANK_CAP)
        "mutual_rank",  # number of unvisited nodes closer to j than c is (0 = c is j's nearest), capped
        "isolation",  # distance from j to its nearest other unvisited node / scale
        "centrality",  # mean distance from j to the other unvisited nodes / scale
        "return_dist",  # d(j, start) / scale
        "straightness",  # -cos of the angle (previous, c, j): 1 = keep going straight
        "regret",  # gap between the two shortest onward distances / scale
        "crossings",  # partial-tour edges crossed by the move c -> j, capped
        "on_hull",  # j is a convex-hull vertex (optimal tours visit hull vertices in hull order)
        "progress",  # fraction already visited, shared by every candidate
    ]
    RANK_CAP = 10  # Use absolute ranks across problem sizes.

    def __init__(self, n: int = 20, dist: str = "uniform") -> None:
        if n < 2:
            raise ValueError("TSP requires at least two cities")
        if dist not in {"uniform", "clustered"}:
            raise ValueError("dist must be 'uniform' or 'clustered'")
        self.n, self.dist = n, dist

    def sample(self, rng: np.random.Generator) -> TSPInstance:
        if self.dist == "clustered":
            # Gaussian clouds around uniformly distributed centres.
            c = rng.random((max(2, self.n // 10), 2))
            return instance(c[rng.integers(0, len(c), self.n)] + rng.normal(0, 0.03, (self.n, 2)))
        return instance(rng.random((self.n, 2)))

    def initial(self, inst: TSPInstance) -> list[int]:
        return [0]

    def starts(self, inst: TSPInstance) -> list[list[int]]:
        return [[c] for c in range(len(inst.D))]

    def actions(self, inst: TSPInstance, tour: list[int]) -> np.ndarray:
        return np.setdiff1d(np.arange(len(inst.D)), tour)

    def step(self, inst: TSPInstance, tour: list[int], a) -> list[int]:
        return [*tour, int(a)]

    def cost(self, inst: TSPInstance, tour: list[int]) -> float:
        edges = inst.D[tour, np.roll(tour, -1)]
        if np.issubdtype(edges.dtype, np.integer):
            return float(sum(map(int, edges)))
        return math.fsum(edges)

    def concepts(self, inst: TSPInstance, tour: list[int], A: np.ndarray) -> np.ndarray:
        if not len(A):
            return np.empty((0, len(self.concept_names)))
        D, t, c, m = inst.D, np.asarray(tour), tour[-1], len(A)
        scale = distance_scale(D)
        d = D[c, A]
        DA = D[np.ix_(A, A)]
        others = ~np.eye(m, dtype=bool)
        near = np.sort(np.where(others, DA, np.inf), 1)
        if len(tour) > 1:  # law of cosines on D
            p = tour[-2]
            straight = -np.clip(
                (D[p, c] ** 2 + d**2 - D[p, A] ** 2) / (2 * D[p, c] * d + 1e-12), -1, 1
            )
        else:
            straight = np.zeros(m)
        return np.column_stack(
            [
                d / scale,
                d / max(d.min(), 1e-12),
                np.minimum(d.argsort().argsort(), self.RANK_CAP),
                np.minimum(((d[:, None] > DA) & others).sum(1), self.RANK_CAP),
                near[:, 0] / scale if m > 1 else np.zeros(m),
                DA.sum(1) / max(m - 1, 1) / scale,
                D[A, tour[0]] / scale,
                straight,
                (near[:, 1] - near[:, 0]) / scale if m > 2 else np.zeros(m),
                np.minimum(
                    crossings(
                        inst.xy,
                        np.column_stack([np.full(m, c), A]),
                        np.column_stack([t[:-1], t[1:]]),
                    ),
                    self.RANK_CAP,
                ),
                inst.hull[A],
                np.full(m, len(tour) / len(D)),
            ]
        )

    def baseline(self, inst: TSPInstance) -> list[int]:
        """Nearest neighbour from node 0."""
        D, tour, left = inst.D, [0], list(range(1, len(inst.D)))
        while left:
            j = min(left, key=lambda k: D[tour[-1], k])
            tour.append(j)
            left.remove(j)
        return tour

    def baseline_score(self, X: np.ndarray) -> np.ndarray:
        """Prefer the nearest unvisited city."""
        return -X[:, 0]

    def expert_mask(self, inst: TSPInstance, tour: list[int], A: np.ndarray, sol) -> np.ndarray:
        """Candidates adjacent to the current node in the expert cycle (both directions count)."""
        i = list(sol).index(tour[-1])
        return np.isin(A, [sol[i - 1], sol[(i + 1) % len(sol)]])


class TSPInsertion(TSP):
    """Insert a city k after position e of the current cycle.

    The default seed joins city zero to its farthest neighbour.
    """

    # The archived Python protocol used NumPy's default sort. Replay the native
    # kernel with equal insertion costs ordered by edge position instead.
    stable_ranks = False
    impact = False

    concept_names: ClassVar[list[str]] = [
        "delta",  # insertion cost (d(i,k)+d(k,j)-d(i,j)) / scale
        "delta_gap",  # (delta - smallest delta over all candidates) / scale
        "edge_rank",  # rank of e among k's edges by delta (0 = k's cheapest edge), capped
        "edge_excess",  # (delta - k's cheapest delta) / scale
        "regret",  # k's second cheapest minus cheapest delta / scale
        "tour_dist",  # distance from k to the partial tour / scale
        "isolation",  # distance from k to its nearest other unvisited city / scale
        "edge_len",  # d(i, j) / scale
        "near_end",  # min(d(i,k), d(k,j)) / scale
        "crossings",  # tour edges crossed by the two new edges (i,k), (k,j), capped
        "on_hull",  # k is a convex-hull vertex
        "progress",  # share of cities already in the tour (same for every candidate)
    ]

    def initial(self, inst: TSPInstance) -> list[int]:
        return [0, 1 + int(np.argmax(inst.D[0, 1:]))]

    def starts(self, inst: TSPInstance) -> list[list[int]]:
        """Seed each city with its farthest neighbour, keeping each pair once."""
        pairs = {}
        for c in range(len(inst.D)):
            f = int(np.argmax(inst.D[c]))
            if f == c:
                f = 1 if c == 0 else 0
            pairs.setdefault(frozenset((c, f)), [c, f])
        return list(pairs.values())

    def actions(self, inst: TSPInstance, tour: list[int]) -> np.ndarray:
        U = np.setdiff1d(np.arange(len(inst.D)), tour)
        # Either edge of a two-city tour produces the same three-cycle.
        edges = len(tour) if len(tour) > 2 else 1
        return np.column_stack([np.repeat(U, edges), np.tile(np.arange(edges), len(U))])

    def step(self, inst: TSPInstance, tour: list[int], a) -> list[int]:
        k, e = int(a[0]), int(a[1])
        return [*tour[: e + 1], k, *tour[e + 1 :]]

    def concepts(self, inst: TSPInstance, tour: list[int], A: np.ndarray) -> np.ndarray:
        if not len(A):
            return np.empty((0, len(self.concept_names)))
        D, n, L, t = inst.D, len(inst.D), len(tour), np.asarray(tour)
        scale = distance_scale(D)
        U, nx = np.setdiff1d(np.arange(n), t), np.roll(t, -1)
        # The cost of inserting each unvisited city into each edge.
        M = D[np.ix_(U, t)] + D[np.ix_(U, nx)] - D[t, nx]
        S = np.sort(M, 1)
        DU = np.where(np.eye(len(U), dtype=bool), np.inf, D[np.ix_(U, U)])
        k, e = A[:, 0], A[:, 1]
        r = np.searchsorted(U, k)  # row of city k in M
        regret = S[r, 1] - S[r, 0] if L > 1 else np.zeros(len(A))
        delta = M[r, e]
        edges = np.column_stack([t, nx])
        cross = crossings(inst.xy, np.column_stack([t[e], k]), edges) + crossings(
            inst.xy, np.column_stack([k, nx[e]]), edges
        )
        base = np.column_stack(
            [
                delta / scale,
                (delta - M.min()) / scale,
                np.minimum(
                    M.argsort(1, kind="stable" if self.stable_ranks else None).argsort(1)[r, e],
                    self.RANK_CAP,
                ),
                (delta - S[r, 0]) / scale,
                regret / scale,
                D[np.ix_(U, t)].min(1)[r] / scale,
                DU.min(1)[r] / scale if len(U) > 1 else np.zeros(len(A)),
                D[t[e], nx[e]] / scale,
                np.minimum(D[t[e], k], D[k, nx[e]]) / scale,
                np.minimum(cross, self.RANK_CAP),
                inst.hull[k],
                np.full(len(A), L / n),
            ]
        )

        if self.impact:
            nearest = np.minimum(D[t[e], k], D[k, nx[e]])
            sharpness = np.divide(delta, nearest, where=nearest > 0, out=np.zeros_like(delta))
            damage = _displacement(D, U, t, nx, M, S)
            return np.column_stack((base, sharpness, damage[r, e] / scale))
        return base

    def baseline(self, inst: TSPInstance) -> list[int]:
        """Farthest insertion: farthest city from the tour, inserted at its cheapest edge."""
        D, tour = inst.D, self.initial(inst)
        left = [k for k in range(len(D)) if k not in tour]
        while left:
            k = max(left, key=lambda c: D[c, tour].min())
            e = min(
                range(len(tour)),
                key=lambda e: (
                    D[tour[e], k]
                    + D[k, tour[(e + 1) % len(tour)]]
                    - D[tour[e], tour[(e + 1) % len(tour)]]
                ),
            )
            tour = self.step(inst, tour, (k, e))
            left.remove(k)
        return tour

    def baseline_score(self, X: np.ndarray) -> np.ndarray:
        return X[:, 5] * 1e6 - X[:, 0]  # lexicographic: max tour_dist, then min delta

    def regret_score(self, X: np.ndarray) -> np.ndarray:
        """Prioritise the city with greatest regret at its cheapest edge."""
        e, r = self.concept_names.index("edge_excess"), self.concept_names.index("regret")
        return np.where(X[:, e] == 0, X[:, r], -np.inf)

    def regret(self, inst: TSPInstance) -> list[int]:
        """Use farthest insertion to break ties in regret."""
        return rollout(self, inst, lexicographic(self.regret_score, self.baseline_score))

    def expert_mask(self, inst: TSPInstance, tour: list[int], A: np.ndarray, sol) -> np.ndarray:
        """Check if k lies between the endpoints of e in the reference cycle.

        The partial tour must be a subsequence of the reference in either direction.
        """
        n = len(inst.D)
        pos = np.empty(n, dtype=int)
        pos[list(sol)] = np.arange(n)
        pos = (pos - pos[tour[0]]) % n
        mask = np.zeros(len(A), dtype=bool)
        for p, q in ((pos[tour], pos[A[:, 0]]), ((n - pos[tour]) % n, (n - pos[A[:, 0]]) % n)):
            if np.all(np.diff(p) > 0):  # tour follows the cycle in this direction
                mask |= np.searchsorted(np.append(p, n), q) - 1 == A[:, 1]
        return mask


def _displacement(D, left, tails, heads, costs, ordered):
    """Worst increase in another city's minimum insertion cost, per (city, edge)."""
    # Column j is affected only by replacing its cheapest edge. If two edges
    # tie, its second choice remains equally cheap. A city cannot harm itself.
    preferred = costs.argmin(axis=1)
    a, b = tails[preferred], heads[preferred]
    k = left[:, None]
    next_cost = np.minimum(
        D[a, left] + D[left, k] - D[a, k],
        D[k, left] + D[left, b] - D[k, b],
    )
    change = np.minimum(next_cost, ordered[:, 1]) - ordered[:, 0]
    np.fill_diagonal(change, 0)
    damage = np.zeros_like(costs)
    np.maximum.at(damage, (np.arange(len(left))[:, None], preferred), change)
    return damage


class TSPImpact(TSPInsertion):
    """Direct insertion with local detour shape and competition for tour edges."""

    concept_names: ClassVar[list[str]] = [
        *TSPInsertion.concept_names,
        "sharpness",
        "max_displacement",
    ]
    impact = True
    stable_ranks = True
