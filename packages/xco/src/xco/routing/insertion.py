"""Empty-start insertion with capacity lookahead and partner preferences."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from .geometry import distance_scale
from .vrp import CVRP, _load_limit


class CVRPEmpty(CVRP):
    """Let the insertion scorer choose the first customer on the depot self-loop."""

    future: ClassVar[tuple[str, ...]] = ("opportunity_cost", "flexibility", "fragmentation")
    savings_features: ClassVar[tuple[str, ...]] = ("gs_detour", "gs_break", "gs_partner")
    partner_features: ClassVar[tuple[str, ...]] = ("gs_mutual", "gs_regret", "gs_lost")
    concept_names: ClassVar[list[str]] = [
        *CVRP.concept_names,
        *future,
        *savings_features,
        *partner_features,
    ]

    def initial(self, inst) -> list[list[int]]:
        return []

    def starts(self, inst) -> list[list[list[int]]]:
        return [self.initial(inst)]

    def _partner_features(self, inst, routes, actions, left, out):
        """Static reciprocal ranks; dynamic regret and blocked unique preferences."""
        D, d, limit = inst.D, inst.demand, _load_limit(inst.Q)
        k, r, e = actions.T
        need = self.need
        if need is None or "gs_mutual" in need:
            # Rank among all positive, capacity-compatible customer pairs. Equal scores
            # have equal rank; zero entries include the depot and self-pairings.
            # Keep one snapshot and read from a local reference even if a different
            # instance is scored concurrently by the same solver.
            cached, mutual = getattr(self, "_rank_cache", (None, None))
            if cached is not inst or mutual is None:
                radius = D[0]
                gap = np.abs(radius[:, None] - radius)
                G = radius[:, None] + radius - D - 0.4 * (D - gap)
                G[d[:, None] + d > limit] = 0
                G[0, :] = G[:, 0] = 0
                np.fill_diagonal(G, 0)
                order = np.argsort(-G, axis=1, kind="stable")
                values = np.take_along_axis(G, order, axis=1)
                first = np.column_stack([np.ones(len(G), bool), np.diff(values, axis=1) != 0])
                rank = np.maximum.accumulate(first * np.arange(1, len(G) + 1), axis=1)
                ranks = np.empty_like(rank)
                np.put_along_axis(ranks, order, rank, axis=1)
                mutual = np.where(G > 0, 2.0 / (ranks + ranks.T), 0.0)
                self._rank_cache = (inst, mutual)
            a, b, off = self._edges(routes)
            pos = off[r] + e
            out[:, 0] = np.maximum(mutual[k, a[pos]], mutual[k, b[pos]])
        if len(left) < 2 or (need is not None and need.isdisjoint(("gs_regret", "gs_lost"))):
            return
        # Compare partners still free to share a new vehicle. A missing second
        # positive choice is worth zero, as is serving the customer alone.
        radius = D[0, left]
        dist = D[np.ix_(left, left)]
        gain = radius[:, None] + radius - dist - 0.4 * (dist - np.abs(radius[:, None] - radius))
        gain[d[left, None] + d[left] > limit] = 0
        np.fill_diagonal(gain, 0)
        np.maximum(gain, 0, out=gain)
        best = left[gain.argmax(axis=1)]
        top = np.partition(gain, -2, axis=1)
        regret = top[:, -1] - top[:, -2]
        out[:, 1] = regret[np.searchsorted(left, k)] / distance_scale(D)
        if need is not None and "gs_lost" not in need:
            return
        # Count each unserved j whose unique favorite k can no longer share
        # a vehicle with j after this insertion. Each j votes at most once.
        load = np.array([d[route].sum() for route in routes] + [0.0])
        unique = regret > 0
        favorite = best[unique]
        blocked = load[None, :] + d[favorite, None] + d[left[unique], None] > limit
        lost = np.zeros((len(D), len(load)), int)
        np.add.at(lost, favorite, blocked)
        out[:, 2] = lost[k, r]

    def _savings_features(self, inst, routes, actions, left, out):
        """Change in non-radial distance, disrupted link, and feasible partner advantage."""
        D, d = inst.D, inst.demand
        k, r, e = actions.T
        a, b, off = self._edges(routes)
        idx = off[r] + e
        u, v = a[idx], b[idx]
        radius = D[0]
        scale = distance_scale(D)

        def detour(x, y):
            return D[x, y] - np.abs(radius[x] - radius[y])

        def score(x, y):
            # G = classical saving - 0.4 * non-radial distance. Depot links score zero.
            return radius[x] + radius[y] - D[x, y] - 0.4 * detour(x, y)

        out[:, 0] = (detour(u, k) + detour(k, v) - detour(u, v)) / scale
        link = np.maximum(0, np.maximum(score(u, k), score(k, v)))
        out[:, 1] = np.maximum(0, score(u, v) - link) / scale
        if len(left) < 2 or (self.need is not None and "gs_partner" not in self.need):
            return
        # All positions for (customer, route) have the same residual capacity.
        load = np.array([d[route].sum() for route in routes] + [0.0])
        pairs, inv = np.unique(k * len(load) + r, return_inverse=True)
        best = np.zeros(len(pairs))
        for start in range(0, len(pairs), 512):
            block = slice(start, start + 512)
            x, t = np.divmod(pairs[block, None], len(load))
            fits = (x != left) & (load[t] + d[x] + d[left] <= _load_limit(inst.Q))
            best[block] = np.where(fits, score(x, left), 0).max(axis=1)
        out[:, 2] = np.maximum(0, best[inv] - link) / scale

    def concepts(self, inst, routes, A: np.ndarray) -> np.ndarray:
        base = super().concepts(inst, routes, A)
        if not len(A):
            return base
        k = A[:, 0]
        left, first = np.unique(k, return_index=True)
        future = np.zeros((len(A), len(self.future)))
        savings = np.zeros((len(A), len(self.savings_features)))
        partners = np.zeros((len(A), len(self.partner_features)))
        if self.need is None or not self.need.isdisjoint(self.future):
            self._lookahead(inst, routes, A, left, future, base, first)
        if self.need is None or not self.need.isdisjoint(self.savings_features):
            self._savings_features(inst, routes, A, left, savings)
        if self.need is None or not self.need.isdisjoint(self.partner_features):
            self._partner_features(inst, routes, A, left, partners)
        return np.column_stack((base, future, savings, partners))

    def _lookahead(self, inst, routes, A, left, extra, X, first):
        """Effect on future feasible insertions and stranded capacity."""
        if len(left) == 1:
            return
        k, r, e = A.T
        D, d, Q = inst.D, inst.demand, inst.Q
        load = np.array([d[route].sum() for route in routes] + [0.0])
        after = load[r] + d[k]
        # The best current insertion includes serving a customer on its own route.
        best = np.full((len(D), len(load)), np.inf)
        np.minimum.at(best, (k, r), X[:, self._col("delta")])
        preferred = best[left].argmin(axis=1)
        cheapest = best[left, preferred]
        regret = X[first, self._col("regret")]
        a, b, offset = self._edges(routes)
        edge = offset[r] + e
        scale = distance_scale(D)
        # Bound temporary action-by-customer arrays on larger instances.
        for start in range(0, len(A), 512):
            block = slice(start, start + 512)
            customer = k[block, None]
            other = customer != left
            fits = after[block, None] + d[left] <= _load_limit(Q)
            # Worst extra cost from losing a preferred route to capacity alone.
            lost = other & ~fits & (r[block, None] == preferred) & (preferred < len(routes))
            extra[block, 0] = np.where(lost, regret, 0).max(axis=1)
            # Share of remaining customers gaining a strictly cheaper feasible arc.
            u, v = a[edge[block], None], b[edge[block], None]
            nxt = np.minimum(
                D[u, left] + D[left, customer] - D[u, customer],
                D[customer, left] + D[left, v] - D[customer, v],
            )
            better = nxt / scale < cheapest - 1e-9
            extra[block, 1] = (other & fits & better).sum(axis=1) / (len(left) - 1)
            # Spare capacity on the modified route that no remaining customer can use.
            stranded = ~(other & fits).any(axis=1)
            extra[block, 2] = stranded * np.maximum(0, Q - after[block]) / Q
