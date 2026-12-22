"""Fleet-first paired DFO and CMA-ES for empty-start CVRPTW50 insertion."""

from __future__ import annotations

import json
from importlib import import_module
from importlib.resources import files

import numpy as np

from .insertion import _FIXED_OPENING, _SCALES, _leaf
from .models import Split
from .optim import OPTIMIZERS, POPULATION, cma_strategy
from .routing.time_insertion import IMPACT, TIME
from .rule import Rule
from .train import _loss
from .vrptw_data import DISTRIBUTIONS, sample

# Packed order is shared with the native kernel, not the Python concept matrix.
_BASE = {k: v for k, v in _SCALES.items() if k != "gs_mutual"}
COLUMNS = [*_BASE, *TIME, *IMPACT]
_TIME_SCALES = (4, 4, 1.2, 1.5, 1.5, 1.2, 4, 1.5, 1.5, 1.25, 1.25, 1.6)
_IMPACT_SCALES = (1.4, 4, 4, 0.9, 1, 1, 1.4)
_SLOPES = [*_BASE.values(), *_TIME_SCALES, *_IMPACT_SCALES, 2.5]  # intercept last
_OPENING = _FIXED_OPENING | {"append", "tw_mean_detour", "tw_mean_push", "tw_regret"}
_RESIDUAL = 0.45
_STREAM, _NOISE = 192502, 192503


def _initial(seed: int, cold_start: bool) -> np.ndarray:
    tree = np.zeros((3, 41))
    tree[0, :4] = COLUMNS.index("new_route"), 0.5, 1, 2
    tree[1:, 0] = -1
    if not cold_start:
        starts = json.loads(files("xco").joinpath("vrptw_starts.json").read_text(encoding="utf-8"))
        if str(seed) not in starts:
            raise ValueError(
                "Historical initialization requires a seed from 6 to 15; use cold_start=True for other seeds"
            )
        # Left and right are separate averages of the archived 32-concept
        # parent's insertion and opening leaves. Impact weights start at zero.
        rows = np.asarray(starts[str(seed)]["leaves"])
        tree[1:, 1:33] = rows[:, :32]
        tree[1:, -1] = rows[:, -1]
    return tree


def _export(tree: np.ndarray, width: int) -> Rule:
    rule = Rule("cvrptw_empty", COLUMNS[:width])

    def visit(i: int):
        row = tree[i]
        if row[0] == -1:
            rule.leaves.append(_leaf(np.r_[row[1 : 1 + width], row[-1]]))
            return len(rule.leaves) - 1
        return Split(int(row[0]), float(row[1]), visit(int(row[2])), visit(int(row[3])))

    rule.root = visit(0)
    return rule


def _advantage(cost, vehicles):
    """Positive for a fleet win; distance breaks fleet ties only."""
    return np.where(vehicles != 0, vehicles, 0.32 * np.tanh(cost / 40.0))


class _Search:
    """Optimize changes shared by a branch plus a smaller term per leaf."""

    def __init__(self, seed: int, width: int, distribution: str, cold_start: bool, workers: int):
        try:
            self.decode = import_module("_xco_native").evaluate_tw
        except (ModuleNotFoundError, AttributeError) as error:
            raise ImportError(
                "CVRPTW training needs the updated xco-native: pip install ./packages/xco/native"
            ) from error
        self.seed = seed
        self.width = width
        self.workers = workers
        self.distribution = distribution
        self.base = _initial(seed, cold_start)
        self.params = np.zeros((4, 40))  # two shared rows, then residuals in leaf order
        self.avg = np.zeros_like(self.params)
        self.layout()

    def layout(self):
        leaves = []

        def visit(i: int, group: int):
            row = self.base[i]
            if row[0] == -1:
                leaves.append((i, group))
            else:
                visit(int(row[2]), group)
                visit(int(row[3]), group)

        visit(1, 0)
        visit(2, 1)
        self.idx, self.group = np.asarray(leaves).T
        self.scale = np.tile(_SLOPES, (len(leaves), 1))
        self.scale[self.group == 1] *= [float(name not in _OPENING) for name in COLUMNS] + [1.0]
        self.scale[:, self.width : -1] = 0

    def evaluate(self, cases, trees, *, audit=False):
        cost, route_ids, log = self.decode(*cases, trees, self.workers, audit)
        return cost, route_ids[:, :, -1], log

    def weights(self, p):
        offsets = np.sqrt(1 - _RESIDUAL**2) * p[..., self.group, :] + _RESIDUAL * p[..., 2:, :]
        return self.base[self.idx, 1:] + self.scale * offsets

    def current(self):
        result = self.base.copy()
        result[self.idx, 1:] = self.weights(self.avg)
        return result

    def cases(self, step):
        return sample(self.distribution, [self.seed, _STREAM, step], 16)

    def paired(self, step: int, steps: int):
        decay = 1 - 0.86 * step / steps
        # Generate the original nine-row stream even for the two-leaf model.
        rng = np.random.default_rng([self.seed, _NOISE, step])
        noise = rng.standard_normal((16, 9, 40))
        if len(self.params) > 9:
            extra = np.random.default_rng([self.seed, _NOISE, step, 1]).standard_normal((16, 3, 40))
            noise = np.concatenate([noise, extra], axis=1)
        noise = noise[:, : len(self.params)]
        shift = 0.125 * decay * noise
        trees = np.broadcast_to(self.base, (2, 16, *self.base.shape)).copy()
        for i, sign in enumerate([1, -1]):
            trees[i][:, self.idx, 1:] = self.weights(self.params + sign * shift)
        cost, fleet, _ = self.evaluate(self.cases(step), trees)
        gap = _advantage(cost[1] - cost[0], fleet[1] - fleet[0])
        weights = gap / max(np.linalg.norm(gap), 1e-12)
        rate = 0.024 * decay
        self.params += rate * np.einsum("b,bjk->jk", weights, noise)
        self.params[2:] /= 1 + 2 * rate * 0.05
        self.avg += max(0.025, 1 / step) * (self.params - self.avg)

    def init_cma(self, seed: int, sigma: float):
        # Collapse redundant shared/residual coordinates while preserving
        # the initial correlated noise of DFO for all trainable coefficients.
        self.active = np.flatnonzero(self.scale.ravel() != 0)
        row, col = np.divmod(self.active, 40)
        group = self.group[row]
        same = (group[:, None] == group) & (col[:, None] == col)
        gram = (1 - _RESIDUAL**2) * same + _RESIDUAL**2 * np.eye(len(row))
        self.factor = np.linalg.cholesky(gram)
        # The reference code seeded NumPy's global MT19937. Use a private copy.
        self.es = cma_strategy(len(row), sigma, np.random.RandomState(seed).randn)

    def offsets(self, x):
        out = np.zeros((len(x), self.scale.size))
        out[:, self.active] = np.asarray(x) @ self.factor.T
        return out.reshape(len(x), *self.scale.shape)

    def generation(self, step: int):
        points = self.es.ask()
        trees = np.broadcast_to(self.base, (POPULATION, *self.base.shape)).copy()
        trees[:, self.idx, 1:] = self.base[self.idx, 1:] + self.scale * self.offsets(points)
        shared = tuple(a[:8] for a in self.cases(4 * step - 3))
        cost, fleet, _ = self.evaluate(shared, trees)
        loss = _loss(np.column_stack((fleet.sum(1), cost.sum(1))))
        self.es.tell(points, loss.tolist())
        target = self.offsets([self.es.mean])[0] / _RESIDUAL
        self.avg[2:] += max(1 / step, 1 - 0.975**4) * (target - self.avg[2:])

    def specialize(self, stage: int) -> bool:
        """Try one split on disjoint training streams, never on a test case."""
        key = [self.seed, 192504, stage]

        def batch(phase, size):
            return sample(self.distribution, [*key, phase], size)

        tree = self.current()
        _, _, trace = self.evaluate(batch(0, 16), tree[None], audit=True)
        proposals = _proposals(trace, self.idx, self.width, [*key, 6])
        if not proposals:
            return False
        for phase, (size, keep) in enumerate(((8, 6), (31, 1)), 1):
            trees = np.stack([_split(tree, p) for p in proposals])
            cost, fleet, _ = self.evaluate(batch(phase, size), trees)
            order = np.lexsort((cost.sum(1), fleet.sum(1)))
            proposals = [proposals[i] for i in order[:keep]]
        cut = proposals[0]
        # Pad the smaller tree with two unreachable, valid leaves for batching.
        child = _split(tree, cut)
        parent = np.vstack((tree, child[-2:]))
        cost, fleet, _ = self.evaluate(batch(3, 128), np.stack([parent, child]))
        gain = _advantage(cost[0] - cost[1], fleet[0] - fleet[1])
        if gain.mean() <= gain.std(ddof=1) / np.sqrt(len(gain)) or fleet[0].sum() < fleet[1].sum():
            return False
        # Inherit the parent's residual and its moving average in both children.
        pos = 2 + list(self.idx).index(cut[0])
        self.base = _split(self.base, cut)
        self.params = np.insert(self.params, pos, self.params[pos], axis=0)
        self.avg = np.insert(self.avg, pos, self.avg[pos], axis=0)
        self.layout()
        return True


def _proposals(trace, indices, width, key):
    """Screen the first 32 shuffled predicates with both signs of a bias shift."""
    rng = np.random.default_rng(key)
    rows = trace.reshape(-1, 44)
    pool = []
    for node in indices:
        winners = rows[rows[:, 39] == node, :width].astype(np.float32)
        if len(winners) < 12:
            continue
        for col in range(width):
            values, counts = np.unique(winners[:, col], return_counts=True)
            sizes = counts.cumsum()[:-1]
            if not len(sizes):
                continue
            quantiles = np.abs(sizes[:, None] / len(winners) - np.array([0.2, 0.5, 0.8])).argmin(0)
            for i in np.unique(quantiles):
                if min(sizes[i], len(winners) - sizes[i]) >= max(3, len(winners) * 0.06):
                    pool.append((node, col, (float(values[i]) + float(values[i + 1])) * 0.5))
    if not pool:
        return []
    # Cover different features before sampling more thresholds for one feature.
    rng.shuffle(pool)
    first = {}
    more = []
    for cut in pool:
        if cut[1] in first:
            more.append(cut)
        else:
            first[cut[1]] = cut
    rng.shuffle(more)
    chosen = (list(first.values()) + more)[:64]
    rng.shuffle(chosen)
    return [(*chosen[i % len(chosen)], sign) for i in range(32) for sign in (-0.65, 0.65)]


def _split(tree, cut):
    node, col, threshold, shift = cut
    size = len(tree)
    out = np.vstack((tree, tree[node], tree[node]))
    out[node] = 0.0
    out[node, :4] = [col, threshold, size, size + 1]
    out[size, -1] += shift
    out[size + 1, -1] -= shift
    return out


def train_vrptw(
    *,
    seed: int = 6,
    optimizer: str = "paired-dfo",
    width: int = 39,
    workers: int = 5,
    distribution: str = "solomon",
    cold_start: bool = False,
    adaptive: bool = False,
    steps: int | None = None,
) -> Rule:
    """Fit a fleet-first rule. Historical schedules each score 19,200 constructions."""
    if optimizer not in OPTIMIZERS or distribution not in DISTRIBUTIONS:
        raise ValueError("Unknown VRPTW optimizer or distribution")
    if seed < 0 or width not in (32, 39) or not 1 <= workers <= 128:
        raise ValueError("Use nonnegative seed, width 32 or 39 and 1 to 128 workers")
    cma = optimizer == "cma-es"
    if steps is None:
        steps = 150 if cma else 600
    if steps < 1:
        raise ValueError("Use a positive number of steps")
    fit = _Search(seed, width, distribution, cold_start, workers)
    if cma:
        fit.init_cma(seed, 0.125)
    # Match the 50, 100, ..., 400 paired checkpoints in completed constructions.
    attempts = [(s + 2) // 4 if cma else s for s in range(50, 401, 50)]
    for step in range(1, steps + 1):
        if cma:
            fit.generation(step)
        else:
            fit.paired(step, steps)
        if adaptive and step in attempts:
            stage = attempts.index(step)
            if fit.specialize(stage) and cma:
                # Restart adaptation, not model selection: freeze the split average
                # as the new center and carry the learned step size across dimensions.
                fit.base = fit.current()
                fit.avg.fill(0)
                fit.params.fill(0)
                fit.init_cma(seed + 1000 * (stage + 1), fit.es.sigma)
    return _export(fit.current(), width)
