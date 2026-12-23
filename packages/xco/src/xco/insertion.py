"""Expert-free training for a single empty-start CVRP50 construction.

The native evaluator handles batches of independent greedy constructions.
The resulting rule uses the same Python scorer as any other portable rule.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib import import_module

import numpy as np

from .core import rollout
from .models import Leaf, Split
from .optim import OPTIMIZERS, cma_mean, normalized_gap
from .policy import XCOPolicy
from .routing import CVRPEmpty, CVRPInstance
from .rule import Rule

# Canonical noise and kernel order. The 20-column arm omits only gs_mutual.
# Each value is the unit perturbation scale of a slope in raw concept units.
_SCALES = {
    "delta": 0.7,
    "depot_dist": 0.45,
    "load_after": 1.7,
    "fit_routes": 0.8,
    "contested": 0.45,
    "potential": 0.35,
    "near_end": 0.7,
    "edge_len": 0.25,
    "demand": 3.0,
    "isolation": 0.5,
    "regret": 0.18,
    "new_route": 0.0,
    "opportunity_cost": 0.24,
    "flexibility": 2.4,
    "fragmentation": 6.0,
    "gs_detour": 0.45,
    "gs_break": 0.3,
    "gs_partner": 0.18,
    "gs_mutual": 1.5,
    "gs_regret": 0.25,
    "gs_lost": 0.8,
}
_BASE = list(_SCALES)[:15]
# Inserting on the depot self-loop makes these redundant or constant.
_FIXED_OPENING = {
    "delta",
    "load_after",
    "contested",
    "near_end",
    "edge_len",
    "opportunity_cost",
    "gs_detour",
    "gs_break",
    "gs_mutual",
    "gs_lost",
}


def _scales(names: list[str]) -> np.ndarray:
    slopes = np.array([_SCALES[name] for name in names] + [1.6])  # intercept last
    result = np.stack([slopes, slopes])
    for i, name in enumerate(names):
        if name in _FIXED_OPENING:
            result[1, i] = 0
    return result


def _leaf(coefficients: np.ndarray) -> Leaf:
    width = len(coefficients) - 1
    return Leaf(np.zeros(width), np.ones(width), coefficients[:-1], float(coefficients[-1]))


def _parent(weights: np.ndarray, names: list[str]) -> Rule:
    """Extend both warm-start logits, initially ignoring the new partner features."""
    model = Rule("cvrp_empty", names)
    model.root = Split(names.index("new_route"), 0.5, 0, 1)
    extended = np.zeros((2, len(names) + 1))
    extended[:, : len(_BASE)] = weights[:, :-1]
    extended[:, -1] = weights[:, -1]
    model.leaves = [_leaf(row) for row in extended]
    return model


class _Kernel:
    def __init__(self, workers: int):
        try:
            self.evaluate = import_module("_xco_native").evaluate
        except ModuleNotFoundError as error:
            raise ImportError(
                "CVRP50 training needs xco-native: pip install ./packages/xco/native"
            ) from error
        self.workers = workers

    def costs(self, key: list[int], trees: np.ndarray, n: int) -> np.ndarray:
        """3-D trees cross a shared batch; 4-D trees specify a rule per case."""
        rng = np.random.default_rng(key)
        xy = rng.random((n, 51, 2))
        demand = rng.integers(1, 10, (n, 51)).astype(float)
        demand[:, 0] = 0
        distance = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
        costs, _ = self.evaluate(distance, demand, 40, trees, self.workers)
        return costs

    def paired(self, key: list[int], trees: np.ndarray) -> np.ndarray:
        """Both perturbations see the same fresh case. Return positive for a plus win."""
        plus, minus = self.costs(key, trees, trees.shape[1])
        return normalized_gap(minus - plus)


def _initial() -> np.ndarray:
    """Initial scores for insertion (left) and opening (right)."""
    # Row zero tests new_route. A leaf row is [-1, slopes..., intercept].
    rows = np.zeros((3, len(_BASE) + 2))
    rows[0, :4] = [_BASE.index("new_route"), 0.5, 1, 2]
    rows[1, :3] = [-1, -2, 3]  # 3 * depot_dist - 2 * delta
    rows[2, :3] = [-1, 0, 1]  # depot_dist
    return rows


def _warm_start(kernel: _Kernel, seed: int, steps: int, batch: int) -> np.ndarray:
    rows = _initial()
    scale = np.zeros_like(rows)
    scale[1:, 1:] = _scales(_BASE)
    average = rows.copy()
    for step in range(1, steps + 1):
        key = [seed, 15201001, step]
        noise = np.random.default_rng([*key, 1]).standard_normal((batch, *rows.shape))
        decay = 1 - 0.86 * step / steps
        shift = scale * noise * decay * 0.26
        gap = kernel.paired(key, np.stack([rows + shift, rows - shift]))
        rows += 0.037 * decay * scale * np.einsum("i,ijk->jk", gap, noise)
        average += max(0.025, 1 / step) * (rows - average)
    return average[1:, 1:]


def _pack(model: Rule) -> np.ndarray:
    """Encode a training tree in preorder. Leaves are in left-to-right order."""
    rows = []

    def visit(node: Split | int) -> int:
        idx = len(rows)
        row = np.zeros(len(model.names) + 2)
        rows.append(row)
        if isinstance(node, Split):
            row[:4] = node.column, node.threshold, visit(node.left), visit(node.right)
        else:
            leaf = model.leaves[node]
            row[:] = [-1, *leaf.weights, leaf.bias]
        return idx

    visit(model.root)
    return np.stack(rows)


def _groups(rows: np.ndarray) -> np.ndarray:
    """Opening leaves are at or after the root's right child in preorder."""
    return (np.flatnonzero(rows[:, 0] == -1) >= rows[0, 3]).astype(int)


@dataclass(frozen=True, slots=True)
class _Cut:
    leaf: int
    column: int
    threshold: float
    shift: float


def _split(model: Rule, cut: _Cut) -> Rule:
    """Duplicate a leaf, preserving the left-to-right order of all other leaves."""
    child = Rule(model.construction, model.names)
    target = cut.leaf
    leaf = model.leaves[target]
    child.leaves = model.leaves.copy()
    child.leaves[target : target + 1] = [
        replace(leaf, bias=leaf.bias + cut.shift),
        replace(leaf, bias=leaf.bias - cut.shift),
    ]

    def visit(node: int | Split) -> int | Split:
        if isinstance(node, Split):
            return replace(node, left=visit(node.left), right=visit(node.right))
        if node == target:
            return Split(cut.column, cut.threshold, target, target + 1)
        return node if node < target else node + 1

    child.root = visit(model.root)
    return child


def _thresholds(values: np.ndarray, minimum: int) -> list[float]:
    """Quantile boundaries with different float32 values on either side."""
    values = np.sort(values)
    boundaries = np.flatnonzero(np.diff(values) > 0) + 1
    boundaries = boundaries[(boundaries >= minimum) & (boundaries <= len(values) - minimum)]
    if not len(boundaries):
        return []
    indices = {
        int(boundaries[np.abs(boundaries - q * len(values)).argmin()]) for q in (0.2, 0.5, 0.8)
    }
    return [float((values[i - 1] + values[i]) / 2) for i in sorted(indices)]


def _proposals(
    problem: CVRPEmpty, model: Rule, cases: list[CVRPInstance], group: int
) -> list[_Cut]:
    """Collect the four most competitive moves at every step of each training case."""
    policy = XCOPolicy(problem, model)
    samples = []

    def observe(concepts: np.ndarray, scores: np.ndarray) -> None:
        top = np.argsort(-scores, kind="stable")[:4]
        samples.append(concepts[top][:, policy.columns])

    for case in cases:
        rollout(problem, case, policy.score, observe=observe)
    rows = np.concatenate(samples).astype(np.float32).astype(float)
    ids = model.apply(rows)
    cuts = []
    for leaf in np.flatnonzero(_groups(_pack(model)) == group):
        for column, values in enumerate(rows[ids == leaf].T):
            for threshold in _thresholds(values, len(cases)):
                for shift in (0.25, -0.25, 1.0, -1.0):
                    cuts.append(_Cut(int(leaf), column, threshold, shift))
    return cuts


# Fresh samples for candidate generation followed by four rounds of paired screening.
_SPLIT_SAMPLES = 24
_SCREEN_BATCHES = (32, 128, 512, 1024)


def _discover(kernel: _Kernel, parent: Rule, seed: int) -> list[_Cut]:
    """Screen split predicates by complete greedy costs on fresh training cases."""
    problem = CVRPEmpty(50, 40)
    problem.need = set(parent.names)
    probe = parent
    cuts = []
    for index, group in enumerate((0, 1, 0, 1, 0)):
        rng = np.random.default_rng([seed, 15206002, index])
        candidates = _proposals(
            problem, probe, [problem.sample(rng) for _ in range(_SPLIT_SAMPLES)], group
        )
        if not candidates:
            raise ValueError(f"No eligible split at stage {index + 1}")
        for count in _SCREEN_BATCHES:
            batch = [problem.sample(rng) for _ in range(count)]
            trees = np.stack([_pack(_split(probe, cut)) for cut in candidates])
            costs, _ = kernel.evaluate(
                np.stack([c.D for c in batch]),
                np.stack([c.demand for c in batch]),
                40,
                trees,
                kernel.workers,
            )
            order = np.argsort(costs.mean(1), kind="stable")
            candidates = [candidates[i] for i in order[: max(2, len(candidates) // 8)]]
        probe = _split(probe, candidates[0])
        # The temporary score offsets help find later cuts, not initialize training.
        cuts.append(replace(candidates[0], shift=0.0))
    return cuts


class _ResidualLayout:
    """The split predicates stay fixed while the leaf logits specialize."""

    def __init__(self, model: Rule) -> None:
        self.rows = _pack(model)
        self.leaves = np.flatnonzero(self.rows[:, 0] == -1)
        self.groups = _groups(self.rows)
        self.scale = _scales(model.names)[self.groups]
        self.base = self.rows[self.leaves, 1:]

    def coefficients(self, params: np.ndarray) -> np.ndarray:
        # Both groups have the same marginal perturbation variance at every leaf.
        local = 0.45
        shared = np.sqrt(1 - local**2)
        offsets = shared * params[..., self.groups, :] + local * params[..., 2:, :]
        return self.base + self.scale * offsets

    def pair(self, params: np.ndarray, shift: np.ndarray) -> np.ndarray:
        trees = np.broadcast_to(self.rows, (2, len(shift), *self.rows.shape)).copy()
        trees[0][:, self.leaves, 1:] = self.coefficients(params + shift)
        trees[1][:, self.leaves, 1:] = self.coefficients(params - shift)
        return trees


def _schedule(cuts: list[_Cut], steps: int) -> dict[int, _Cut]:
    return {1 + 3 * i * steps // 20: cut for i, cut in enumerate(cuts)}


def _specialize(
    kernel: _Kernel, parent: Rule, cuts: list[_Cut], seed: int, steps: int, batch: int
) -> Rule:
    """Learn two common updates and regularized per-leaf deviations."""
    schedule = _schedule(cuts, steps)
    model = parent
    # The first two rows are shared by all insertions and all openings, respectively.
    params = np.zeros((4, len(model.names) + 1))
    average = params.copy()
    columns = [list(_SCALES).index(name) for name in model.names] + [len(_SCALES)]
    layout = _ResidualLayout(model)

    for step in range(1, steps + 1):
        if step in schedule:
            cut = schedule[step]
            model = _split(model, cut)
            # Both children start at their parent's current score and moving average.
            i = 2 + cut.leaf
            params = np.insert(params, i, params[i], axis=0)
            average = np.insert(average, i, average[i], axis=0)
            layout = _ResidualLayout(model)
        key = [seed, 15206001, step]
        # Use the same directions for shared concepts in the 20- and 21-column arms.
        noise = np.random.default_rng([*key, 1]).standard_normal(
            (batch, len(params), len(_SCALES) + 1)
        )
        noise = np.take(noise, columns, axis=-1)
        decay = 1 - 0.86 * step / steps
        shift = 0.085 * decay * noise
        gap = kernel.paired(key, layout.pair(params, shift))
        rate = 0.012 * decay
        params += rate * np.einsum("i,ijk->jk", gap, noise)
        params[2:] /= 1 + 2 * rate * 0.05
        average += max(0.025, 1 / step) * (params - average)
    model.leaves = [_leaf(row) for row in layout.coefficients(average)]
    return model


def _cma_stage(
    kernel: _Kernel,
    rows: np.ndarray,
    names: list[str],
    key: list[int],
    start: int,
    stop: int,
    batch: int,
    sigma: float,
) -> np.ndarray:
    """Optimize active coefficients of one fixed topology on shared CVRP50 batches."""
    leaves = np.flatnonzero(rows[:, 0] == -1)
    base = rows[leaves, 1:]
    groups = _groups(rows)
    scale = _scales(names)[groups]
    leaf, column = np.nonzero(scale)
    # Match the shared/local covariance of the residual perturbations without
    # evolving redundant coordinates or the frozen opening features.
    group = groups[leaf]
    common = (group[:, None] == group) & (column[:, None] == column)
    factor = np.linalg.cholesky((1 - 0.45**2) * common + 0.45**2 * np.eye(len(leaf)))

    def decode(points: np.ndarray) -> np.ndarray:
        values = np.broadcast_to(base, (len(points), *base.shape)).copy()
        values[:, leaf, column] += (points @ factor.T) * scale[leaf, column]
        return values

    def losses(step: int, points: np.ndarray) -> np.ndarray:
        trees = np.broadcast_to(rows, (len(points), *rows.shape)).copy()
        trees[:, leaves, 1:] = decode(points)
        return kernel.costs([*key, start + step - 1], trees, batch).mean(1)

    mean = cma_mean(
        losses,
        dimension=len(leaf),
        steps=stop - start,
        sigma=sigma,
        rng=np.random.default_rng([*key, start, 2]),
    )
    return decode(mean[None])[0]


def _cma_specialize(
    kernel: _Kernel, parent: Rule, cuts: list[_Cut], seed: int, steps: int, batch: int
) -> Rule:
    """Start a new covariance at each split, inheriting both child logits."""
    schedule = _schedule(cuts, steps)
    model = parent
    for start, stop in zip(schedule, [*list(schedule)[1:], steps + 1], strict=True):
        model = _split(model, schedule[start])
        weights = _cma_stage(
            kernel, _pack(model), model.names, [seed, 15206001], start, stop, batch, 0.085
        )
        model.leaves = [_leaf(row) for row in weights]
    return model


def train_insertion(
    *,
    width: int = 21,
    seed: int = 6,
    updates: int = 4000,
    batch: int = 64,
    workers: int = 5,
    optimizer: str = "paired-dfo",
) -> Rule:
    """Train the 7-leaf, single-start CVRP50 (capacity 40) rule. No validation selection."""
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Choose an optimizer from {OPTIMIZERS}")
    if width not in (20, 21):
        raise ValueError("Choose 20 or 21 insertion concepts")
    if updates < 14 or batch < 1 or seed < 0 or not 1 <= workers <= 128:
        raise ValueError("Use >=14 updates, positive batch, nonnegative seed and 1 to 128 workers")
    kernel = _Kernel(workers)
    warmup = updates // 2
    if optimizer == "cma-es":
        weights = _cma_stage(
            kernel, _initial(), _BASE, [seed, 15201001], 1, warmup + 1, batch, 0.26
        )
    else:
        weights = _warm_start(kernel, seed, warmup, batch)
    names = [name for name in _SCALES if width == 21 or name != "gs_mutual"]
    parent = _parent(weights, names)
    cuts = _discover(kernel, parent, seed)
    specialize = _cma_specialize if optimizer == "cma-es" else _specialize
    return specialize(kernel, parent, cuts, seed, updates - warmup, batch)
