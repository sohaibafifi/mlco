"""Two-stage residual model trees for direct TSP, CVRP and VRPTW insertion."""

from __future__ import annotations

import numpy as np

from .insertion import (
    _SCREEN_BATCHES,
    _SPLIT_SAMPLES,
    Screen,
    _Cut,
    _discover,
    _groups,
    _leaf,
    _pack,
    _schedule,
    _split,
)
from .models import Split
from .optim import OPTIMIZERS, POPULATION, cma_mean, cma_strategy, normalized_gap
from .rule import Rule
from .train import _loss
from .tree_data import TASKS, TSP_EXPERIMENTS, Evaluator, Task
from .vrptw import _advantage

# One block = 64 paired directions or 16 candidates on eight cases.
# Predicate discovery is measured separately, never deducted from fitting.
BLOCK = 128
PAIRS = BLOCK // 2
BUDGET = 4000 * BLOCK
SMOKE_BUDGET = 14 * BLOCK
FIXED = {"linear": 1, "fixed2": 2, "fixed4": 4, "fixed7": 7}


def arms(problem: str) -> tuple[str, ...]:
    return ("full", *FIXED, "independent", "zero", TASKS[problem].ablation)


def _start(task: Task, arm: str) -> Rule:
    """The geometric parent needs no labels, pretrained parameters or test cases."""
    names = task.base_names
    rule = Rule(task.construction, names)
    rows = np.zeros((1 if arm == "linear" else 2, len(names) + 1))
    if len(rows) == 2:
        rule.root = Split(names.index(task.context), 0.5, 0, 1)
    if task.construction == "tsp_impact":
        prior = dict(
            regret=3.0,
            on_hull=5.0,
            edge_excess=-5.0,
            crossings=-4.0,
            tour_dist=0.15,
            sharpness=-0.6,
            max_displacement=-2.4,
        )
        for name, value in prior.items():
            rows[:, names.index(name)] = value
    elif arm != "zero":
        tour = task.construction == "tsp"
        rows[:, names.index("delta")] = -2
        rows[:, names.index("tour_dist" if tour else "depot_dist")] = 3
        if not tour and len(rows) == 2:
            rows[1, :] = 0
            rows[1, names.index("depot_dist")] = 1
    rule.leaves = [_leaf(row) for row in rows]
    return rule


def _extend(parent: Rule, names: list[str], weights: np.ndarray) -> Rule:
    """Keep the parent's logits exactly, starting all additional slopes at zero."""
    rule = Rule(parent.construction, names)
    if isinstance(parent.root, Split):
        context = parent.names[parent.root.column]
        rule.root = Split(names.index(context), parent.root.threshold, 0, 1)
    rows = np.zeros((len(weights), len(names) + 1))
    rows[:, [names.index(n) for n in parent.names] + [-1]] = weights
    rule.leaves = [_leaf(row) for row in rows]
    return rule


def _fixed_cuts(rule: Rule, leaves: int) -> list[_Cut]:
    if leaves <= 2:
        return []
    iso = rule.names.index("isolation")
    radial = rule.names.index("tour_dist" if rule.construction == "tsp" else "depot_dist")
    return [
        _Cut(0, iso, 1.0, 0),
        _Cut(2, iso, 1.0, 0),
        _Cut(0, radial, 2.0, 0),
        _Cut(2, radial, 2.0, 0),
        _Cut(4, radial, 2.0, 0),
    ][: leaves - 2]


def _paired(kernel: Evaluator, key: list[int], trees: np.ndarray) -> np.ndarray:
    plus, minus = kernel.score(key, trees.shape[1], trees)
    gap = minus[:, 1] - plus[:, 1]
    if kernel.task.construction == "cvrptw_empty":
        gap = _advantage(gap, minus[:, 0] - plus[:, 0])
    return normalized_gap(gap)


def _warm_start(
    kernel: Evaluator, rule: Rule, seed: int, steps: int, batch: int, optimizer: str
) -> np.ndarray:
    """Learn the parent. Keep the historical packed noise stream, including masked entries."""
    rows = _pack(rule)
    groups = np.arange(len(rule.leaves))
    slopes = kernel.task.scales_for(rule.names, groups, linear=len(groups) == 1)
    scale = np.zeros_like(rows)
    scale[rows[:, 0] == -1, 1:] = slopes
    if optimizer == "cma-es":
        active = np.nonzero(scale)

        def decode(points):
            trees = np.broadcast_to(rows, (len(points), *rows.shape)).copy()
            trees[:, active[0], active[1]] += points * scale[active]
            return trees

        def losses(step, points):
            values = kernel.score([seed, 15201001, step], batch, decode(points))
            return _loss(values.sum(axis=1))

        mean = cma_mean(
            losses,
            dimension=len(active[0]),
            steps=steps,
            sigma=0.26,
            rng=np.random.default_rng([seed, 15201001, 1, 2]),
        )
        return decode(mean[None])[0, rows[:, 0] == -1, 1:]

    average = rows.copy()
    for step in range(1, steps + 1):
        key = [seed, 15201001, step]
        noise = np.random.default_rng([*key, 1]).standard_normal((batch, *rows.shape))
        decay = 1 - 0.86 * step / steps
        shift = scale * noise * decay * 0.26
        gap = _paired(kernel, key, np.stack([rows + shift, rows - shift]))
        rows += 0.037 * decay * scale * np.einsum("i,ijk->jk", gap, noise)
        average += max(0.025, 1 / step) * (rows - average)
    return average[rows[:, 0] == -1, 1:]


class _ResidualLayout:
    """The frozen parent plus shared corrections and regularized leaf deviations."""

    def __init__(self, task: Task, model: Rule, independent: bool):
        self.rows = _pack(model)
        self.leaves = np.flatnonzero(self.rows[:, 0] == -1)
        linear = len(self.leaves) == 1
        self.groups = np.zeros(1, dtype=int) if linear else _groups(self.rows)
        self.scale = task.scales_for(model.names, self.groups, linear=linear)
        self.base = self.rows[self.leaves, 1:]
        self.local = 1.0 if independent else 0.45

    def coefficients(self, params: np.ndarray) -> np.ndarray:
        shared = np.sqrt(1 - self.local**2)
        offsets = shared * params[..., self.groups, :] + self.local * params[..., 2:, :]
        return self.base + self.scale * offsets

    def trees(self, params: np.ndarray) -> np.ndarray:
        trees = np.broadcast_to(self.rows, (*params.shape[:-2], *self.rows.shape)).copy()
        trees[..., self.leaves, 1:] = self.coefficients(params)
        return trees

    def active(self):
        """Exclude constant features and unused shared rows from CMA's covariance."""
        active = np.zeros((2 + len(self.leaves), self.scale.shape[1]), dtype=bool)
        active[2:] = self.scale != 0
        if self.local < 1:
            for i, group in enumerate(self.groups):
                active[group] |= active[i + 2]
        return np.nonzero(active)


def _specialize(
    kernel: Evaluator,
    model: Rule,
    cuts: list[_Cut],
    seed: int,
    steps: int,
    batch: int,
    optimizer: str,
    independent: bool,
) -> Rule:
    """At each scheduled branch inherit both the residual and its running average."""
    schedule = _schedule(cuts, steps)
    params = np.zeros((2 + len(model.leaves), len(model.names) + 1))
    average = params.copy()
    task = kernel.task
    columns = [task.names.index(n) for n in model.names] + [len(task.names)]
    layout = _ResidualLayout(task, model, independent)
    es = None
    active = layout.active()
    for step in range(1, steps + 1):
        if step in schedule:
            cut = schedule[step]
            model = _split(model, cut)
            i = 2 + cut.leaf
            params = np.insert(params, i, params[i], axis=0)
            average = np.insert(average, i, average[i], axis=0)
            layout = _ResidualLayout(task, model, independent)
            active = layout.active()
            es = None
        key = [seed, 15206001, step]
        decay = 1 - 0.86 * step / steps
        rate = 0.012 * decay
        if optimizer == "paired-dfo":
            noise = np.random.default_rng([*key, 1]).standard_normal(
                (batch, len(params), len(task.names) + 1)
            )
            noise = np.take(noise, columns, axis=-1)
            shift = 0.085 * decay * noise
            gap = _paired(kernel, key, layout.trees(np.stack([params + shift, params - shift])))
            params += rate * np.einsum("i,ijk->jk", gap, noise)
        else:
            if es is None:
                rng = np.random.default_rng([*key, 2])
                es = cma_strategy(
                    len(active[0]), 0.085, lambda *shape, rng=rng: rng.standard_normal(shape)
                )
            # Search relative to the regularized centre. Only the covariance and
            # evolution paths reset on growth. Keep the inherited residuals intact.
            centre = es.mean.copy()
            points = es.ask()
            trials = np.broadcast_to(params, (POPULATION, *params.shape)).copy()
            trials[:, active[0], active[1]] += np.asarray(points) - centre
            values = kernel.score(key, batch, layout.trees(trials))
            losses = _loss(values.sum(axis=1))
            if np.ptp(losses) > 0:
                es.tell(points, losses.tolist())
                params[active] += es.mean - centre
        params[2:] /= 1 + 2 * rate * 0.05
        if optimizer == "paired-dfo":
            average += max(0.025, 1 / step) * (params - average)
    final = average if optimizer == "paired-dfo" else params
    model.leaves = [_leaf(row) for row in layout.coefficients(final)]
    return model


def _fit(
    problem: str,
    seed: int,
    optimizer: str,
    arm: str,
    updates: int,
    batch: int,
    workers: int,
    screen: Screen,
    trace: list[dict] | None,
) -> Rule:
    task = TASKS[problem]
    if problem == "tsp":
        task = TSP_EXPERIMENTS.get(arm, task)
    parent = _start(task, arm)
    first = Evaluator(task, parent.names, workers)
    warmup = updates // 2
    weights = _warm_start(first, parent, seed, warmup, batch, optimizer)
    omit = task.omit if arm == task.ablation else ()
    rule = _extend(parent, [n for n in task.names if n not in omit], weights)
    kernel = Evaluator(task, rule.names, workers)
    discovery = []
    if arm in FIXED:
        cuts = _fixed_cuts(rule, FIXED[arm])
    else:
        cuts, discovery = _discover(kernel, rule, seed, screen)
    screening = kernel.scored
    steps = updates - warmup
    final = _specialize(kernel, rule, cuts, seed, steps, batch, optimizer, arm == "independent")
    cost = batch * (2 if optimizer == "paired-dfo" else POPULATION)
    if first.scored != warmup * cost or kernel.scored - screening != steps * cost:
        raise RuntimeError("Wrong number of fitting constructions")
    if trace is not None:
        trace.append(
            dict(
                stage="parent",
                leaves=len(parent.leaves),
                concepts=len(parent.names),
                fitting=first.scored,
                screening=0,
                scored=first.scored,
            )
        )
        trace.append(
            dict(
                stage="residual",
                leaves=len(final.leaves),
                concepts=len(rule.names),
                fitting=steps * cost,
                screening=screening,
                scored=first.scored + kernel.scored,
                discovery=discovery,
                growth_steps=list(_schedule(cuts, steps)),
            )
        )
    return final


def train_tree(
    problem: str,
    *,
    seed: int,
    optimizer: str = "paired-dfo",
    arm: str = "full",
    budget: int = BUDGET,
    workers: int = 1,
    trace: list[dict] | None = None,
) -> Rule:
    """Train from geometry. Budget counts coefficient fitting; trace also records screening."""
    impact = problem == "tsp" and arm in TSP_EXPERIMENTS
    if (
        problem not in TASKS
        or (not impact and arm not in arms(problem))
        or optimizer not in OPTIMIZERS
    ):
        raise ValueError("Unknown problem, study arm or optimizer")
    if budget not in (SMOKE_BUDGET, BUDGET) or seed < 0 or not 1 <= workers <= 128:
        raise ValueError("Expected a study budget, nonnegative seed and 1 to 128 workers")
    screen = (
        Screen(2, (2, 3)) if budget == SMOKE_BUDGET else Screen(_SPLIT_SAMPLES, _SCREEN_BATCHES)
    )
    batch = PAIRS if optimizer == "paired-dfo" else BLOCK // POPULATION
    return _fit(problem, seed, optimizer, arm, budget // BLOCK, batch, workers, screen, trace)
