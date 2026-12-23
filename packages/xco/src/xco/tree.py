"""One cold-start model-tree training protocol for TSP, CVRP and VRPTW."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .core import rollout
from .insertion import _Cut, _groups, _leaf, _pack, _split, _thresholds
from .optim import OPTIMIZERS, POPULATION, cma_mean, paired_dfo
from .rule import Rule
from .solve import routing_policy
from .train import _loss, _paired_gap
from .tree_data import TASKS, Evaluator, Task

# One block is either four updates of 16 pairs or one generation on eight cases.
BLOCK = 128
PAIRS = 16
BUDGET = 128_000
SMOKE_BUDGET = 384
FIXED = {"linear": 1, "fixed2": 2, "fixed4": 4, "fixed7": 7}


def arms(problem: str) -> tuple[str, ...]:
    return ("full", *FIXED, "independent", TASKS[problem].ablation)


def _start(task: Task, arm: str) -> Rule:
    omitted = task.omit if arm == task.ablation else ()
    names = [name for name in task.names if name not in omitted]
    rule = Rule(task.construction, names)
    rule.leaves = [_leaf(np.zeros(len(names) + 1))]
    # Fixed controls use the same context root as the adaptive tree, followed by
    # predeclared isolation and radial tests. No thresholds use benchmark data.
    radial = "tour_dist" if task.construction == "tsp" else "depot_dist"
    tests = [
        (0, task.context, 0.5),
        (0, "isolation", 1.0),
        (2, "isolation", 1.0),
        (0, radial, 2.0),
        (2, radial, 2.0),
        (4, radial, 2.0),
    ]
    for leaf, name, threshold in tests[: FIXED.get(arm, 2) - 1]:
        rule = _split(rule, _Cut(leaf, names.index(name), threshold, 0))
    return rule


class _Layout:
    """Correlate the active slopes. Children share a branch change plus a local residual."""

    def __init__(self, task: Task, model: Rule, independent: bool):
        self.rows = _pack(model)
        self.leaves = np.flatnonzero(self.rows[:, 0] == -1)
        self.groups = _groups(self.rows) if len(self.leaves) > 1 else np.zeros(1, dtype=int)
        scales = np.array(task.scales)[[task.names.index(n) for n in model.names] + [-1]]
        scale = np.tile(scales, (len(self.leaves), 1))
        if len(self.leaves) == 1:
            # With no context test the new_route coefficient is identifiable, not the bias.
            if "new_route" in model.names:
                scale[0, model.names.index("new_route")] = 1.0
            scale[0, -1] = 0
        else:
            scale[self.groups == 1] *= [
                float(n not in task.opening_constants) for n in model.names
            ] + [1.0]
        leaf, col = np.nonzero(scale)
        self.index = self.leaves[leaf], col + 1
        self.dimension = len(leaf)
        group = self.groups[leaf]
        same = (group[:, None] == group) & (col[:, None] == col)
        # Equivalent to sqrt(1-r^2)*shared + r*local, without redundant parameters.
        local = 1.0 if independent else 0.45
        cov = (1 - local**2) * same + local**2 * np.eye(self.dimension)
        self.transform = scale[leaf, col, None] * np.linalg.cholesky(cov)

    def trees(self, points: np.ndarray) -> np.ndarray:
        trees = np.broadcast_to(self.rows, (*points.shape[:-1], *self.rows.shape)).copy()
        rows, cols = self.index
        trees[..., rows, cols] += points @ self.transform.T
        return trees


def _fit(
    kernel: Evaluator, rule: Rule, arm: str, optimizer: str, key: list[int], blocks: int
) -> None:
    layout = _Layout(kernel.task, rule, arm == "independent")
    rng = np.random.default_rng([*key, 0])
    if optimizer == "paired-dfo":
        step = 0

        def paired(plus, minus):
            nonlocal step
            step += 1
            trees = layout.trees(np.stack((plus, minus)))
            a, b = kernel.score([*key, 1, step], PAIRS, trees)
            return _paired_gap(a, b)

        point = paired_dfo(
            paired,
            steps=blocks * BLOCK // (2 * PAIRS),
            batch=PAIRS,
            rng=rng,
            leaves=1,
            vocabulary=layout.dimension,
            columns=list(range(layout.dimension)),
        )
    else:

        def generation(step, points):
            totals = kernel.score(
                [*key, 1, 4 * step - 3], BLOCK // POPULATION, layout.trees(points)
            ).sum(axis=1)
            return _loss(totals)

        point = cma_mean(generation, dimension=layout.dimension, steps=blocks, sigma=0.125, rng=rng)
    rows = layout.trees(point)
    rule.leaves = [_leaf(row) for row in rows[layout.leaves, 1:]]


@dataclass(frozen=True)
class _Screen:
    probes: int
    candidates: int
    first: int
    shortlist: int
    second: int
    confirm: int

    @property
    def cost(self) -> int:
        return (
            self.probes
            + self.candidates * self.first
            + self.shortlist * self.second
            + 2 * self.confirm
        )


_SCREEN = _Screen(16, 64, 8, 6, 32, 152)  # 1,024 single constructions
_SMOKE = _Screen(4, 16, 4, 2, 6, 24)  # 128


def _candidates(kernel: Evaluator, rule: Rule, key: list[int], screen: _Screen) -> list[_Cut]:
    rows = []
    for case in kernel.task.probes([*key, 0], screen.probes):
        policy = routing_policy(case, rule)

        def observe(concepts, scores, columns=policy.columns):
            top = np.argsort(-scores, kind="stable")[:4]
            rows.append(concepts[top][:, columns])

        rollout(policy.problem, case, policy.score, observe=observe)
        kernel.scored += 1
    x = np.concatenate(rows).astype(np.float32).astype(float)
    ids = rule.apply(x)
    pool = []
    for leaf in range(len(rule.leaves)):
        for column, values in enumerate(x[ids == leaf].T):
            for threshold in _thresholds(values, screen.probes):
                pool.append(_Cut(leaf, column, threshold, 0))
    if not pool:
        raise ValueError("No nonconstant decision-tree predicate on the training probes")
    rng = np.random.default_rng([*key, 1])
    rng.shuffle(pool)
    return [
        replace(pool[i % len(pool)], shift=shift)
        for i in range(screen.candidates // 2)
        for shift in (-0.65, 0.65)
    ]


def _grow(kernel: Evaluator, rule: Rule, key: list[int], screen: _Screen) -> tuple[Rule, dict]:
    """Compare predicates on fresh training streams. Never retain a probe's bias shifts."""
    cuts = _candidates(kernel, rule, key, screen)
    for phase, count, keep in [(2, screen.first, screen.shortlist), (3, screen.second, 1)]:
        candidates = np.stack([_pack(_split(rule, cut)) for cut in cuts])
        values = kernel.score([*key, phase], count, candidates)
        order = np.argsort(_loss(values.sum(axis=1)), kind="stable")
        cuts = [cuts[i] for i in order[:keep]]
    cut = cuts[0]
    child = _pack(_split(rule, cut))
    # All rows must pass the native forward-index checks even for unused padding.
    pad = np.zeros_like(child[-2:])
    pad[:, 0] = -1
    parent = np.vstack((_pack(rule), pad))
    a, b = kernel.score([*key, 4], screen.confirm, np.stack((child, parent)))
    gain = _paired_gap(a, b)
    se = float(gain.std(ddof=1) / np.sqrt(len(gain)))
    accept = bool(gain.mean() > se and a[:, 0].sum() <= b[:, 0].sum())
    trace = dict(
        leaf=cut.leaf,
        concept=rule.names[cut.column],
        threshold=cut.threshold,
        probe_shift=cut.shift,
        gain=float(gain.mean()),
        se=se,
        accepted=accept,
    )
    return (_split(rule, replace(cut, shift=0)) if accept else rule), trace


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
    """Fit the final policy on synthetic size-50 cases. All arms pay for every rollout."""
    if problem not in TASKS or arm not in arms(problem) or optimizer not in OPTIMIZERS:
        raise ValueError("Unknown problem, study arm or optimizer")
    if budget not in (SMOKE_BUDGET, BUDGET) or seed < 0 or not 1 <= workers <= 128:
        raise ValueError("Expected a study budget, nonnegative seed and 1 to 128 workers")
    task = TASKS[problem]
    rule = _start(task, arm)
    kernel = Evaluator(task, rule.names, workers)
    screen, stages = (_SMOKE, 2) if budget == SMOKE_BUDGET else (_SCREEN, 6)
    key = [270311, list(TASKS).index(problem), seed]
    for stage in range(stages):
        stop = (stage + 1) * (budget // BLOCK) // stages * BLOCK
        grow = arm not in FIXED and stage + 1 < stages
        remaining = stop - kernel.scored - (screen.cost if grow else 0)
        _fit(kernel, rule, arm, optimizer, [*key, stage, 0], remaining // BLOCK)
        test = None
        if grow:
            rule, test = _grow(kernel, rule, [*key, stage, 1], screen)
        if kernel.scored != stop:
            raise RuntimeError(f"Construction budget mismatch: {kernel.scored} != {stop}")
        if trace is not None:
            trace.append(
                dict(
                    stage=stage + 1,
                    scored=kernel.scored,
                    leaves=len(rule.leaves),
                    fitting=remaining,
                    screening=screen.cost if grow else 0,
                    branch=test,
                )
            )
    return rule
