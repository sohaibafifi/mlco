"""Trust region policy optimization for XCO linear rules and model trees.

The policy samples from a softmax over a decision's candidates. Each start
is rewarded by its relative saving over the mean cost across starts (POMO).
For linear logits the Fisher matrix is the covariance of candidate features,
so we can solve for the natural gradient directly. A model tree has fixed
splits and separate weights and a bias for every leaf.
"""

from collections.abc import Sequence

import numpy as np
from scipy.special import logsumexp

from .models import Leaf, Linear, ModelTree


class Features:
    """Standardise selected columns and optionally place them in leaf-specific blocks."""

    def __init__(self, idx, mean, scale, tree: ModelTree | None = None) -> None:
        self.idx = list(idx)
        self.mean = np.asarray(mean, dtype=float)
        self.scale = np.asarray(scale, dtype=float)
        if self.mean.shape != (len(idx),) or self.scale.shape != self.mean.shape:
            raise ValueError("Provide one mean and scale for each selected concept")
        if not (
            np.isfinite(self.mean).all()
            and np.isfinite(self.scale).all()
            and (self.scale > 0).all()
        ):
            raise ValueError("Concept means and scales must be finite and scales must be positive")
        if tree is not None and not tree.leaves:
            raise ValueError("Fit the model tree before training its leaf weights")
        self.tree = tree
        self.leaf_count = 0 if tree is None else len(tree.leaves)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = X[:, self.idx]
        Z = (X - self.mean) / self.scale
        if self.tree is None:
            return Z
        blocks = np.zeros((len(X), self.leaf_count, Z.shape[1] + 1))
        j = self.tree.apply(X)
        blocks[np.arange(len(X)), j] = np.column_stack([Z, np.ones(len(X))])
        return blocks.reshape(len(X), -1)


def _sample_trajectory(
    problem, inst, start, features: Features, weights: np.ndarray, rng: np.random.Generator
):
    """Sample a construction, recording each feature matrix and the chosen row."""
    state, steps = start, []
    while len(actions := problem.actions(inst, state)):
        Z = features(problem.concepts(inst, state, actions))
        logits = Z @ weights
        p = np.exp(logits - logits.max())
        i = int(rng.choice(len(actions), p=p / p.sum()))
        steps.append((Z, i))
        state = problem.step(inst, state, actions[i])
    return problem.cost(inst, state), steps


def step(
    w: np.ndarray,
    Zp: np.ndarray,
    valid: np.ndarray,
    chosen: np.ndarray,
    a: np.ndarray,
    delta: float,
) -> np.ndarray:
    """Take a natural-gradient step within a mean KL divergence budget.

    Zp holds zero-padded features (steps, candidates, features), valid marks
    real candidates, and a is the advantage of the chosen row at each step.
    Halve the step until both the KL bound and surrogate improvement hold.
    """
    rows = np.arange(len(chosen))

    def logp(v):
        logits = np.where(valid, Zp @ v, -np.inf)
        return logits - logsumexp(logits, axis=1, keepdims=True)

    lp = logp(w)
    p = np.exp(lp)
    zbar = np.einsum("sm,smd->sd", p, Zp)
    gradient = a @ (Zp[rows, chosen] - zbar)
    if not gradient.any():
        return w

    d = len(w)
    fisher = ((Zp * p[..., None]).reshape(-1, d).T @ Zp.reshape(-1, d) - zbar.T @ zbar) / len(Zp)
    # A concept constant across candidates makes the undamped Fisher singular.
    fisher += 1e-3 * np.eye(d)
    direction = np.linalg.solve(fisher, gradient)
    full = direction * np.sqrt(2 * delta / (direction @ fisher @ direction))
    with np.errstate(invalid="ignore"):  # Masked padding has log probability -inf.
        for j in range(10):
            v = w + 0.5**j * full
            lv = logp(v)
            kl = np.where(valid, p * (lp - lv), 0).sum(1).mean()
            if kl <= delta and a @ np.exp(lv[rows, chosen] - lp[rows, chosen]) > a.sum():
                return v
    return w


def _train(
    problems,
    features: Features,
    d: int,
    seed: int,
    iters: int = 300,
    instances: int = 4,
    delta: float = 0.01,
) -> np.ndarray:
    """Train from a uniform policy, cycling through training sizes within each batch.

    Sample one trajectory for each available start. A single start is repeated
    n times.
    """
    if not problems or instances < 1 or iters < 0:
        raise ValueError(
            "TRPO requires training problems, positive batch size and nonnegative iterations"
        )
    if not 0 < delta < np.inf:
        raise ValueError("Use a finite positive delta")

    inst_rng = np.random.default_rng([seed, 0])
    act_rng = np.random.default_rng([seed, 1])
    w = np.zeros(d)
    for _ in range(iters):
        steps, adv = [], []
        for j in range(instances):
            problem = problems[j % len(problems)]
            inst = problem.sample(inst_rng)
            starts = problem.starts(inst)
            if len(starts) == 1:
                starts = starts * problem.n
            runs = [
                _sample_trajectory(problem, inst, start, features, w, act_rng) for start in starts
            ]
            cost = np.array([c for c, _ in runs])
            mean_cost = cost.mean()
            # A zero-cost instance (e.g. coincident nodes) conveys no relative saving.
            if mean_cost == 0:
                continue
            saving = (mean_cost - cost) / mean_cost / len(runs)
            for (_, trajectory), reward in zip(runs, saving, strict=True):
                steps.extend(trajectory)
                adv.extend([reward] * len(trajectory))
        if not steps:
            continue
        Zp = np.zeros((len(steps), max(len(Z) for Z, _ in steps), d))
        valid = np.zeros(Zp.shape[:2], dtype=bool)
        for j, (Z, _) in enumerate(steps):
            Zp[j, : len(Z)] = Z
            valid[j, : len(Z)] = True
        chosen = np.array([i for _, i in steps])
        w = step(w, Zp, valid, chosen, np.array(adv), delta)
    return w


def linear(names: Sequence[str], w, b, mean, scale) -> Linear:
    """Build a scorer from explicit logit weights in standardized units."""
    model = Linear(names)
    weights = np.asarray(w, dtype=float)
    if weights.shape != (len(names),):
        raise ValueError("Provide one XCO weight per concept")
    model.leaves = [
        Leaf(np.asarray(mean, dtype=float), np.asarray(scale, dtype=float), weights, float(b))
    ]
    return model


def fit(
    problems,
    names: Sequence[str],
    idx,
    mean,
    scale,
    seed: int,
    tree: ModelTree | None = None,
    *,
    iters: int = 300,
    instances: int = 4,
    delta: float = 0.01,
) -> Linear | ModelTree:
    """Train from uniform logits. For a fitted tree, keep the splits fixed."""
    if not names or len(names) != len(idx) or len(set(idx)) != len(idx):
        raise ValueError("Select one distinct column per concept")
    if tree is not None and tree.names != list(names):
        raise ValueError("The training concepts must match the model tree columns")
    features = Features(idx, mean, scale, tree)
    width = len(names)
    dimension = width if tree is None else features.leaf_count * (width + 1)
    weights = _train(problems, features, dimension, seed, iters, instances, delta)
    if tree is None:
        return linear(names, weights, 0.0, features.mean, features.scale)
    tree.leaves = [
        Leaf(features.mean, features.scale, row[:-1], float(row[-1]))
        for row in weights.reshape(-1, width + 1)
    ]
    return tree
