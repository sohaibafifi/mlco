"""Constructive policies over candidate concepts, imitation data and choice explanations."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, ClassVar, Protocol

import numpy as np

Score = Callable[[np.ndarray], np.ndarray]


class Problem(Protocol):
    """An empty action set ends construction. Each step must return a fresh state."""

    concept_names: ClassVar[list[str]]

    def sample(self, rng: np.random.Generator, /) -> Any: ...
    def initial(self, inst, /) -> Any: ...
    def starts(self, inst, /) -> list: ...
    def actions(self, inst, state, /) -> np.ndarray: ...
    def step(self, inst, state, action, /) -> Any: ...
    def cost(self, inst, state, /) -> float: ...
    def concepts(self, inst, state, actions, /) -> np.ndarray: ...
    def baseline_score(self, X, /) -> np.ndarray: ...
    def expert_mask(self, inst, state, actions, solution, /) -> np.ndarray: ...


def lexicographic(*scores: Score) -> Score:
    """Rank by decreasing priority, maximizing each score, then the candidate index."""

    def rank(X: np.ndarray) -> np.ndarray:
        order = np.lexsort([score(X) for score in reversed(scores)])
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        return ranks

    return rank


def rollout(
    problem: Problem,
    inst,
    score: Score,
    state=None,
    *,
    observe: Callable[[np.ndarray, np.ndarray], None] | None = None,
):
    """Maximize the move score. Observers see exactly the candidates used for selection."""
    state = problem.initial(inst) if state is None else state
    while len(actions := problem.actions(inst, state)):
        concepts = problem.concepts(inst, state, actions)
        scores = score(concepts)
        if observe is not None:
            observe(concepts, scores)
        state = problem.step(inst, state, actions[np.argmax(scores)])
    return state


def multistart(problem: Problem, inst, score: Score, k: int | None = None):
    """Return the cheapest greedy construction over the first k starts (default all)."""
    if k is not None and k < 1:
        raise ValueError("k must be positive or None")
    if k == 1:
        return rollout(problem, inst, score)
    starts = problem.starts(inst)[:k]
    return min(
        (rollout(problem, inst, score, s) for s in starts), key=lambda s: problem.cost(inst, s)
    )


def dataset(problem: Problem, insts: Iterable, solutions: Iterable, follow: Score | None = None):
    """Label candidate actions along expert trajectories.

    Follow the first consistent action or the highest scoring consistent action.
    Return the concept matrix, binary labels and one group ID per decision.
    A merge construction may run out of expert edges before all merges are exhausted.
    """
    rows, labels, groups = [], [], []
    for inst, sol in zip(insts, solutions, strict=True):
        state = problem.initial(inst)
        while len(actions := problem.actions(inst, state)):
            mask = problem.expert_mask(inst, state, actions, sol)
            valid = np.flatnonzero(mask)
            if not len(valid):
                break
            X = problem.concepts(inst, state, actions)
            rows.append(X)
            labels.append(mask)
            groups.append(np.full(len(actions), len(groups)))
            choice = valid[0] if follow is None else valid[np.argmax(follow(X[valid]))]
            state = problem.step(inst, state, actions[choice])
    if not rows:
        raise ValueError("No expert-consistent decisions in the training data")
    return np.vstack(rows), np.concatenate(labels).astype(int), np.concatenate(groups)


def top1(score: Score, X, y, groups) -> float:
    """Fraction of decisions where the highest scoring action is expert-consistent."""
    scores = score(X)
    decisions = np.split(np.arange(len(y)), np.flatnonzero(np.diff(groups)) + 1)
    return float(np.mean([y[i][np.argmax(scores[i])] for i in decisions]))


def msx(delta) -> tuple[list[int], list[int]]:
    """Minimal sufficient explanation for a positive logit difference.

    Following Juozapaitis et al. (2019), take just enough positive contributions
    to outweigh all disadvantages. Then find the smallest set of disadvantages
    that makes even the last positive contribution necessary. Dominance needs none.
    """
    delta = np.asarray(delta, dtype=float)
    disadvantage = -delta[delta < 0].sum()
    if disadvantage == 0:
        return [], []
    if delta.sum() <= 0:
        raise ValueError("MSX requires a positive preference")

    def sufficient(values, limit):
        chosen = []
        total = 0.0
        for index in np.argsort(-values, kind="stable"):
            if values[index] <= 0:
                break
            chosen.append(int(index))
            total += values[index]
            if total > limit:
                break
        return chosen, total

    plus, advantage = sufficient(delta, disadvantage)
    minus, _ = sufficient(-delta, advantage - delta[plus[-1]])
    return plus, minus


def tied(c) -> bool:
    """Treat logit differences within float32 summation error as ties."""
    c = np.asarray(c, dtype=float)
    return bool(abs((c[0] - c[1]).sum()) <= 1e-8 + 1e-5 * np.abs(c).sum())


def msx_profile(
    problem: Problem,
    inst,
    score: Score,
    contributions: Score,
    state=None,
    *,
    raw: Score | None = None,
    observe: Callable[[np.ndarray, list[int], list[int]], None] | None = None,
):
    """Explain a greedy rollout against each runner-up.

    Return the solution and (positive count, negative count, kind) per decision.
    Pass the raw scorer to detect probability saturation before tie-breaking.
    An observer receives the winning concept row and both sets of term indices.
    """
    records = []

    def record(X: np.ndarray, scores: np.ndarray) -> None:
        plus: list[int] = []
        minus: list[int] = []
        first = 0
        kind = "single"
        if len(X) > 1:
            first, second = np.argsort(-scores, kind="stable")[:2]
            pair = X[[first, second]]
            parts = contributions(pair)
            values = raw(pair) if raw is not None else scores[[first, second]]
            if tied(parts) or values[0] == values[1]:
                kind = "tie"
            else:
                plus, minus = msx(parts[0] - parts[1])
                kind = "msx" if plus else "dominance"
        records.append((len(plus), len(minus), kind))
        if observe is not None:
            observe(X[first], plus, minus)

    solution = rollout(problem, inst, score, state, observe=record)
    return solution, records
