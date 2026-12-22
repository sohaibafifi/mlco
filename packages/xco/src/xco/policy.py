"""Bind a fitted XCO scorer to a construction's concept vocabulary."""

from __future__ import annotations

import numpy as np

from .core import Problem, lexicographic, msx_profile, multistart, rollout
from .models import Scorer


class XCOPolicy:
    """Rank feasible candidates by the model, breaking ties with the problem baseline."""

    def __init__(self, problem: Problem, model: Scorer) -> None:
        self.problem = problem
        self.model = model
        unknown = set(model.names).difference(problem.concept_names)
        if unknown:
            raise ValueError(f"Unknown XCO concepts for this construction: {sorted(unknown)}")
        self.columns = [problem.concept_names.index(name) for name in model.names]
        self.score = lexicographic(self.raw, problem.baseline_score)

    def raw(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the model on the selected columns of the full concept matrix."""
        return self.model.score(X[:, self.columns])

    def solve(self, inst, *, starts: int | None = 1):
        """Construct once by default. Extra starts require an explicit low-level request."""
        if starts == 1:
            return rollout(self.problem, inst, self.score)
        return multistart(self.problem, inst, self.score, starts)

    def explain(self, inst, *, state=None, observe=None):
        """Return the greedy state and minimal sufficient explanation sizes per step."""
        return msx_profile(
            self.problem,
            inst,
            self.score,
            lambda X: self.model.contributions(X[:, self.columns]),
            state,
            raw=self.raw,
            observe=observe,
        )
