"""Linear XCO scores and model trees with standardized linear leaves.

Training and JSON inference use the same evaluator. Only fitting needs sklearn.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from scipy.special import expit, logit


@dataclass(frozen=True, slots=True)
class Leaf:
    """Affine logit in standardized concept units."""

    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float

    def __post_init__(self) -> None:
        if (
            self.mean.ndim != 1
            or self.mean.shape != self.scale.shape
            or self.mean.shape != self.weights.shape
        ):
            raise ValueError("Expected one XCO weight, mean and scale per concept")
        if not (
            np.isfinite([self.mean, self.scale, self.weights]).all() and np.isfinite(self.bias)
        ):
            raise ValueError("XCO parameters must be finite")
        if np.any(self.scale <= 0):
            raise ValueError("XCO scales must be positive")

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> Leaf:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        if np.all(y == y[0]):
            # A pure leaf has no separating direction. Keep its intercept finite.
            width = X.shape[1]
            bias = float(logit(np.clip(float(y[0]), 1e-9, 1 - 1e-9)))
            return cls(np.zeros(width), np.ones(width), np.zeros(width), bias)
        scaler = StandardScaler()
        fit = LogisticRegression(max_iter=1000, random_state=0).fit(scaler.fit_transform(X), y)
        return cls(
            np.asarray(scaler.mean_),
            np.asarray(scaler.scale_),
            fit.coef_[0],
            float(fit.intercept_[0]),
        )

    def evaluate(self, X: np.ndarray, *, parts: bool) -> np.ndarray:
        standardized = (X - self.mean) / self.scale
        if parts:
            return np.column_stack((standardized * self.weights, np.full(len(X), self.bias)))
        return standardized @ self.weights + self.bias


@dataclass(frozen=True, slots=True)
class Split:
    """A branch tests a raw concept. Integer children index the leaf parameters."""

    column: int
    threshold: float
    left: Split | int
    right: Split | int


class Scorer:
    """A linear rule is a tree with one leaf. Larger scores win."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = list(names)
        if (
            not self.names
            or not all(isinstance(n, str) and n for n in self.names)
            or len(self.names) != len(set(self.names))
        ):
            raise ValueError("XCO requires distinct nonempty concept names")
        self.root: Split | int = 0
        self.leaves: list[Leaf] = []
        self.probability = False

    @property
    def scorer_kind(self) -> str:
        return "mtree_linear" if isinstance(self.root, Split) else "linear"

    def apply(self, X: np.ndarray) -> np.ndarray:
        """Return the leaf index for each row."""
        ids = np.empty(len(X), dtype=int)

        def visit(node: Split | int, rows: np.ndarray) -> None:
            if isinstance(node, int):
                ids[rows] = node
                return
            # sklearn trees quantize the input to float32 before comparing to a double.
            values = X[rows, node.column].astype(np.float32).astype(np.float64)
            left = values <= node.threshold
            visit(node.left, rows[left])
            visit(node.right, rows[~left])

        visit(self.root, np.arange(len(X)))
        return ids

    def _rows(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.names) or not np.isfinite(X).all():
            raise ValueError(f"Expected finite rows with {len(self.names)} XCO concepts")
        return X

    def _training_data(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X, y = self._rows(X), np.asarray(y)
        if not len(X) or y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
            raise ValueError("XCO needs training rows with one binary label per candidate")
        return X, y

    def _evaluate(self, X: np.ndarray, *, parts: bool) -> np.ndarray:
        if not self.leaves:
            raise ValueError("Fit the XCO scorer before evaluating it")
        X = self._rows(X)
        if len(self.leaves) == 1:
            result = self.leaves[0].evaluate(X, parts=parts)
        else:
            ids = self.apply(X)
            result = np.empty((len(X), X.shape[1] + 1) if parts else (len(X),))
            for i, leaf in enumerate(self.leaves):
                rows = ids == i
                if rows.any():
                    result[rows] = leaf.evaluate(X[rows], parts=parts)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite XCO score")
        return result

    def score(self, X: np.ndarray) -> np.ndarray:
        logits = self._evaluate(X, parts=False)
        return expit(logits) if self.probability else logits

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """One logit contribution per concept, with the leaf intercept last."""
        return self._evaluate(X, parts=True)

    def describe(self) -> str:
        """Show splits and affine logits in original concept units."""

        def render(node: Split | int, indent: str) -> str:
            if isinstance(node, Split):
                return (
                    f"{indent}if {self.names[node.column]} <= {node.threshold:.6g}:\n"
                    f"{render(node.left, indent + '  ')}\n{indent}else:\n"
                    f"{render(node.right, indent + '  ')}"
                )
            leaf = self.leaves[node]
            weights = leaf.weights / leaf.scale
            terms = "".join(
                f" {w:+.6g} * {name}" for name, w in zip(self.names, weights, strict=True) if w
            )
            return f"{indent}logit = {leaf.bias - weights @ leaf.mean:.6g}{terms}"

        if not self.leaves:
            raise ValueError("Fit the XCO scorer before describing it")
        return render(self.root, "")


class Linear(Scorer):
    """Binary imitation uses probabilities. Greedy optimization uses raw logits."""

    @classmethod
    def from_weights(cls, names: Sequence[str], weights, bias, mean, scale) -> Self:
        """Build a portable raw-logit scorer from standardized coefficients."""
        model = cls(names)
        leaf = Leaf(
            np.asarray(mean, float),
            np.asarray(scale, float),
            np.asarray(weights, float),
            float(bias),
        )
        if len(leaf.weights) != len(model.names):
            raise ValueError("Provide one XCO weight per concept")
        model.leaves = [leaf]
        return model

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        self.leaves = [Leaf.fit(*self._training_data(X, y))]
        self.probability = True
        return self


class ModelTree(Scorer):
    """Fit splits on raw concepts, then fit a separate logit in each leaf."""

    def __init__(
        self,
        names: Sequence[str],
        *,
        depth: int = 2,
        min_leaf: int = 2000,
        split_on: Sequence[str] | None = None,
    ) -> None:
        super().__init__(names)
        self.depth, self.min_leaf = depth, min_leaf
        self.columns = [self.names.index(c) for c in (self.names if split_on is None else split_on)]
        if not self.columns or len(set(self.columns)) != len(self.columns):
            raise ValueError("Choose distinct XCO split columns")

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        from sklearn.tree import DecisionTreeClassifier

        X, y = self._training_data(X, y)
        features = X[:, self.columns]
        classifier = DecisionTreeClassifier(
            max_depth=self.depth, min_samples_leaf=self.min_leaf, random_state=0
        )
        classifier.fit(features, y)
        tree = classifier.tree_
        assigned = classifier.apply(features)
        leaves: list[Leaf] = []

        def convert(node: int) -> Split | int:
            if tree.children_left[node] == -1:
                rows = assigned == node
                leaves.append(Leaf.fit(X[rows], y[rows]))
                return len(leaves) - 1
            return Split(
                self.columns[tree.feature[node]],
                float(tree.threshold[node]),
                convert(tree.children_left[node]),
                convert(tree.children_right[node]),
            )

        self.root = convert(0)
        self.leaves = leaves
        return self
