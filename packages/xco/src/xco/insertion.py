"""Packed insertion rules and the historical training-only predicate discovery."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .core import rollout
from .models import Leaf, Split
from .optim import OPTIMIZERS
from .rule import Rule
from .solve import routing_policy

if TYPE_CHECKING:
    from .tree_data import Evaluator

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


def _leaf(coefficients: np.ndarray) -> Leaf:
    width = len(coefficients) - 1
    return Leaf(np.zeros(width), np.ones(width), coefficients[:-1], float(coefficients[-1]))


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


def _proposals(model: Rule, cases: list, group: int) -> list[_Cut]:
    """Use the four most competitive moves at every step of each training case."""
    samples = []
    for case in cases:
        policy = routing_policy(case, model)

        def observe(concepts: np.ndarray, scores: np.ndarray, columns=policy.columns) -> None:
            top = np.argsort(-scores, kind="stable")[:4]
            samples.append(concepts[top][:, columns])

        rollout(policy.problem, case, policy.score, observe=observe)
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


@dataclass(frozen=True)
class Screen:
    probes: int
    rounds: tuple[int, ...]


def _discover(
    kernel: Evaluator, parent: Rule, seed: int, screen: Screen
) -> tuple[list[_Cut], list[dict]]:
    """Screen predicates by complete greedy costs. Discard all temporary offsets."""
    probe = parent
    cuts, history = [], []
    for index, group in enumerate((0, 1, 0, 1, 0)):
        before = kernel.scored
        cases, batches = kernel.task.screening(
            [seed, 15206002, index], screen.probes, screen.rounds
        )
        candidates = _proposals(probe, cases, group)
        kernel.scored += len(cases)
        if not candidates:
            raise ValueError(f"No eligible predicate at stage {index + 1}")
        sizes = []
        for batch in batches:
            sizes.append(len(candidates))
            trees = np.stack([_pack(_split(probe, cut)) for cut in candidates])
            totals = kernel.evaluate(batch, trees).sum(axis=1)
            # Fleet is identically zero outside VRPTW. Preserve historical stable ties.
            order = np.lexsort((totals[:, 1], totals[:, 0]))
            candidates = [candidates[i] for i in order[: max(2, len(candidates) // 8)]]
        cut = candidates[0]
        probe = _split(probe, cut)
        cuts.append(replace(cut, shift=0.0))
        history.append(
            dict(
                leaf=cut.leaf,
                concept=probe.names[cut.column],
                threshold=cut.threshold,
                probe_shift=cut.shift,
                candidates=sizes,
                screening=kernel.scored - before,
            )
        )
    return cuts, history


def _schedule(cuts: list[_Cut], steps: int) -> dict[int, _Cut]:
    return {1 + 3 * i * steps // 20: cut for i, cut in enumerate(cuts)}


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
    # Delay the import: the common trainer also uses these packed-rule primitives.
    from .tree import _fit

    return _fit(
        "cvrp",
        seed,
        optimizer,
        "full" if width == 21 else "no_mutual",
        updates,
        batch,
        workers,
        Screen(_SPLIT_SAMPLES, _SCREEN_BATCHES),
        None,
    )
