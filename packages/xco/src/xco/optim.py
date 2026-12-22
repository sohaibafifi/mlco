"""Derivative-free optimization primitives shared by the routing trainers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

OPTIMIZERS = ("paired-dfo", "cma-es")
POPULATION = 16


def normalized_gap(gap: np.ndarray) -> np.ndarray:
    """Weight opposite perturbations by improvement, leaving exact ties at zero."""
    norm = np.linalg.norm(gap)
    return gap / norm if norm else np.zeros_like(gap)


def paired_dfo(
    evaluate: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    steps: int,
    batch: int,
    rng: np.random.Generator,
    leaves: int,
    vocabulary: int,
    columns: list[int],
) -> np.ndarray:
    """Opposite perturbations, one matched case per direction. Export the moving average."""
    dimension = leaves * len(columns)
    params = np.zeros(dimension)
    average = params.copy()
    for step in range(1, steps + 1):
        decay = 1 - 0.86 * step / steps
        # Draw before selecting columns so ablations share the retained directions.
        z = rng.standard_normal((batch, leaves, vocabulary))
        directions = z[:, :, columns].reshape(batch, dimension)
        shift = 0.125 * decay * directions
        gap = evaluate(params + shift, params - shift)
        params += 0.024 * decay * (normalized_gap(gap) @ directions)
        average += max(0.025, 1 / step) * (params - average)
    return average


def cma_strategy(dimension: int, sigma: float, randn: Callable):
    """Set up full-covariance pycma with a caller-owned random stream."""
    try:
        import cma
    except ModuleNotFoundError as error:
        raise ImportError("Install xco[cma] to train with CMA-ES") from error

    # pycma otherwise seeds the process-global RNG, including a time seed for zero.
    return cma.CMAEvolutionStrategy(
        np.zeros(dimension),
        sigma,
        dict(
            popsize=POPULATION,
            seed=np.nan,
            randn=randn,
            verbose=-9,
            verb_log=0,
            verb_disp=0,
        ),
    )


def cma_mean(
    evaluate: Callable[[int, np.ndarray], np.ndarray],
    *,
    dimension: int,
    steps: int,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Minimize losses on fresh shared batches and return the final distribution mean."""
    es = cma_strategy(dimension, sigma, lambda *shape: rng.standard_normal(shape))
    for step in range(1, steps + 1):
        candidates = es.ask()
        loss = evaluate(step, np.asarray(candidates))
        if loss.shape != (POPULATION,) or not np.isfinite(loss).all():
            raise ValueError("CMA-ES needs one finite loss per candidate")
        if np.ptp(loss) > 0:  # no rank information on a flat batch
            es.tell(candidates, loss.tolist())
    return np.asarray(es.mean).copy()
