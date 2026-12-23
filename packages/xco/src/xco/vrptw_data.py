"""Synthetic CVRPTW50 training batches, independent of all benchmark inputs."""

import numpy as np

from .routing import TimeWindowInstance

DISTRIBUTIONS = ("solomon", "original")


def _solomon_data(key, batch, n=50):
    """Solomon-inspired C1, C2, R1, R2, RC1, RC2 regimes in that order."""
    rng = np.random.default_rng(key)
    m = n + 1
    f = rng.integers(0, 6, batch)
    cl = f < 2
    mix = f >= 4

    def choose(values):
        return np.array(values, dtype=float)[f]

    q = choose([200, 700, 200, 1000, 200, 1000])
    H = choose([1236, 3390, 230, 1000, 240, 960])
    service = np.where(cl, 90.0, 10.0)
    side = choose([90, 90, 70, 70, 80, 80])[:, None, None]
    xy = rng.random((batch, m, 2))
    centers = rng.uniform(0.09, 0.91, (batch, 6, 2))
    label = rng.integers(0, 6, (batch, m))
    cluster = np.clip(
        centers[np.arange(batch)[:, None], label] + rng.normal(0, 0.044, (batch, m, 2)), 0, 1
    )
    is_cluster = cl[:, None] | (mix[:, None] & (rng.random((batch, m)) < 0.5))
    xy = np.where(is_cluster[..., None], cluster, xy)
    xy[:, 0] = rng.uniform(0.43, 0.57, (batch, 2))
    xy *= side
    D = np.linalg.norm(xy[:, :, None] - xy[:, None, :], axis=-1)
    radius = D[:, 0, :]
    d = np.where(
        cl[:, None],
        rng.choice([10.0, 20.0, 30.0, 40.0, 50.0], (batch, m), p=[0.48, 0.31, 0.14, 0.05, 0.02]),
        np.where(mix[:, None], rng.integers(1, 34, (batch, m)), rng.integers(1, 29, (batch, m))),
    )
    s = np.broadcast_to(service[:, None], (batch, m)).copy()
    d[:, 0] = 0.0
    s[:, 0] = 0.0
    # C cases correlate time and location by staggering service slots within spatial groups.
    # R and RC use independent window centres. Each customer alone must fit with a return.
    latest = H[:, None] - radius - s
    span = latest - radius
    centre = rng.random((batch, m))
    order = np.argsort(np.argsort(label + rng.random((batch, m)), axis=1), axis=1)
    slots = ((order % 10) + rng.uniform(0.1, 0.9, (batch, m))) / 10
    centre = np.where(cl[:, None], slots, centre)
    centre = radius + centre * span
    widths = np.array(
        [
            [60, 90, 180, 360],
            [160, 320, 640, 960],
            [10, 30, 60, 120],
            [100, 180, 300, 500],
            [30, 60, 90, 120],
            [120, 180, 300, 480],
        ]
    )
    width = widths[f, rng.integers(0, 4, batch)][:, None] * rng.uniform(0.85, 1.15, (batch, m))
    # Exactly one of 25,50,75 or 100% constrained in expectation; more fully constrained C.
    density = rng.choice([0.25, 0.5, 0.75, 1.0], batch)
    density = np.where(cl & (rng.random(batch) < 0.5), 1.0, density)
    tight = rng.random((batch, m)) < density[:, None]
    a = np.where(tight, np.maximum(0.0, centre - width / 2), 0.0)
    b = np.where(tight, np.minimum(latest, centre + width / 2), np.floor(latest + 1e-10))
    a[:, 0] = 0.0
    b[:, 0] = H
    return xy, D, np.stack([d, a, b, s], 1), q


def solomon_instances(key: list[int], batch: int) -> list[TimeWindowInstance]:
    xy, D, attrs, q = _solomon_data([347800, *key], batch)
    return [
        TimeWindowInstance(xy[i], D[i], d, q[i], a, b, s) for i, (d, a, b, s) in enumerate(attrs)
    ]


def _original(key, batch, n=50):
    """Mixed geometries and window widths from the first study."""
    rng = np.random.default_rng(key)
    m = n + 1
    xy = rng.random((batch, m, 2)) * 100
    centers = rng.uniform(8, 92, (batch, 7, 2))
    clustered = centers[np.arange(batch)[:, None], rng.integers(7, size=(batch, m))] + rng.normal(
        0, 4, (batch, m, 2)
    )
    mix = rng.choice([0.0, 0.5, 1.0], (batch, 1))
    xy = np.where((rng.random((batch, m)) < mix)[..., None], np.clip(clustered, 0, 100), xy)
    xy[:, 0, :] = rng.uniform(25, 75, (batch, 2))
    D = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
    radius = D[:, 0, :]
    d = rng.integers(1, 10, (batch, m)).astype(float)
    d[:, 0] = 0
    q = rng.choice([40.0, 55.0, 80.0, 130.0, 200.0], (batch, 1))
    service = rng.choice([5.0, 10.0, 15.0, 30.0, 70.0], (batch, 1))
    s = np.repeat(service, m, axis=1)
    s[:, 0] = 0
    horizon = np.maximum(
        radius.max(1, keepdims=True) * 2 + service + 50,
        (service + rng.uniform(12, 30, (batch, 1))) * rng.uniform(7, 35, (batch, 1)),
    )
    latest = horizon - radius - s
    center = radius + (latest - radius) * rng.random((batch, m))
    width = np.exp(rng.uniform(np.log(12), np.log(170), (batch, m)))
    wide = rng.random((batch, m)) < rng.choice([0, 0.25, 0.5, 0.75], (batch, 1))
    a = np.where(wide, 0, np.maximum(0, center - width / 2))
    b = np.where(wide, latest, np.minimum(latest, center + width / 2))
    a[:, 0] = 0
    b[:, 0] = horizon[:, 0]
    return D, np.stack([d, a, b, s], 1), q.ravel()


def sample(distribution: str, key: list[int], batch: int):
    """Return distances, [demand, ready, due, service], and vehicle capacities."""
    if distribution == "solomon":
        return _solomon_data([347800, *key], batch)[1:]
    if distribution == "original":
        return _original(key, batch)
    raise ValueError(f"Unknown training distribution {distribution!r}")
