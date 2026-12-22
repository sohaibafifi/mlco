"""Geometric concepts shared by routing constructions."""

import numpy as np


def distance_scale(distances: np.ndarray) -> float:
    """Mean nearest-neighbour distance. Use unit scale when all neighbours coincide."""
    return float(np.partition(distances, 1, axis=1)[:, 1].mean()) or 1.0


def crossings(xy: np.ndarray, P: np.ndarray, Q: np.ndarray, block: int = 512) -> np.ndarray:
    """Count segments in Q properly crossing each segment in P.

    Sharing an endpoint does not count. Cache orientations by unique node
    and line, then process candidate segments in blocks.
    """

    def side(a, b, c):
        return np.sign(
            (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
            - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
        )

    out = np.zeros(len(P), dtype=int)
    if not len(P) or not len(Q):
        return out
    qn, qi = np.unique(Q, return_inverse=True)
    qi = qi.reshape(Q.shape)
    pn, pi = np.unique(P, return_inverse=True)
    pi = pi.reshape(P.shape)
    edge_side = side(xy[Q[:, 0]][None], xy[Q[:, 1]][None], xy[pn][:, None]).astype(np.int8)
    for s in range(0, len(P), block):
        p, ip = P[s : s + block], pi[s : s + block]
        segment_side = side(xy[p[:, 0]][:, None], xy[p[:, 1]][:, None], xy[qn][None]).astype(
            np.int8
        )
        out[s : s + block] = (
            (segment_side[:, qi[:, 0]] * segment_side[:, qi[:, 1]] < 0)
            & (edge_side[ip[:, 0]] * edge_side[ip[:, 1]] < 0)
        ).sum(1)
    return out
