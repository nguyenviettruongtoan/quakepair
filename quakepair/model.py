from dataclasses import dataclass
import numpy as np
from .frontier import solve

GRID = np.arange(-12.0, 13.0)
BONUS = 9.0


@dataclass
class Graph:
    source: np.ndarray
    target: np.ndarray
    rows: list[list[int]]
    nright: int
    dt: np.ndarray
    km: np.ndarray
    dm: np.ndarray

    def scores(self, bonus=BONUS, magnitude=True):
        static = bonus - 0.5 * (self.km / 3.0) ** 2
        if magnitude:
            static -= 0.5 * (self.dm / 0.45) ** 2
        return static[:, None] - 0.5 * ((self.dt[:, None] - GRID) / 2.0) ** 2

    def infer(self, bonus=BONUS, magnitude=True, exclusive=True, reset_prior=0.0):
        return solve(
            self.rows,
            self.target,
            self.scores(bonus, magnitude),
            exclusive=exclusive,
            reset_prior=reset_prior,
        )

    def unmatched(self, probabilities):
        left = np.bincount(self.source, weights=probabilities, minlength=len(self.rows))
        right = np.bincount(self.target, weights=probabilities, minlength=self.nright)
        return np.clip(1 - left, 0, 1), np.clip(1 - right, 0, 1)


def distances(a, b):
    """Great-circle distance in km, including points across the dateline."""
    lat, lon = np.deg2rad(a)
    lats, lons = np.deg2rad(b.T)
    h = (
        np.sin((lats - lat) / 2) ** 2
        + np.cos(lat) * np.cos(lats) * np.sin((lons - lon) / 2) ** 2
    )
    return 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def candidates(left, right):
    """Build a time-banded sparse bipartite graph without consulting event IDs."""
    a, b = left.values, right.values
    lower = b[:, 0].searchsorted(a[:, 0] - 22)
    upper = b[:, 0].searchsorted(a[:, 0] + 22, side="right")
    if (upper - lower).sum() > 2000000:
        raise ValueError("too many temporal candidates")
    source = []
    target = []
    km = []
    rows = []
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        d = distances(a[i, 1:3], b[lo:hi, 1:3])
        keep = np.flatnonzero(d <= 15.0)
        rows.append(list(range(len(target), len(target) + len(keep))))
        source.extend([i] * len(keep))
        target.extend(lo + keep)
        km.extend(d[keep])
        if len(target) > 100000:
            raise ValueError("more than 100000 edges")
    u = np.asarray(source, dtype=int)
    v = np.asarray(target, dtype=int)
    delta = b[v] - a[u]
    return Graph(u, v, rows, len(b), delta[:, 0], np.asarray(km), delta[:, 3])


def decide(graph, p, threshold=0.5):
    if not 0.5 <= threshold <= 1:
        raise ValueError("threshold must be in [0.5,1]")
    # Strict majority is already injective for exact marginals. Resolve
    # numerical ties defensively or conflicts in the independent ablation.
    accepted = []
    left = set()
    right = set()
    for e in np.argsort(-p, kind="stable"):
        if threshold == 1 or p[e] <= threshold:
            break
        i, j = graph.source[e], graph.target[e]
        if i not in left and j not in right:
            accepted.append(int(e))
            left.add(i)
            right.add(j)
    return accepted
