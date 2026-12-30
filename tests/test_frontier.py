"""Enumeration uses no frontier pruning and iterates over all clock paths."""

from itertools import product
import unittest
import numpy as np

from quakepair.frontier import solve


def enumerate_all(rows, targets, scores, prior):
    n = len(rows)
    m = scores.shape[1]
    if n == 1:
        prior = 0
    paths = [(None, [s] * n, (1 - prior) / m) for s in range(m)]
    if n > 1:
        paths.extend(
            (k, [a] * k + [b] * (n - k), prior / (n - 1) / m**2)
            for k in range(1, n)
            for a, b in product(range(m), repeat=2)
        )
    first = np.zeros(m)
    last = np.zeros(m)
    breaks = np.zeros(n - 1)
    edge = np.zeros_like(scores)
    z = 0.0
    for selection in product(*[[None] + row for row in rows]):
        endpoints = [targets[e] for e in selection if e is not None]
        if len(set(endpoints)) != len(endpoints):
            continue
        for k, clocks, mass in paths:
            weight = mass * np.exp(
                sum(scores[e, c] for e, c in zip(selection, clocks) if e is not None)
            )
            z += weight
            first[clocks[0]] += weight
            last[clocks[-1]] += weight
            if k is not None:
                breaks[k - 1] += weight
            for e, c in zip(selection, clocks):
                if e is not None:
                    edge[e, c] += weight
    return [x / z for x in (first, last, breaks, edge)]


class TestFrontier(unittest.TestCase):
    def test_enumeration(self):
        rng = np.random.default_rng(451)
        for trial in range(120):
            rows = []
            targets = []
            for i in range(1 + trial % 4):
                start = len(targets)
                targets.extend(np.flatnonzero(rng.random(4) < 0.54))
                rows.append(list(range(start, len(targets))))
            scores = rng.normal(0, 2, (len(targets), 3))
            prior = [0, 0.25, 0.85][trial % 3]
            p = solve(rows, targets, scores, reset_prior=prior)
            reference = enumerate_all(rows, targets, scores, prior)
            for computed, expected in zip(
                (p.clock, p.ending, p.breaks, p.edge_clock), reference
            ):
                np.testing.assert_allclose(computed, expected, atol=2e-12, rtol=2e-12)

    def test_shared_endpoint_and_symmetry(self):
        weights = np.zeros((2, 3))
        exact = solve([[0], [1]], [3, 3], weights)
        relaxed = solve([[0], [1]], [3, 3], weights, exclusive=False)
        np.testing.assert_allclose(exact.pairs, 1 / 3)
        np.testing.assert_allclose(relaxed.pairs, 0.5)

    def test_neutral(self):
        p = solve([[]] * 11, [], np.zeros((0, 5)), reset_prior=0.3)
        np.testing.assert_allclose(p.breaks, 0.03)
        np.testing.assert_allclose(p.clock, 0.2)

    def test_budget_and_invalid_scores(self):
        with self.assertRaises(ValueError):
            solve([[0]], [0], np.zeros((1, 3)), limit=1)
        with self.assertRaises(ValueError):
            solve([[0]], [0], np.array([[np.nan]]))
        with self.assertRaises(ValueError):
            solve([], [], np.zeros((0, 2)), reset_prior=1)

    def test_large_log_values(self):
        p = solve(
            [[0], [1]],
            [0, 1],
            np.array([[5000.0, -5000.0], [-5000.0, 5000.0]]),
            reset_prior=0.1,
        )
        np.testing.assert_allclose(p.breaks, [1.0])
        np.testing.assert_allclose(p.pairs, [1.0, 1.0])
