"""Baselines, ablations and scores. Test labels enter only in metrics."""

from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from quakepair.model import GRID, candidates, decide


def assignment(g, score):
    # A zero-valued real cell can always be discarded after solving.
    matrix = np.zeros((len(g.rows), g.nright))
    matrix[g.source, g.target] = np.maximum(score, 0.0)
    row, col = linear_sum_assignment(matrix, maximize=True)
    chosen = np.zeros_like(matrix, dtype=bool)
    chosen[row, col] = True
    return np.flatnonzero(chosen[g.source, g.target] & (score > 0))


def split_vote(g, scores):
    """Maximize summed kernel votes with one free breakpoint in left order."""
    votes = np.zeros((len(g.rows), len(GRID)))
    np.add.at(votes, g.source, np.exp(scores))
    prefix = np.vstack((np.zeros(len(GRID)), np.cumsum(votes, axis=0)))
    suffix = prefix[-1] - prefix
    cut = int(np.argmax(prefix.max(axis=1) + suffix.max(axis=1)))
    offsets = np.where(g.source < cut, prefix[cut].argmax(), suffix[cut].argmax())
    return assignment(g, scores[np.arange(len(g.source)), offsets])


def metrics(g, left, right, chosen, prob=None):
    truth = set(left.ids) & set(right.ids)
    valid = np.array(
        [left.ids[i] == right.ids[j] for i, j in zip(g.source, g.target)], dtype=bool
    )
    tp = int(valid[np.asarray(chosen, dtype=int)].sum())
    result = dict(
        truth=len(truth), eligible=int(valid.sum()), selected=len(chosen), tp=tp
    )
    if prob is not None:
        # Multiclass score for each early event: right ID or no counterpart.
        skip = g.unmatched(prob)[0]
        actual = np.array([k not in truth for k in left.ids])
        loss = (skip - actual) ** 2 + np.bincount(
            g.source, weights=(prob - valid) ** 2, minlength=len(g.rows)
        )
        # A true target outside the gate has an omitted class with probability 0.
        result["brier"] = float((loss.sum() + len(truth) - valid.sum()) / len(left.ids))
    return result


def evaluate(left, right, bonus, confirm=False):
    start = perf_counter()
    g = candidates(left, right)
    p = g.infer(bonus)
    duration = perf_counter() - start
    mode = int(p.clock.argmax())
    scores = g.scores(bonus)
    # Kernel vote across all viable pairs then one global assignment.
    vote = int(np.exp(scores).sum(axis=0).argmax())
    # Monotone transform accepts exactly positive scores at threshold 0.5.
    greedy = decide(g, 1 / (1 + np.exp(-scores[:, 12])))
    methods = {
        "greedy": (greedy, None),
        "fixed": (assignment(g, scores[:, 12]), None),
        "vote": (assignment(g, scores[:, vote]), None),
        "mode": (assignment(g, scores[:, mode]), None),
    }
    for name, prob in [
        ("plug", p.edge_clock[:, mode] / p.clock[mode]),
        ("no_mag", g.infer(bonus, magnitude=False).pairs),
        ("independent", g.infer(bonus, exclusive=False).pairs),
        ("joint", p.pairs),
    ]:
        methods[name] = (decide(g, prob), prob)
    if confirm:
        methods["split_vote"] = (split_vote(g, scores), None)
        timer = perf_counter()
        adaptive = candidates(left, right).infer(bonus, reset_prior=0.25)
        adaptive_duration = perf_counter() - timer
        methods["adaptive"] = (decide(g, adaptive.pairs), adaptive.pairs)
    for name, (edges, prob) in methods.items():
        detail = dict(
            method=name,
            brier="",
            peak="",
            visits="",
            ms="",
            estimated="",
            redraw="",
            final_offset="",
        )
        if name == "joint":
            detail.update(
                peak=p.peak,
                visits=p.visits,
                ms=round(duration * 1000, 4),
                estimated=round(float(p.clock @ GRID), 5),
            )
        if name == "adaptive":
            detail.update(
                peak=adaptive.peak,
                visits=adaptive.visits,
                ms=round(adaptive_duration * 1000, 4),
                estimated=round(float(adaptive.clock @ GRID), 5),
                redraw=float(adaptive.breaks.sum()),
                final_offset=round(float(adaptive.ending @ GRID), 5),
            )
        yield dict(
            left=len(left.ids),
            right=len(right.ids),
            edges=len(g.target),
            **(detail | metrics(g, left, right, edges, prob))
        )
