"""Log sum-product over partial injections, batched across clock hypotheses."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


@dataclass
class Posterior:
    clock: np.ndarray
    ending: np.ndarray
    breaks: np.ndarray
    pairs: np.ndarray
    edge_clock: np.ndarray
    peak: int
    visits: int


def redraw(before, log_odds):
    # State 0 has never reset. A redraw sends its mass uniformly across
    # clocks in state 1. Paths already in state 1 can only stay there.
    injected = np.logaddexp.reduce(before[0]) + log_odds
    old = before[1] if len(before) == 2 else -np.inf
    return np.stack((before[0], np.logaddexp(old, np.full_like(before[0], injected))))


def undo_redraw(before, after, mass, log_odds):
    injected = np.logaddexp.reduce(before[0]) + log_odds
    switched = (mass[1] * np.exp(injected - after[1])).sum()
    previous = np.empty_like(before)
    previous[0] = mass[0] + switched * softmax(before[0])
    if len(before) == 2:
        previous[1] = mass[1] * np.exp(before[1] - after[1])
    return previous, switched


def solve(rows, targets, log_weights, *, exclusive=True, limit=200000, reset_prior=0.0):
    """Rows contain edge indices, targets[e] is an integer right endpoint.

    States hold only occupied targets with future edges. The skip arc has
    weight one. The reverse pass redistributes mass to incoming arcs.
    """
    if (
        log_weights.ndim != 2
        or log_weights.shape[0] != len(targets)
        or not np.isfinite(log_weights).all()
        or not log_weights.shape[1]
    ):
        raise ValueError("invalid edge scores")
    if not 0 <= reset_prior < 1:
        raise ValueError("reset prior must be in [0,1)")
    clock_count = log_weights.shape[1]
    breaks = np.zeros(max(len(rows) - 1, 0))
    use_reset = reset_prior > 0 and len(rows) > 1
    if use_reset:
        # Divide every trajectory by the no-redraw prior. Each break has
        # equal prior mass and its second clock has a uniform prior.
        log_odds = (
            np.log(reset_prior)
            - np.log1p(-reset_prior)
            - np.log(len(breaks) * clock_count)
        )
    last = {}
    for i, row in enumerate(rows):
        for e in row:
            last[targets[e]] = i
    expire = [set() for _ in rows]
    for target, i in last.items():
        expire[i].add(target)
    empty = frozenset()
    layers = [{empty: np.zeros((1, clock_count))}]
    raw = []
    visits = 0
    peak = 1

    def transitions(i, used):
        retained = used - expire[i]
        yield retained, None
        for edge in rows[i]:
            j = targets[edge]
            if not exclusive or j not in used:
                future = retained | {j} if exclusive and last[j] > i else retained
                yield future, edge

    for i in range(len(rows)):
        after = {}
        for used, base in layers[-1].items():
            for new, e in transitions(i, used):
                visits += 1
                if visits > limit:
                    raise ValueError(
                        "frontier exceeds arc budget, shorten the catalog window"
                    )
                score = base if e is None else base + log_weights[e]
                after[new] = np.logaddexp(after[new], score) if new in after else score
        peak = max(peak, len(after))
        raw.append(after)
        if use_reset and i < len(breaks):
            after = {key: redraw(value, log_odds) for key, value in after.items()}
        layers.append(after)

    end = softmax(layers[-1][empty])
    edge_clock = np.zeros_like(log_weights, dtype=float)
    mass = {empty: end}
    for i in reversed(range(len(rows))):
        if use_reset and i < len(breaks):
            for state, suffix in mass.items():
                mass[state], probability = undo_redraw(
                    raw[i][state], layers[i + 1][state], suffix, log_odds
                )
                breaks[i] += probability
        before = {}
        for used, base in layers[i].items():
            total = np.zeros_like(base)
            for new, e in transitions(i, used):
                score = base if e is None else base + log_weights[e]
                flow = mass[new] * np.exp(score - raw[i][new])
                if e is not None:
                    edge_clock[e] += flow.sum(axis=0)
                total += flow
            before[used] = total
        mass = before
    return Posterior(
        mass[empty][0],
        end.sum(axis=0),
        breaks,
        edge_clock.sum(axis=1),
        edge_clock,
        peak,
        visits,
    )
