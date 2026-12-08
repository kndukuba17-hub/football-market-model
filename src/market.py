"""Turning bookmaker prices into probabilities, honestly.

A price list does not sum to 1. The excess is the bookmaker's margin (the overround), and
how you remove it changes the probabilities you get - most of all in the tails, which is
exactly where a betting operation makes or loses money. Three methods are implemented so
the difference can be measured rather than assumed.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def implied(odds: np.ndarray) -> np.ndarray:
    """Raw implied probabilities from decimal odds. These sum to >1."""
    return 1.0 / np.clip(odds, 1.0 + EPS, None)


def overround(odds: np.ndarray) -> np.ndarray:
    """Booksum - 1. Typically 0.04-0.08 on a major football market."""
    return implied(odds).sum(axis=1) - 1.0


def devig_multiplicative(odds: np.ndarray) -> np.ndarray:
    """Divide every implied probability by the booksum.

    Simple and by far the most common. It removes margin *proportionally*, which assumes
    the bookmaker loads every outcome equally - and that assumption is known to be wrong:
    margin is concentrated on longshots.
    """
    p = implied(odds)
    return p / p.sum(axis=1, keepdims=True)


def devig_additive(odds: np.ndarray) -> np.ndarray:
    """Subtract the margin equally from each outcome.

    The opposite assumption: every selection carries the same absolute load. Favourites
    come out longer than under multiplicative, longshots shorter.
    """
    p = implied(odds)
    n = p.shape[1]
    q = p - (p.sum(axis=1, keepdims=True) - 1.0) / n
    return np.clip(q, EPS, None) / np.clip(q, EPS, None).sum(axis=1, keepdims=True)


def devig_shin(odds: np.ndarray, iters: int = 60) -> np.ndarray:
    """Shin (1992): margin as compensation for insider trading.

    Solves for z, the assumed proportion of informed money. It yields more margin on
    longshots than on favourites, which is what the favourite-longshot bias actually looks
    like in data - so it tends to be the most faithful of the three.
    """
    p = implied(odds)
    book = p.sum(axis=1, keepdims=True)
    z = np.full((p.shape[0], 1), 0.01)
    for _ in range(iters):
        root = np.sqrt(np.clip(z**2 + 4 * (1 - z) * p**2 / book, EPS, None))
        q = (root - z) / (2 * (1 - z))
        s = q.sum(axis=1, keepdims=True)
        z = np.clip(z + 0.5 * (s - 1.0), 1e-6, 0.2)   # damped update keeps it stable
    root = np.sqrt(np.clip(z**2 + 4 * (1 - z) * p**2 / book, EPS, None))
    q = (root - z) / (2 * (1 - z))
    return np.clip(q, EPS, None) / np.clip(q, EPS, None).sum(axis=1, keepdims=True)


DEVIG = {"multiplicative": devig_multiplicative,
         "additive": devig_additive,
         "shin": devig_shin}


# ---------------------------------------------------------------- scoring ----

def brier_multi(p: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score. Lower is better; a 3-way coin-flip scores 0.667."""
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def log_loss_multi(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, None)).mean())


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over the predicted-probability of each outcome.

    Calibration is the question a trading desk actually cares about: when we say 30%,
    does it land 30% of the time? Accuracy does not answer that.
    """
    conf = p.ravel()
    onehot = np.zeros_like(p); onehot[np.arange(len(y)), y] = 1.0
    hit = onehot.ravel()
    edges = np.linspace(0, 1, bins + 1)
    total, err = len(conf), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        err += m.sum() / total * abs(hit[m].mean() - conf[m].mean())
    return float(err)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10):
    """Bin centres, observed frequency and bin weight - the reliability curve."""
    conf = p.ravel()
    onehot = np.zeros_like(p); onehot[np.arange(len(y)), y] = 1.0
    hit = onehot.ravel()
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ws = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() < 20:
            continue
        xs.append(conf[m].mean()); ys.append(hit[m].mean()); ws.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ws)
