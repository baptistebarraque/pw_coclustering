"""Small numerical helpers shared by the whole package.

Labels are always stored as integer arrays (``z`` of shape ``(n,)``, ``wmu`` and
``wsig`` of shape ``(p,)``), never as one-hot matrices; one-hot matrices are
built on the fly when a matrix product is the clearest way to write a formula.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp


def as_rng(seed=None) -> np.random.Generator:
    """Return a numpy Generator from an int, a SeedSequence, a Generator or None."""
    return np.random.default_rng(seed)


def one_hot(labels: np.ndarray, K: int) -> np.ndarray:
    """One-hot encoding, shape ``(len(labels), K)``, float."""
    labels = np.asarray(labels)
    out = np.zeros((labels.shape[0], K))
    out[np.arange(labels.shape[0]), labels] = 1.0
    return out


def counts(labels: np.ndarray, K: int) -> np.ndarray:
    """Cluster sizes, shape ``(K,)``."""
    return np.bincount(labels, minlength=K)


def normalize_log(logp: np.ndarray) -> np.ndarray:
    """Row-normalise log-weights so that each row is a log-probability vector."""
    return logp - logsumexp(logp, axis=1, keepdims=True)


def sample_categorical(logp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one label per row from unnormalised log-weights ``logp`` (m x K).

    Inverse-CDF sampling, vectorised over rows. Entries equal to ``-inf`` have
    probability zero and are never drawn (also when the uniform draw is 0).
    """
    w = np.exp(logp - logp.max(axis=1, keepdims=True))
    cdf = np.cumsum(w, axis=1)
    u = rng.random(logp.shape[0]) * cdf[:, -1]
    # number of cumulative weights <= u  ==  index of the first one > u
    return (cdf <= u[:, None]).sum(axis=1)


def contingency(a: np.ndarray, b: np.ndarray, Ka: int, Kb: int) -> np.ndarray:
    """Contingency table ``C[k, l] = #{i : a_i = k, b_i = l}``."""
    return np.bincount(a * Kb + b, minlength=Ka * Kb).reshape(Ka, Kb)


def match_labels(ref: np.ndarray, est: np.ndarray, K_ref: int | None = None,
                 K_est: int | None = None) -> np.ndarray:
    """Permutation ``perm`` such that ``perm[est]`` agrees best with ``ref``.

    Hungarian algorithm on the contingency table (maximum number of matched
    items). ``perm`` has length ``K_est``; when ``K_est > K_ref`` the
    unmatched estimated labels are sent to ``K_ref, K_ref + 1, ...``.
    """
    K_ref = int(ref.max()) + 1 if K_ref is None else K_ref
    K_est = int(est.max()) + 1 if K_est is None else K_est
    C = contingency(est, ref, K_est, K_ref)
    rows, cols = linear_sum_assignment(-C)
    perm = np.full(K_est, -1)
    perm[rows] = cols
    unmatched = np.flatnonzero(perm < 0)
    perm[unmatched] = K_ref + np.arange(unmatched.size)
    return perm


def inverse_perm(perm: np.ndarray) -> np.ndarray:
    """Inverse of a permutation of ``range(len(perm))``."""
    return np.argsort(perm)


def ensure_nonempty(labels: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """Give every empty cluster one item taken at random from the largest cluster."""
    labels = labels.copy()
    for k in np.flatnonzero(counts(labels, K) == 0):
        largest = np.argmax(counts(labels, K))
        labels[rng.choice(np.flatnonzero(labels == largest))] = k
    return labels


def exact_labels(N: int, probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``N`` labels whose empirical proportions match ``probs`` as closely as possible.

    Sizes are ``floor(N * probs)`` plus the remainder given to the largest
    fractional parts (Hamilton's method); the labels are then shuffled.
    """
    probs = np.asarray(probs, dtype=float)
    raw = N * probs / probs.sum()
    sizes = np.floor(raw).astype(int)
    remainder = N - sizes.sum()
    if remainder > 0:
        sizes[np.argsort(raw - sizes)[::-1][:remainder]] += 1
    return rng.permutation(np.repeat(np.arange(probs.size), sizes))
