"""Sequential logistic regression: log-count increments telescope, and event weights add up to the score."""

import numpy as np

from eventgpt.homecredit.sequential_lr import BAND_NAMES, encode


def test_increments_add_up_to_log_counts():
    """Each feature's increments sum to log(1 + count); a repeat adds less than the first occurrence."""
    tok = np.array([5, 7, 5, 5, 7, 9])
    event = np.array([0, 0, 1, 2, 2, 2])
    age = np.array([10.0, 100.0, 1000.0])
    feat, inc = encode(tok, event, age, vocab_size=20)
    assert list(feat) == [5 * 4 + 0, 7 * 4 + 0, 5 * 4 + 1, 5 * 4 + 3, 7 * 4 + 3, 9 * 4 + 3]
    for f in np.unique(feat):
        assert np.isclose(inc[feat == f].sum(), np.log1p((feat == f).sum()))
    same = np.array([3, 3, 3])
    _, inc2 = encode(same, np.array([0, 1, 2]), np.array([5.0, 5.0, 5.0]), 10)
    assert inc2[0] > inc2[1] > inc2[2] > 0
    assert len(BAND_NAMES) == 4


def test_event_weights_telescope():
    """Summing beta * increment by event gives weights whose total is beta . x, the model's linear score."""
    rng = np.random.default_rng(0)
    tok = rng.integers(1, 30, 40)
    event = np.sort(rng.integers(0, 8, 40))
    age = np.sort(rng.uniform(0, 1500, 8))[::-1]
    feat, inc = encode(tok, event, age, 30)
    beta = rng.normal(size=30 * 4)
    w = np.bincount(event, weights=beta[feat] * inc, minlength=8)
    x = np.bincount(feat, weights=inc, minlength=30 * 4)
    assert np.isclose(w.sum(), beta @ x)
