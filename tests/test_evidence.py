"""Weights of evidence of events: chain weights, evidence features and last-in weights."""

import numpy as np
import pandas as pd

from eventgpt.feature_engineering import chain_weights, evidence_features, evidence_frame, last_in_weights, shared_evidence


def test_chain_weights_telescope():
    """Chain weights add up to the last log odds minus the first."""
    f = np.array([-3.0, -2.5, -2.9, -1.0])
    w = chain_weights(f)
    assert np.isclose(w.sum(), f[-1] - f[0])


def test_features_add_up_and_split_by_period():
    """Totals by kind add up to the score change, and periods split them by recency."""
    logits = [np.array([-3.0, -2.0, -2.5, -1.5]), np.array([-3.0, -3.2])]
    kinds = [["app", "pay", "app"], ["pay"]]
    days = [np.array([800.0, 100.0, 10.0]), np.array([5.0])]
    fr = evidence_frame(logits, kinds, days)
    tab = evidence_features(fr)
    tot = tab[[c for c in tab.columns if c.count("_") == 1]]
    assert np.allclose(tot.sum(axis=1).to_numpy(), [1.5, -0.2])
    assert np.isclose(tab.loc[0, "ev_app_lt90d"], 1.0) and np.isclose(tab.loc[0, "ev_app_gt730d"], 1.0)
    assert np.isclose(tab.loc[0, "ev_pay_90_365d"], -0.5)
    assert np.isclose(tab.loc[1, "ev_app"], 0.0)


def test_last_in_is_minus_occlusion_and_shared():
    """Last-in weights are minus occlusion, and shared evidence is the chain total minus their sum."""
    # score = number of tokens 7 plus number of tokens 8; events start with token 1
    def score(seqs):
        return np.array([float((s == 7).sum() + (s == 8).sum()) for s in seqs])

    seqs = [np.array([1, 7, 1, 8, 1, 7]), np.array([1, 8])]
    li = last_in_weights(score, seqs, {"a": 7, "b": 8}, starts=[1])
    assert np.allclose(li["a"], [2.0, 0.0]) and np.allclose(li["b"], [1.0, 0.0])
    chain = pd.DataFrame({"a": [2.0, 0.0], "b": [1.0, 1.0]})
    assert np.allclose(shared_evidence(chain, li), [0.0, 1.0])
