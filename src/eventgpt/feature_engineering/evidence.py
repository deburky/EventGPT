"""Weight of evidence of each event: a sequence model's score, read as additive evidence.

A head g maps the model's state after each event to log odds of the outcome, using only the events up to it
(state 0 is before any event). The time-ordered weight of event k is what it adds to what came before,

    W_k = g(h_k) - g(h_{k-1}),     sum_k W_k = g(h_n) - g(h_0),

so the weights of a row add up exactly to its score minus the starting score (a telescoping sum), and with a head
fitted at every prefix their mean is about zero (a martingale). Occlusion gives the other reading, the last-in
weight of a kind of event: the score with every event minus the score without that kind,

    L_kind = g(h_n) - g(h_n without the events of that kind),

which is what the kind adds when everything else is already known. The chain weights add up to the score and the
last-in weights do not: their shortfall against the score is evidence shared between kinds.

    from eventgpt.feature_engineering import evidence_frame, evidence_features, last_in_weights

    frame = evidence_frame(logits, kinds, days)          # one row per event: case, k, kind, days_before, W, logit
    table = evidence_features(frame)                     # one row per case: ev_{kind}_{period}, sums of W
    lastin = last_in_weights(score, seqs, {"app": app_id}, starts)   # one column per kind

The module depends only on numpy and pandas.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .interventions import occlusion

PERIODS = (90.0, 365.0, 730.0)


def chain_weights(logits: np.ndarray) -> np.ndarray:
    """Time-ordered weight of each event from the log odds at states 0..n: an array of n differences."""
    return np.diff(np.asarray(logits, dtype=np.float64))


def evidence_frame(
    logits: Sequence[np.ndarray],
    kinds: Sequence[Sequence],
    days_before: Sequence[np.ndarray] | None = None,
    ids: Sequence | None = None,
) -> pd.DataFrame:
    """One row per event: case, k (1..n), kind, days_before, W and the log odds after the event.

    logits[r] holds n_r + 1 log odds (state 0 first) and kinds[r] the n_r kinds of the events.
    """
    rows = []
    for r, f in enumerate(logits):
        f = np.asarray(f, dtype=np.float64)
        n = len(f) - 1
        if len(kinds[r]) != n:
            raise ValueError(f"case {r}: {len(kinds[r])} kinds for {n} events")
        d = np.full(n, np.nan) if days_before is None else np.asarray(days_before[r], dtype=np.float64)
        rows.append(pd.DataFrame(dict(case=r if ids is None else ids[r], k=np.arange(1, n + 1), kind=list(kinds[r]),
                                      days_before=d, W=np.diff(f), logit=f[1:])))
    return pd.concat(rows, ignore_index=True)


def evidence_features(frame: pd.DataFrame, periods: Sequence[float] | None = PERIODS) -> pd.DataFrame:
    """Per case, the sum of W by kind and recency period: columns ev_{kind}_{period}, plus ev_{kind} totals.

    Periods are upper bounds in days before the decision ((90, 365, 730) gives <90d, 90-365d, 365-730d, >730d); None
    gives the totals by kind only. Missing combinations are 0, so a row's ev_ totals add up to its score change.
    """
    tot = frame.pivot_table(index="case", columns="kind", values="W", aggfunc="sum", fill_value=0.0)
    tot.columns = [f"ev_{c}" for c in tot.columns]
    if not periods:
        return tot
    edges = [-np.inf, *periods, np.inf]
    names = [f"lt{int(periods[0])}d", *[f"{int(a)}_{int(b)}d" for a, b in zip(periods[:-1], periods[1:], strict=True)],
             f"gt{int(periods[-1])}d"]
    per = frame.assign(period=pd.cut(frame["days_before"], edges, labels=names, right=False))
    by = per.pivot_table(index="case", columns=["kind", "period"], values="W", aggfunc="sum", fill_value=0.0,
                         observed=True)
    by.columns = [f"ev_{k}_{p}" for k, p in by.columns]
    return tot.join(by)


def last_in_weights(
    score: Callable[[list[np.ndarray]], np.ndarray],
    seqs: Sequence[np.ndarray],
    tokens: Mapping[str, int],
    starts: Sequence[int],
    keep: Sequence[int] = (),
) -> pd.DataFrame:
    """Per row and kind: score with every event minus score without the events holding the kind's token.

    The sign is that of a weight of evidence (occlusion gives the opposite); rows without the kind get 0.
    """
    return -occlusion(score, seqs, tokens, starts, keep)


def shared_evidence(chain: pd.DataFrame, lastin: pd.DataFrame) -> pd.Series:
    """Per row, the chain total minus the sum of last-in weights over the same kinds: evidence shared between kinds.

    Positive when kinds repeat one another (each looks small once the rest is known), negative when they reinforce.
    """
    cols = [c for c in lastin.columns if c in chain.columns]
    return chain[cols].sum(axis=1) - lastin[cols].sum(axis=1)
