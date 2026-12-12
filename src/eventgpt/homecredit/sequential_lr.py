"""Sequential logistic regression on Home Credit histories: one coefficient per token and recency, no embeddings.

A row is one application, as in eventgpt.homecredit.probe. Every token of its history (the kind, field values,
amount and time bins of each event) is crossed with the age of its event at the decision date (under 90 days,
90 to 365, 365 to 730, over 730) and counted. The score is a logistic regression on log(1 + count), so it adds up
event by event in time order: the k-th occurrence of a feature adds beta [log(1 + k) - log k], and an event's weight
of evidence is the sum over its tokens. A repeated event carries less new evidence than the first.

Rows are the probe's: every default of folds 1 to 4 plus a sample of the rest, weighted back to its share, and the
whole test fold; with --probe-dir, a probe run's own train_rows and test_rows, so the two are scored on the same
applications. The L2 strength is chosen on a tenth of the training cases and the model refitted on all of them.
Writes to --out:

    results.json          ROC-AUC and PR-AUC on the test fold, validation log loss per C, the chosen C
    preds.parquet         case_id and score on the test rows (for eventgpt.evaluation.auc_se)
    coefficients.csv      feature (token @ recency band) and coefficient
    events.parquet        weight of evidence of every event of --events test rows (eventgpt.feature_engineering)
    evidence.parquet      the same rows' sums of weights by kind and recency (evidence_features)

Example: `MBD_OUT=data/home-credit/tokens uv run python -m eventgpt.homecredit.sequential_lr --out data/runs/slr`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from eventgpt.data.mbd import OUT
from eventgpt.data.vocab import Vocab
from eventgpt.evaluation.probe import Fold, score
from eventgpt.feature_engineering import evidence_features, evidence_frame
from eventgpt.homecredit.prepare import KINDS, N_FOLDS
from eventgpt.homecredit.probe import LABEL, load_rows, sample_train

BANDS = (90.0, 365.0, 730.0)
BAND_NAMES = ("lt90d", "90_365d", "365_730d", "gt730d")
DAY = 86400.0


def encode(tok: np.ndarray, event: np.ndarray, age_days: np.ndarray, vocab_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Feature index and log-count increment of every token of one history, tokens in time order.

    tok: token ids; event: index of each token's event; age_days: age of each event at the decision date. A feature
    is token * 4 + recency band; the k-th occurrence of a feature in the history gets log(1 + k) - log(k), so the
    increments of a feature add up to log(1 + count).
    """
    band = np.searchsorted(np.asarray(BANDS), age_days[event], side="right")
    feat = tok.astype(np.int64) * len(BAND_NAMES) + band
    order = np.argsort(feat, kind="stable")
    fs = feat[order]
    start = np.r_[True, fs[1:] != fs[:-1]]
    k = np.arange(len(fs)) - np.flatnonzero(start)[np.cumsum(start) - 1] + 1
    inc = np.empty(len(fs))
    inc[order] = np.log1p(k) - np.log(k)
    return feat, inc


def history(fold: Fold, c: int, cut: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tokens of case c's events (after its [USR] token), each token's event index, event ages in days, event kinds."""
    a, b = fold.client_events[c], fold.client_events[c + 1]
    s0, s1 = fold.event_start[a], fold.end_of_client(c)
    tok = np.asarray(fold.tokens[s0:s1])
    starts = np.asarray(fold.event_start[a:b]) - s0
    event = np.searchsorted(starts, np.arange(len(tok)), side="right") - 1
    age = (cut - np.asarray(fold.event_time[a:b]).astype(np.int64)) / DAY
    kind_tok = tok[starts + 1] if len(starts) else np.zeros(0, np.int64)
    return tok, event, age, kind_tok


def design(rows: pd.DataFrame, vocab: Vocab, n_feat: int, t0: float) -> sparse.csr_matrix:
    """Sparse rows x features matrix of log(1 + count), in the order of rows."""
    parts, order = [], []
    for k in np.unique(rows["fold"].to_numpy()).tolist():
        g = rows[rows["fold"] == k]
        fold = Fold(int(k), vocab)
        ci = g["case_id"].astype(str).map(fold.index).to_numpy()
        r_i, c_i, v_i = [], [], []
        for r, (c, cut) in enumerate(zip(ci, g["cut"].to_numpy(), strict=True)):
            tok, event, age, _ = history(fold, int(c), int(cut))
            feat, inc = encode(tok, event, age, vocab.size)
            r_i.append(np.full(len(feat), r))
            c_i.append(feat)
            v_i.append(inc)
        m = sparse.csr_matrix((np.concatenate(v_i), (np.concatenate(r_i), np.concatenate(c_i))), shape=(len(g), n_feat))
        m.sum_duplicates()
        parts.append(m)
        order.append(g.index.to_numpy())
        print(f"fold {k}: {len(g):,} rows ({time.time() - t0:.0f}s)", flush=True)
    x = sparse.vstack(parts).tocsr()
    pos = pd.Series(np.arange(x.shape[0]), index=np.concatenate(order))
    return x[pos.loc[rows.index].to_numpy()]


def fit(x: sparse.csr_matrix, y: np.ndarray, w: np.ndarray, cases: np.ndarray, cs: list[float], seed: int):
    """L2 strength chosen on a tenth of the cases by weighted log loss, then refitted on all rows."""
    rng = np.random.default_rng(seed)
    held = np.isin(cases, rng.choice(np.unique(cases), size=len(np.unique(cases)) // 10, replace=False))
    val = {}
    for c in cs:
        m = LogisticRegression(C=c, max_iter=3000, tol=1e-6).fit(x[~held], y[~held], sample_weight=w[~held] / w[~held].mean())
        val[c] = float(log_loss(y[held], m.predict_proba(x[held])[:, 1], sample_weight=w[held]))
        print(f"  C={c}: validation log loss {val[c]:.4f}", flush=True)
    best = min(val, key=val.get)
    return LogisticRegression(C=best, max_iter=3000, tol=1e-6).fit(x, y, sample_weight=w / w.mean()), best, val


def event_weights(rows: pd.DataFrame, vocab: Vocab, beta: np.ndarray) -> pd.DataFrame:
    """Weight of evidence of every event of rows: the sum of its tokens' beta times log-count increments."""
    inv = {i: t for t, i in vocab.structured.items()}
    kinds = {vocab.structured[f"name={k}"]: k for k in KINDS if f"name={k}" in vocab.structured}
    frames = []
    for k in np.unique(rows["fold"].to_numpy()).tolist():
        g = rows[rows["fold"] == k]
        fold = Fold(int(k), vocab)
        logits, kind_l, days_l, ids = [], [], [], []
        for case_id, cut in zip(g["case_id"].astype(str), g["cut"].to_numpy(), strict=True):
            tok, event, age, kind_tok = history(fold, int(fold.index[case_id]), int(cut))
            feat, inc = encode(tok, event, age, vocab.size)
            w = np.bincount(event, weights=beta[feat] * inc, minlength=len(age))
            logits.append(np.r_[0.0, np.cumsum(w)])
            kind_l.append([kinds.get(int(t), inv.get(int(t), "other")) for t in kind_tok])
            days_l.append(age)
            ids.append(case_id)
        frames.append(evidence_frame(logits, kind_l, days_l, ids))
    return pd.concat(frames, ignore_index=True).rename(columns={"case": "case_id"})


def main() -> None:
    """Fit the sequential logistic regression on the probe's rows and score the test fold."""
    p = argparse.ArgumentParser()
    p.add_argument("--probe-dir", type=Path, default=None,
                   help="probe output with train_rows and test_rows; default: draw them as the probe does")
    p.add_argument("--n-neg", type=int, default=120_000, help="non-default training rows from folds 1 to 4 (without --probe-dir)")
    p.add_argument("--max-cases", type=int, default=0, help="cases per fold, for a quick run; 0 is every case")
    p.add_argument("--cs", default="0.01,0.03,0.1,0.3", help="L2 strengths to try")
    p.add_argument("--events", type=int, default=5000, help="test rows whose per-event weights are written")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    vocab = Vocab.load(OUT / "vocab")
    test_fold = int((OUT / "test_fold.txt").read_text())
    if a.probe_dir:
        tr, te = pd.read_parquet(a.probe_dir / "train_rows.parquet"), pd.read_parquet(a.probe_dir / "test_rows.parquet")
    else:
        parts = {"train": [], "test": []}
        for k in range(N_FOLDS):
            rows = load_rows(Fold(k, vocab), k, a.max_cases or None, a.seed)
            if k == test_fold:
                rows["weight"] = 1.0
                parts["test"].append(rows)
            else:
                parts["train"].append(sample_train(rows, a.n_neg // (N_FOLDS - 1), a.seed + k))
        tr, te = (pd.concat(parts[s], ignore_index=True).drop(columns=["client_idx"]) for s in ("train", "test"))
    n_feat = vocab.size * len(BAND_NAMES)
    xtr, xte = design(tr, vocab, n_feat, t0), design(te, vocab, n_feat, t0)
    model, best, val = fit(xtr, tr[LABEL].to_numpy(), tr["weight"].to_numpy(), tr["case_id"].astype(str).to_numpy(),
                           [float(c) for c in a.cs.split(",")], a.seed)
    p_te = model.predict_proba(xte)[:, 1]
    res = {**score(te[LABEL].to_numpy(), p_te), "C": best, "validation_logloss": val, "n_train": len(tr), "n_test": len(te),
           "features_used": int((model.coef_[0] != 0).sum()), "elapsed_s": round(time.time() - t0)}
    print(json.dumps(res, indent=1), flush=True)
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame({"case_id": te["case_id"].astype(str), "sequential_lr": p_te}).to_parquet(a.out / "preds.parquet")
    inv = {i: t for t, i in vocab.structured.items()}
    names = [f"{inv.get(i // len(BAND_NAMES), i // len(BAND_NAMES))}@{BAND_NAMES[i % len(BAND_NAMES)]}" for i in range(n_feat)]
    coef = pd.DataFrame({"feature": names, "coef": model.coef_[0]})
    coef[coef.coef != 0].sort_values("coef").to_csv(a.out / "coefficients.csv", index=False)
    if a.events:
        sub = te.sample(min(a.events, len(te)), random_state=a.seed)
        ev = event_weights(sub, vocab, model.coef_[0])
        ev["logit"] += float(model.intercept_[0])
        ev.to_parquet(a.out / "events.parquet")
        feats = evidence_features(ev.rename(columns={"case_id": "case"}))
        feats.to_parquet(a.out / "evidence.parquet")
        print(ev.groupby("kind").W.agg(["size", "mean"]).round(4).to_string(), flush=True)
    print(f"written to {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
