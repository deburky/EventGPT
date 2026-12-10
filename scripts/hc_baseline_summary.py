"""Three-seed summary of the EventGPT-D baselines: means for the paper's tables, paired tests, and the period gap.

MBD_OUT=<tokens> uv run python scripts/hc_baseline_summary.py <EventGPT-D-rerun/runs>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from hc_baseline_fit import MIN_CLASS, OTHER, claims, key_of  # noqa: E402

from eventgpt.data.mbd import OUT  # noqa: E402
from eventgpt.data.vocab import Vocab  # noqa: E402
from eventgpt.homecredit.rlcr import Grammar, split  # noqa: E402

RUNS = Path(sys.argv[1])
SEEDS = (0, 1, 2)
K = ["accuracy", "mean_q", "brier", "ece", "auc", "adj_brier_index", "mce", "ice", "cal_slope", "gini_gap", "spiegelhalter_z", "o_e"]

base = [json.load(open(RUNS / f"hc-baselines/s{s}/results.json"))["results"] for s in SEEDS]
print("baselines, mean over seeds (sd)")
for m in ("catboost", "logreg_emb", "catboost_emb"):
    for how in ("raw", "platt", "isotonic"):
        a = f"{m}_{how}"
        print(
            f"  {a:22s}",
            " ".join(f"{k[:6]}={np.mean([b[a][k] for b in base]):.4f}({np.std([b[a][k] for b in base], ddof=1):.4f})" for k in K),
        )
    print(f"  {m} z by seed (platt):", [round(b[f"{m}_platt"]["spiegelhalter_z"], 1) for b in base])

print("paired against EventGPT-D (Platt for the baselines), per seed")
for s in SEEDS:
    d = np.load(RUNS / f"hc-rlcr-s42/v4/s{s}/claims.npz", allow_pickle=True)
    b = np.load(RUNS / f"hc-baselines/s{s}/claims.npz", allow_pickle=True)
    cd, qd = d["c_jev_ce"], d["q_jev_ce"]
    for m in ("catboost", "logreg_emb", "catboost_emb"):
        cb, qb = b[f"c_{m}"], b[f"q_{m}_platt"]
        da = cd - cb
        db = (qd - cd) ** 2 - (qb - cb) ** 2
        se_a, se_b = da.std(ddof=1) / np.sqrt(len(da)), db.std(ddof=1) / np.sqrt(len(db))
        print(f"  s{s} {m:13s} acc {da.mean():+.4f} (se {se_a:.4f})  brier {db.mean():+.4f} (se {se_b:.4f})")

print("logistic head on the frozen state: training-period validation vs test")
g = Grammar(Vocab.load(OUT / "vocab"))
for s in SEEDS:
    z = np.load(RUNS / f"hc-rlcr-s42/v4/s{s}/rows.npz")
    y, yte = key_of(g, z["tr_truth"]), key_of(g, z["te_truth"])
    tr, va, _ = split(len(y), s)
    vc = pd.Series(y[tr]).value_counts()
    keep = {k for k, n in vc.items() if n >= MIN_CLASS and "-1" not in k.split(":")}
    yt = np.array([k if k in keep else OTHER for k in y])
    sc = StandardScaler().fit(z["tr_ctx"][tr])
    oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(z["tr_dt"][tr, None])

    def X(c: np.ndarray, d: np.ndarray, sc: StandardScaler = sc, oh: OneHotEncoder = oh) -> np.ndarray:
        """The standardized state and the one-hot gap token."""
        return np.hstack([sc.transform(c), oh.transform(d[:, None])])

    C = base[s]["logreg_emb_C"]
    m = LogisticRegression(C=C, max_iter=3000).fit(X(z["tr_ctx"], z["tr_dt"])[tr], yt[tr])
    out = []
    for Xs, ys in ((X(z["tr_ctx"], z["tr_dt"])[va], y[va]), (X(z["te_ctx"], z["te_dt"]), yte)):
        cl, q = claims(m.predict_proba(Xs), m.classes_)
        c = cl == ys
        out.append(f"acc {c.mean():.4f} gap {q.mean() - c.mean():+.4f}")
    top = vc.index[0]
    print(f"  s{s} C={C}: val {out[0]} | test {out[1]} | top-key rate train {(y[tr] == top).mean():.4f} test {(yte == top).mean():.4f}")
