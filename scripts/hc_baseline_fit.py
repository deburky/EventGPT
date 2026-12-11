"""Supervised baselines for EventGPT-D on the same rows, the same training/validation split and the same metrics.

Each baseline predicts the key of the next event (its kind and key fields, as rlcr judges a claim) as a
multiclass label. The claim is the most probable class, and q is that class's probability. q is reported raw,
after Platt scaling and after isotonic regression, both fitted on rlcr's validation rows (10%, the same draw):

    catboost        CatBoost on the hand-built stream features (hc_baseline_features.py)
    logreg_emb      multinomial logistic regression on EventGPT's frozen history state (rlcr's rows.npz ctx)
                    plus the one-hot gap token, C chosen by validation log loss
    catboost_emb    CatBoost on the features with the 384 state columns appended

The features' true next events are checked row for row against rows.npz before anything is fitted.

    MBD_OUT=data/home-credit/tokens uv run python scripts/hc_baseline_fit.py --seed 0 \
        --rlcr data/runs/hc-rlcr-s42/v4/s0 --feat data/runs/hc-baselines/s0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from eventgpt.data.mbd import OUT
from eventgpt.data.vocab import Vocab
from eventgpt.homecredit.rlcr import N_GEN, Grammar, metrics, split

MIN_CLASS = 10
OTHER = "OTHER"


def key_of(g: Grammar, x: np.ndarray) -> np.ndarray:
    """The key rlcr judges a claim on: name token and key fields (non-key fields 0); as strings."""
    k = g.kind(torch.from_numpy(x[:, 1]).clamp(min=0)).numpy()
    return np.array(
        [
            ":".join(str(v) for v in (int(r[1]), *[int(r[3 + j]) if g.is_key[kk, j] else 0 for j in range(N_GEN)]))
            for r, kk in zip(x, k, strict=True)
        ]
    )


def claims(P: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Most probable class other than OTHER, and its probability (not renormalized)."""
    P = P.copy()
    P[:, classes == OTHER] = -1.0
    j = P.argmax(1)
    return classes[j], P[np.arange(len(P)), j]


def calibrated(q_va: np.ndarray, c_va: np.ndarray, q_te: np.ndarray) -> dict[str, np.ndarray]:
    """Q raw, after Platt scaling of logit q, and after isotonic regression, both fitted on validation rows."""
    lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))  # noqa: E731
    platt = LogisticRegression(C=1e6).fit(lg(q_va)[:, None], c_va)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(q_va, c_va)
    return {"raw": q_te, "platt": platt.predict_proba(lg(q_te)[:, None])[:, 1], "isotonic": iso.predict(q_te)}


def main() -> None:
    """Check the rows against rlcr, fit the three baselines and write results.json and claims.npz."""
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rlcr", type=Path, required=True, help="rlcr --out directory holding rows.npz")
    p.add_argument("--feat", type=Path, required=True, help="hc_baseline_features.py --out directory")
    p.add_argument("--threads", type=int, default=-1)
    a = p.parse_args()
    t0 = time.time()
    g = Grammar(Vocab.load(OUT / "vocab"))
    z = np.load(a.rlcr / "rows.npz")
    tz = np.load(a.feat / "truth.npz")
    for s in ("tr", "te"):
        assert np.array_equal(z[f"{s}_truth"], tz[s]), f"{s}: feature rows do not match rlcr rows"
    print(f"rows match rlcr: {len(tz['tr']):,} training, {len(tz['te']):,} test", flush=True)

    df = pd.read_parquet(a.feat / "features.parquet")
    tr_df, te_df = df[df["split"] == "tr"].reset_index(drop=True), df[df["split"] == "te"].reset_index(drop=True)
    feat_cols = [c for c in df.columns if c not in ("split", "fold", "case_id")]
    cat_cols = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(df[c])]
    df[cat_cols] = df[cat_cols].astype(object).where(df[cat_cols].notna(), "none").astype(str)
    tr_df, te_df = df[df["split"] == "tr"].reset_index(drop=True), df[df["split"] == "te"].reset_index(drop=True)

    y_tr_full, y_te = key_of(g, z["tr_truth"]), key_of(g, z["te_truth"])
    tr_idx, va_idx, _ = split(len(y_tr_full), a.seed)  # rlcr's training and validation rows
    vc = pd.Series(y_tr_full[tr_idx]).value_counts()
    has_missing = lambda k: "-1" in k.split(":")  # noqa: E731  a key with a missing field no claim can write
    keep = {k for k, n in vc.items() if n >= MIN_CLASS and not has_missing(k)}
    y_tr = np.array([k if k in keep else OTHER for k in y_tr_full])
    print(f"{len(keep)} classes kept, {np.mean(y_tr[tr_idx] == OTHER):.4f} of training rows in OTHER", flush=True)

    results, rows = {}, {"truth": y_te}

    def record(name: str, P_va: np.ndarray, P_te: np.ndarray, classes: np.ndarray) -> None:
        cl_va, q_va = claims(P_va, classes)
        cl_te, q_te = claims(P_te, classes)
        c_va = (cl_va == y_tr_full[va_idx]).astype(float)
        c_te = (cl_te == y_te).astype(float)
        results[f"{name}_val"] = metrics(c_va, q_va)  # raw, on the rows that chose the model and fit the calibration
        for how, q in calibrated(q_va, c_va, q_te).items():
            results[f"{name}_{how}"] = metrics(c_te, q)
            rows[f"q_{name}_{how}"] = q
        rows[f"claim_{name}"], rows[f"c_{name}"] = cl_te, c_te
        r = results[f"{name}_raw"]
        print(
            f"  {name}: accuracy {r['accuracy']:.4f}, ECE raw {r['ece']:.4f}, platt {results[name + '_platt']['ece']:.4f}, "
            f"isotonic {results[name + '_isotonic']['ece']:.4f} ({time.time() - t0:.0f}s)",
            flush=True,
        )

    def boost(name: str, X_tr: pd.DataFrame, X_te: pd.DataFrame, cats: list[str]) -> None:
        m = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=2000,
            learning_rate=0.1,
            depth=6,
            od_type="Iter",
            od_wait=100,
            max_ctr_complexity=1,
            random_seed=a.seed,
            thread_count=a.threads,
            verbose=500,
        )
        m.fit(
            Pool(X_tr.iloc[tr_idx], y_tr[tr_idx], cat_features=cats),
            eval_set=Pool(X_tr.iloc[va_idx], y_tr[va_idx], cat_features=cats),
            use_best_model=True,
        )
        results[f"{name}_iterations"] = int(m.get_best_iteration())
        cls = np.array(m.classes_)
        record(name, m.predict_proba(Pool(X_tr.iloc[va_idx], cat_features=cats)), m.predict_proba(Pool(X_te, cat_features=cats)), cls)

    boost("catboost", tr_df[feat_cols], te_df[feat_cols], cat_cols)

    sc = StandardScaler().fit(z["tr_ctx"][tr_idx])
    oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(z["tr_dt"][tr_idx, None])
    emb = lambda c, d: np.hstack([sc.transform(c), oh.transform(d[:, None])])  # noqa: E731
    X_tr, X_te = emb(z["tr_ctx"], z["tr_dt"]), emb(z["te_ctx"], z["te_dt"])
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        lr = LogisticRegression(C=C, max_iter=3000).fit(X_tr[tr_idx], y_tr[tr_idx])
        ll = log_loss(y_tr[va_idx], lr.predict_proba(X_tr[va_idx]), labels=lr.classes_)
        print(f"  logreg_emb C={C}: validation log loss {ll:.4f}", flush=True)
        if best is None or ll < best[0]:
            best = (ll, C, lr)
    results["logreg_emb_C"] = best[1]
    record("logreg_emb", best[2].predict_proba(X_tr[va_idx]), best[2].predict_proba(X_te), np.array(best[2].classes_))

    ctx_cols = [f"h{i}" for i in range(z["tr_ctx"].shape[1])]
    boost(
        "catboost_emb",
        pd.concat([tr_df[feat_cols], pd.DataFrame(z["tr_ctx"], columns=ctx_cols)], axis=1),
        pd.concat([te_df[feat_cols], pd.DataFrame(z["te_ctx"], columns=ctx_cols)], axis=1),
        cat_cols,
    )

    (a.feat / "results.json").write_text(json.dumps({"seed": a.seed, "elapsed_s": round(time.time() - t0), "results": results}, indent=1))
    np.savez(a.feat / "claims.npz", **rows)
    show = ["accuracy", "mean_q", "brier", "ece", "auc"]
    print(pd.DataFrame({k: {m: v.get(m) for m in show} for k, v in results.items() if isinstance(v, dict)}).T.round(4).to_string())
    print(f"written to {a.feat} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
