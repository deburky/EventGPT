"""Hand-built features for the EventGPT-D baselines, on exactly the rows eventgpt.homecredit.rlcr draws.

The rows are rebuilt with rlcr.build_split's selection (load_rows, cases with a next event, the same sample per
fold and seed) without the model. Features come from the case's point-in-time stream before the cut: counts and
recency per event kind, the fields of the last event of each kind, the payment history, the profile fields
and the gap to the cut. The true next event is written with rlcr.true_claims, so the fit script can check
row for row against rlcr's rows.npz.

    MBD_OUT=data/home-credit/tokens uv run python scripts/hc_baseline_features.py --seed 0 --out data/runs/hc-baselines/s0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from eventgpt.data.mbd import OUT
from eventgpt.data.vocab import Vocab
from eventgpt.evaluation.probe import Fold
from eventgpt.homecredit.prepare import N_FOLDS
from eventgpt.homecredit.rlcr import Grammar, true_claims
from eventgpt.homecredit.zero_shot import Events, load_rows

DAY = 86400.0
KINDS = ["app", "cb_open", "cb_close", "cb_pay", "tax", "dep", "card"]
WINDOWS = [30, 90, 365]


def select_rows(fold: Fold, k: int, per_fold: int, seed: int) -> pd.DataFrame:
    """rlcr.build_split's rows of fold k, in the same order."""
    rows = load_rows(fold, Events(fold), k, None, seed + k)
    ce = fold.client_events
    has_next = (ce[rows["client_idx"].to_numpy()] + rows["n_hist"].to_numpy()) < ce[rows["client_idx"].to_numpy() + 1]
    rows = rows[has_next].reset_index(drop=True)
    return rows.sample(min(per_fold, len(rows)), random_state=seed + k).reset_index(drop=True)


def num(v: str) -> float:
    """Leading number of a field value (late=3+ -> 3, pdpd=b2 -> 2), NaN if none."""
    s = v.lstrip("b")
    d = ""
    for ch in s:
        if ch.isdigit() or (ch == "-" and not d):
            d += ch
        else:
            break
    return float(d) if d and d != "-" else np.nan


def features(fold: Fold, rows: pd.DataFrame, rich: bool = False) -> pd.DataFrame:
    """One row of features per case, from its events before the cut; rich adds the raw fields of recent events."""
    inv = {i: s for s, i in fold.vocab.structured.items()}
    es, toks, et = fold.event_start, fold.tokens, fold.event_time
    n_tok = len(toks)
    out = []
    for ci, nh, cut in zip(rows["client_idx"].to_numpy(), rows["n_hist"].to_numpy(), rows["cut"].to_numpy(), strict=True):
        a = int(fold.client_events[ci])
        f: dict[str, object] = {"n_events": nh}
        last: dict[str, dict[str, str]] = {}
        last_t: dict[str, float] = {}
        cnt = {k: 0 for k in KINDS}
        win = {(k, w): 0 for k in KINDS for w in WINDOWS}
        pays: list[tuple[float, float, float, float]] = []  # time, n, late, pdpd
        pay_raw: list[tuple[float, dict[str, str]]] = []
        seq: list[tuple[str, float]] = []
        tax_raw: list[dict[str, str]] = []
        app_raw: list[dict[str, str]] = []
        kinds_seq: list[str] = []
        first_t = None
        for e in range(a, a + int(nh)):
            s = int(es[e])
            t_end = int(es[e + 1]) if e + 1 < len(es) else n_tok
            ev = [inv.get(int(z), "?") for z in toks[s:t_end]]
            kind = ev[1][5:] if ev[1].startswith("name=") else "?"
            fields = dict(x.split("=", 1) for x in ev[3:] if "=" in x)
            t = float(et[e])
            if kind == "profile":
                for key, v in fields.items():
                    f[f"profile.{key}"] = v
                continue
            first_t = t if first_t is None else first_t
            kinds_seq.append(kind)
            if kind in cnt:
                cnt[kind] += 1
                for w in WINDOWS:
                    if t >= cut - w * DAY:
                        win[(kind, w)] += 1
            last[kind], last_t[kind] = fields, t
            seq.append((kind, t))
            if kind == "cb_pay":
                pay_raw.append((t, fields))
            elif kind == "tax":
                tax_raw.append(fields)
            elif kind == "app":
                app_raw.append(fields)
            if kind == "cb_pay":
                pays.append((t, num(fields.get("n", "")), num(fields.get("late", "")), num(fields.get("pdpd", ""))))
        for k in KINDS:
            f[f"cnt.{k}"] = cnt[k]
            for w in WINDOWS:
                f[f"cnt{w}.{k}"] = win[(k, w)]
            f[f"days_since.{k}"] = (cut - last_t[k]) / DAY if k in last_t else np.nan
            for key, v in last.get(k, {}).items():
                f[f"last.{k}.{key}"] = v
        f["last_kind"] = kinds_seq[-1] if kinds_seq else "none"
        f["last_kind2"] = kinds_seq[-2] if len(kinds_seq) > 1 else "none"
        f["last_kind3"] = kinds_seq[-3] if len(kinds_seq) > 2 else "none"
        all_t = [last_t[k] for k in last_t]
        f["days_since_last"] = (cut - max(all_t)) / DAY if all_t else np.nan
        f["days_since_first"] = (cut - first_t) / DAY if first_t is not None else np.nan
        f["n_pay"] = len(pays)
        for m in (3, 6, 12, 24):
            p = pays[-m:]
            late = np.array([x[2] for x in p], dtype=float)
            pd_ = np.array([x[3] for x in p], dtype=float)
            f[f"pay{m}.late_share"] = float(np.nanmean(late > 0)) if len(p) else np.nan
            f[f"pay{m}.late_max"] = float(np.nanmax(late)) if len(p) and np.isfinite(late).any() else np.nan
            f[f"pay{m}.pdpd_max"] = float(np.nanmax(pd_)) if len(p) and np.isfinite(pd_).any() else np.nan
        if len(pays) > 1:
            f["pay.gap_days_med"] = float(np.median(np.diff([x[0] for x in pays]))) / DAY
        f["pay.n_contracts_last"] = pays[-1][1] if pays else np.nan
        # the run of identical (late, pdpd) months at the end of the payment history
        run = 0
        for x in reversed(pays):
            if (x[2], x[3]) == (pays[-1][2], pays[-1][3]):
                run += 1
            else:
                break
        f["pay.same_run"] = run
        if rich:
            for j, (t, fl) in enumerate(reversed(pay_raw[-12:]), start=1):
                for key in ("n", "late", "pdpd", "pov"):
                    f[f"pay-{j}.{key}"] = fl.get(key, "none")
                f[f"pay-{j}.days"] = (cut - t) / DAY
            for j, (k, t) in enumerate(reversed(seq[-8:]), start=1):
                f[f"ev-{j}.kind"] = k
                f[f"ev-{j}.days"] = (cut - t) / DAY
            for j, fl in enumerate(reversed(tax_raw[-3:]), start=1):
                f[f"tax-{j}.src"], f[f"tax-{j}.tamt"] = fl.get("src", "none"), fl.get("tamt", "none")
            for j, fl in enumerate(reversed(app_raw[-3:]), start=1):
                f[f"app-{j}.status"] = fl.get("status", "none")
        out.append(f)
    return pd.DataFrame(out)


def main() -> None:
    """Rebuild rlcr's training and test rows for one seed and write their features and true next events."""
    p = argparse.ArgumentParser()
    p.add_argument("--per-fold", type=int, default=6000)
    p.add_argument("--n-test", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rich", action="store_true", help="add the raw fields of the last payment months and events")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    vocab = Vocab.load(OUT / "vocab")
    test_fold = int((OUT / "test_fold.txt").read_text())
    g = Grammar(vocab)
    parts, truth = [], {"tr": [], "te": []}
    for split, folds, n in (("tr", [k for k in range(N_FOLDS) if k != test_fold], a.per_fold), ("te", [test_fold], a.n_test)):
        for k in folds:
            fold = Fold(k, vocab)
            rows = select_rows(fold, k, n, a.seed)
            ci, nh = rows["client_idx"].to_numpy(), rows["n_hist"].to_numpy()
            last = fold.event_time[fold.client_events[ci] + nh - 1]
            dt = vocab.dt_tokens(np.maximum(rows["cut"].to_numpy() - last, 0).astype(np.float64))
            truth[split].append(true_claims(fold, rows, g, dt))
            fe = features(fold, rows, a.rich)
            fe.insert(0, "dt_cut", [f"{int(x)}" for x in dt])
            fe.insert(0, "case_id", rows["case_id"].to_numpy())
            fe.insert(0, "fold", k)
            fe.insert(0, "split", split)
            parts.append(fe)
            print(f"  {split} fold {k}: {len(rows):,} rows ({time.time() - t0:.0f}s)", flush=True)
    df = pd.concat(parts, ignore_index=True)
    obj = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    df[obj] = df[obj].astype(object).where(df[obj].notna(), "none").astype(str)
    df.to_parquet(a.out / "features.parquet")
    np.savez(a.out / "truth.npz", tr=np.concatenate(truth["tr"]), te=np.concatenate(truth["te"]))
    print(f"{len(df):,} rows, {df.shape[1] - 3} features, written to {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
