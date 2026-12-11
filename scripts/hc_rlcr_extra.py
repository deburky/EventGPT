r"""Further checks of a trained EventGPT-D (jev_ce) run.

The Fisher step in detail, calibration on the validation rows, refits of the head with the token decoder frozen, and
results by test week.

Rebuilds the run's model from rlcr's outputs (rows.npz, jev_ce.pt) as `rlcr --reuse` does, then:

    fisher      predicted against observed token counts before the step, the rank of the expected information,
                the largest score after each step, and the intercepts of event kinds never seen as a next event
    validation  rlcr's metrics on the validation rows (the training period), after the Fisher step
    refits      with the token decoder frozen, on the training rows: the intercept b alone (the Fisher step);
                one slope per field with b, z = s_field (W0 y + A std(y)) + b; A and b without a penalty; and A
                and b with a ridge penalty toward the trained A, its strength chosen by validation log loss.
                Each is scored on the test rows with rlcr's metrics.
    weeks       with --labels (prepare's labels.parquet) and --feat (hc_baseline_features.py's output for the
                same seed, whose rows are checked against rows.npz): accuracy and mean q by test week, for
                EventGPT-D and, when the feat directory holds claims.npz, for the baselines

    MBD_OUT=data/home-credit/tokens uv run python scripts/hc_rlcr_extra.py data/ckpt/hc-alq-s42.pt \
        --run data/runs/hc-rlcr-s42/v4/s0 --seed 0 --labels data/home-credit/tokens/labels.parquet \
        --feat data/runs/hc-baselines/s0
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from eventgpt.data.mbd import OUT
from eventgpt.data.vocab import Vocab
from eventgpt.homecredit.rlcr import Grammar, L, decode, evaluate, fisher_intercept, install_jev_head, metrics, split
from eventgpt.models.flat import load_checkpoint

RIDGE = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


@torch.no_grad()
def positions(model: Any, g: Grammar, ctx: torch.Tensor, truth: torch.Tensor, bsz: int = 4096) -> dict[str, torch.Tensor]:
    """Decoder states, allowed-token masks and true tokens at every written position of the true claims (as fisher_intercept)."""
    ok = (truth >= 0).all(1) & (g.kind(truth[:, 1].clamp(min=0)) >= 0)
    c, t = ctx[ok], truth[ok]
    ys, ms, ts = [], [], []
    ar = torch.arange(L - 1)
    for i in range(0, len(c), bsz):
        x = t[i : i + bsz]
        y = decode(model, c[i : i + bsz], x)
        n_gen = g.n_gen[g.kind(x[:, 1]).clamp(min=0)]
        use = (ar == 0) | ((ar >= 2) & (ar < 2 + n_gen.unsqueeze(1)))
        ys.append(y[:, :-1][use])
        ms.append(g.mask(x)[:, :-1][use])
        ts.append(x[:, 1:][use])
    return {"y": torch.cat(ys), "m": torch.cat(ms), "t": torch.cat(ts), "rows": torch.tensor(int(ok.sum()))}


class SlopeHead(nn.Module):
    """z = s_field (W0 y + A std(y)) + b, one slope per field, from a residual head."""

    def __init__(self, head: nn.Module, s_tok: torch.Tensor, b: torch.Tensor) -> None:
        super().__init__()
        self.head, self.s_tok, self.b = head, s_tok, b

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Logits over the vocabulary."""
        return (self.head(y) - self.head.res.bias) * self.s_tok + self.b


def fit_head(
    P: dict[str, torch.Tensor], head: nn.Module, u: torch.Tensor, field: torch.Tensor, variant: str, lam: float = 0.0
) -> dict[str, torch.Tensor]:
    """Refit the head on the training positions with everything else fixed; returns the fitted parameters over u."""
    y = P["y"].double()
    base0 = (head.w0(P["y"]) - 0.0).double()[:, u]  # W0 y
    std_y = ((P["y"] - head.mean) / head.sd).double()
    a0 = head.res.weight.detach().double()[u].clone()
    b0 = head.res.bias.detach().double()[u].clone()
    m = P["m"][:, u]
    tgt = torch.searchsorted(u, P["t"])
    n_f = int(field.max()) + 1
    A = a0.clone().requires_grad_(variant in ("A", "ridge"))
    b = b0.clone().requires_grad_(True)
    s = torch.ones(n_f, dtype=torch.float64, requires_grad=variant == "slope")
    params = [b] + ([A] if variant in ("A", "ridge") else []) + ([s] if variant == "slope" else [])
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=500, history_size=20, line_search_fn="strong_wolfe")

    def logits() -> torch.Tensor:
        z = base0 + std_y @ A.T
        if variant == "slope":
            z = z * s[field]
        return (z + b).masked_fill(~m, float("-inf"))

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits(), tgt)
        if variant == "ridge":
            loss = loss + lam * ((A - a0) ** 2).sum() / len(y)
        loss.backward()
        return loss

    opt.step(closure)
    return {"A": A.detach(), "b": b.detach(), "s": s.detach()}


def val_loss(P: dict[str, torch.Tensor], head: nn.Module, u: torch.Tensor, field: torch.Tensor, prm: dict[str, torch.Tensor]) -> float:
    """Mean cross-entropy per written position on held-out positions."""
    with torch.no_grad():
        z = head.w0(P["y"]).double()[:, u] + ((P["y"] - head.mean) / head.sd).double() @ prm["A"].T
        z = z * prm["s"][field] + prm["b"]
        z = z.masked_fill(~P["m"][:, u], float("-inf"))
        return float(nn.functional.cross_entropy(z, torch.searchsorted(u, P["t"])))


def main() -> None:
    """Rebuild the run's EventGPT-D and write extra.json beside its results."""
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("--run", type=Path, required=True, help="rlcr --out directory of one seed")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--feat", type=Path, default=None)
    p.add_argument("--no-refits", dest="refits", action="store_false")
    a = p.parse_args()
    t0 = time.time()
    torch.manual_seed(a.seed)
    g = Grammar(Vocab.load(OUT / "vocab"))
    z = np.load(a.run / "rows.npz")
    tr = {k[3:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("tr_")}
    te = {k[3:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("te_")}
    model = load_checkpoint(str(a.ckpt)).to(torch.device("cpu")).eval()
    tr_idx, va_idx, rng = split(len(tr["ctx"]), a.seed)
    install_jev_head(model, g, tr, tr_idx, rng)
    state = torch.load(a.run / "jev_ce.pt")
    missing = model.load_state_dict(state["tok"], strict=False)
    assert not [k for k in missing.missing_keys if k.startswith(("tok_blocks", "ln_f", "head.res"))]
    head = model.head
    out: dict[str, Any] = {"seed": a.seed}
    ti, vi = torch.from_numpy(tr_idx), torch.from_numpy(va_idx)

    # --- the Fisher step in detail
    P = positions(model, g, tr["ctx"][ti], tr["truth"][ti])
    u = P["m"].any(0).nonzero().squeeze(1)
    with torch.no_grad():
        zz = (head(P["y"]).double()[:, u]).masked_fill(~P["m"][:, u], float("-inf"))
        pr = zz.softmax(-1)
        onehot = torch.zeros_like(pr).scatter_(1, torch.searchsorted(u, P["t"]).unsqueeze(1), 1.0)
        pred, obs = pr.sum(0), onehot.sum(0)
        info = torch.diag(pr.sum(0)) - pr.T @ pr
    inv = {i: s for s, i in g.v.structured.items()}
    rel = (pred - obs) / obs.clamp(min=1)
    big = obs >= 200
    j_all = int(rel.abs().argmax())
    j_big = int((rel.abs() * big).argmax())
    out["fisher"] = {
        "rows": int(P["rows"]),
        "positions": len(P["t"]),
        "tokens": len(u),
        "b_before_max_abs": float(head.res.bias.detach()[u].abs().max()),
        "worst_token": [inv[int(u[j_all])], float(pred[j_all]), float(obs[j_all]), float(rel[j_all])],
        "worst_token_200": [inv[int(u[j_big])], float(pred[j_big]), float(obs[j_big]), float(rel[j_big])],
        "rank_info": int(torch.linalg.matrix_rank(info, hermitian=True)),
        "never_next": [inv[int(t)] for t in u[obs == 0]],
    }
    ev0 = evaluate(model, None, g, te["ctx"], te["dt"], te["truth"])
    out["fisher"]["test_before"] = {k: metrics(ev0["c"], ev0["q"])[k] for k in ("accuracy", "ece", "cal_slope")}
    out["fisher"]["scores"] = fisher_intercept(model, g, tr["ctx"][ti], tr["truth"][ti])
    b_after = head.res.bias.detach()
    out["fisher"]["b_never_next"] = {inv[int(t)]: float(b_after[int(t)]) for t in u[obs == 0]}
    ev1 = evaluate(model, None, g, te["ctx"], te["dt"], te["truth"])
    out["fisher"]["test_after"] = {k: metrics(ev1["c"], ev1["q"])[k] for k in ("accuracy", "ece", "cal_slope")}
    print(json.dumps(out["fisher"]), flush=True)

    # --- calibration on the validation rows (the training period)
    evv = evaluate(model, None, g, tr["ctx"][vi], tr["dt"][vi], tr["truth"][vi])
    out["validation"] = metrics(evv["c"], evv["q"])
    print(
        "validation:",
        {k: round(out["validation"][k], 4) for k in ("accuracy", "mean_q", "ece", "cal_slope", "spiegelhalter_z")},
        flush=True,
    )

    # --- refits with the token decoder frozen
    if a.refits:
        names = [inv[int(t)] for t in u]
        fields = sorted({n.split("=", 1)[0] for n in names})
        field = torch.tensor([fields.index(n.split("=", 1)[0]) for n in names])
        Pv = positions(model, g, tr["ctx"][vi], tr["truth"][vi])
        fitted = {
            "b": {"A": head.res.weight.detach().double()[u], "b": b_after.double()[u], "s": torch.ones(len(fields), dtype=torch.float64)}
        }
        fitted["slope"] = fit_head(P, head, u, field, "slope")
        fitted["A"] = fit_head(P, head, u, field, "A")
        ridge = {lam: fit_head(P, head, u, field, "ridge", lam) for lam in RIDGE}
        ridge_loss = {lam: val_loss(Pv, head, u, field, prm) for lam, prm in ridge.items()}
        best = min(ridge_loss, key=lambda k: ridge_loss[k])
        fitted["ridge"] = ridge[best]
        out["refits"] = {"ridge_lambda": best, "ridge_val_loss": {str(k): v for k, v in ridge_loss.items()}}
        for name, prm in fitted.items():
            m2 = copy.deepcopy(model)
            with torch.no_grad():
                m2.head.res.weight[u] = prm["A"].float()
                b_full = m2.head.res.bias.detach().clone()
                b_full[u] = prm["b"].float()
                if name == "slope":
                    s_tok = torch.ones_like(b_full)
                    s_tok[u] = prm["s"][field].float()
                    m2.head = SlopeHead(m2.head, s_tok, b_full)
                else:
                    m2.head.res.bias.copy_(b_full)
            ev = evaluate(m2, None, g, te["ctx"], te["dt"], te["truth"])
            out["refits"][name] = metrics(ev["c"], ev["q"]) | {"val_loss": val_loss(Pv, head, u, field, prm)}
            r = out["refits"][name]
            print(
                f"refit {name}: accuracy {r['accuracy']:.4f} ece {r['ece']:.4f} slope {r['cal_slope']:.3f} val loss {r['val_loss']:.4f}",
                flush=True,
            )

    # --- by test week
    if a.labels is not None and a.feat is not None:
        assert np.array_equal(np.load(a.feat / "truth.npz")["te"], z["te_truth"]), "feature rows do not match rows.npz"
        f = pd.read_parquet(a.feat / "features.parquet", columns=["split", "case_id"])
        cid = f.loc[f["split"] == "te", "case_id"].astype(str).to_numpy()
        lab = pd.read_parquet(a.labels, columns=["case_id", "week"])
        week = pd.Series(lab["week"].to_numpy(), index=lab["case_id"].astype(str)).reindex(cid).to_numpy()
        df = pd.DataFrame({"week": week, "c": ev1["c"], "q": ev1["q"]})
        cl = a.feat / "claims.npz"
        if cl.exists():
            b = np.load(cl, allow_pickle=True)
            for m in ("catboost", "logreg_emb"):
                df[f"c_{m}"], df[f"q_{m}"] = b[f"c_{m}"], b[f"q_{m}_platt"]
        df["block"] = (df["week"] // 5) * 5
        wk = df.drop(columns="week").groupby("block")
        out["weeks"] = {
            str(int(k)): {c: float(v) for c, v in r.items()} | {"n": int(n)}
            for (k, r), n in zip(wk.mean().iterrows(), wk.size(), strict=True)
        }
        print(df.groupby("block").mean().round(4).assign(n=df.groupby("block").size()).to_string(), flush=True)

    (a.run / "extra.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"written to {a.run / 'extra.json'} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
