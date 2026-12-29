"""Membership inference: was this home in the training federation? (RQ2, PR6)

Two attackers, both given the released model and a candidate home's readings:
  threshold  a lower loss means "member"
  shadow     a logistic regression trained on four shadow federations whose membership the attacker
             knows (Shokri et al.); its inputs are the model's loss, the loss of the 7-day average on
             the same window (how hard the window is) and their ratio
Members: the 100 federated homes, training months. Non-members: 100 new homes, same months, new for
each seed. AUC 0.5 is guessing. TPR at 1% FPR shows whether a few homes are exposed badly.
"""
import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines import train_centralized
from common import ROOT
from data import Homes, extra_homes, load_from_stores
from model import predict
from runs import CFG, MODELS

SETUPS = ["A", "B", "C", "clip"] + [f"D_eps{e}" for e in reversed(CFG["eps_year"])]


def features(w: np.ndarray, homes: Homes, pooled_scale=None) -> np.ndarray:
    """(homes, windows, 3). With several models (Arm C) the attacker takes the best-fitting one."""
    x, y = homes.windows("train", raw=True)
    mu, sd = pooled_scale if pooled_scale else (homes.mu, homes.sd)
    models = np.unique(np.atleast_2d(w), axis=0)
    losses = []
    for m in models:
        pred = predict(torch.tensor(m), (x - mu[..., None]) / sd[..., None] if mu.dim() else (x - mu) / sd) * sd + mu
        losses.append((((pred - y) / homes.sd) ** 2).mean(2))
    losses = torch.stack(losses)
    loss = losses[losses.mean(2).argmin(0), torch.arange(homes.n)]
    base = (((x.mean(2) - y) / homes.sd) ** 2).mean(2)
    return torch.stack([loss, base, (loss / base).log()], 2).numpy()


def scale_of(homes: Homes):
    tr = homes.windows("train", raw=True)[1]
    return tr.mean(), tr.std()


def scores(s_in, s_out) -> dict:
    lab = np.r_[np.ones(len(s_in)), np.zeros(len(s_out))]
    val = np.r_[s_in, s_out]
    fpr, tpr, _ = roc_curve(lab, val)
    return {"auc": float(roc_auc_score(lab, val)), "tpr_at_1pct_fpr": float(tpr[fpr <= 0.01].max())}


def fit(f_in, f_out):
    X, y = np.concatenate([f_in, f_out]), np.r_[np.ones(len(f_in)), np.zeros(len(f_out))]
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)


def attack(f_in, f_out, shadow=None) -> dict:
    out = {"threshold_window": scores(-f_in[..., 0].ravel(), -f_out[..., 0].ravel()),
           "threshold_home": scores(-f_in[..., 0].mean(1), -f_out[..., 0].mean(1))}
    if shadow:
        win, home = shadow
        p = lambda m, f: m.decision_function(f)  # noqa: E731
        out["shadow_window"] = scores(p(win, f_in.reshape(-1, 3)), p(win, f_out.reshape(-1, 3)))
        out["shadow_home"] = scores(p(home, f_in.mean(1)), p(home, f_out.mean(1)))
    return out


def main() -> None:
    torch.set_num_threads(2)
    fed = Homes(load_from_stores()[0])
    outside = {s: Homes(extra_homes(100, 7000 + s)) for s in CFG["seeds"]}
    sh_in = [Homes(extra_homes(100, 5000 + k)) for k in range(4)]
    sh_out = [Homes(extra_homes(100, 6000 + k)) for k in range(4)]
    records = []
    for setup in SETUPS:
        pool = (lambda h: scale_of(h)) if setup == "A" else (lambda h: None)
        fi, fo = [], []
        for k in range(4):
            w = np.load(MODELS / f"shadow_{setup}_{k}.npy")
            fi.append(features(w, sh_in[k], pool(sh_in[k])))
            fo.append(features(w, sh_out[k], pool(sh_in[k])))
        fi, fo = np.concatenate(fi), np.concatenate(fo)
        shadow = (fit(fi.reshape(-1, 3), fo.reshape(-1, 3)), fit(fi.mean(1), fo.mean(1)))
        for s in CFG["seeds"]:
            w = np.load(MODELS / f"{setup}_s{s}.npy")
            rec = attack(features(w, fed, pool(fed)), features(w, outside[s], pool(fed)), shadow)
            records.append({"setup": setup, "seed": s, **rec})
            k = s % 4                 # null control: same attack on a model that never saw either group
            w, pk = np.load(MODELS / f"shadow_{setup}_{k}.npy"), pool(sh_in[k])
            records.append({"setup": f"null {setup}", "seed": s, **attack(features(w, fed, pk), features(w, outside[s], pk), shadow)})
        for name in (setup, f"null {setup}"):
            print(name, {a: round(float(np.mean([r[a]["auc"] for r in records if r["setup"] == name])), 3)
                         for a in ("threshold_window", "threshold_home", "shadow_window", "shadow_home")}, flush=True)
    # Positive control: a model that must leak
    for i, s in enumerate(CFG["seeds"]):
        five = fed.subset(list(range(5 * i, 5 * i + 5)))
        w = train_centralized(five, s, 200, CFG).numpy()
        records.append({"setup": "overfitted control", "seed": s, **attack(features(w, five), features(w, outside[s]))})
    (ROOT / "results" / "raw" / "membership.json").write_text(json.dumps(records))


if __name__ == "__main__":
    sys.exit(main())
