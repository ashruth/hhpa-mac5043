"""Gradient inversion (deep leakage from gradients, Zhu et al.): rebuild a week of readings from one vector.

The attacker knows the model and the home's mean and SD (a strong assumption) and searches for readings
whose gradient matches the vector seen. Cases, from least to most protected:
  gradient      exact gradient of one training window (worst case, FedAvg-style exposure)
  update        the full FedAvg update after one local epoch over 266 windows
  clipped       the gradient after clipping to C
  noised_eps*   clipped plus one home's noise share, as if secure aggregation had failed
  masked        what the coordinator really receives
Readings are limited to 0-3 kWh, because an attacker would use that knowledge.
Success is judged on detail: the average day is subtracted before the correlation is taken.
"""
import json

import numpy as np
import torch

from common import ROOT
from data import Homes, load_from_stores
from federated import local_train
from ledger import calibrate_sigma
from model import forward_many, init_vector, unflatten
from privacy import SCALE, MaskingHome, clip, noise_share
from runs import CFG

N_HOMES, WINDOW, TOP = 10, 100, 3.0


def gradient(w, x, y, graph=False):
    w = w.requires_grad_(True)
    loss = ((forward_many(unflatten(w), x) - y) ** 2).mean()
    return torch.autograd.grad(loss, w, create_graph=graph)[0]


def invert(w, target, start, lo, hi, seed, restarts=2, steps=800):
    """Return the 8 x 48 day matrix (7 input days, 1 target day) whose gradient is closest to the vector seen.

    The search starts near the average day, which an attacker can know. The logarithm keeps the
    search moving when the match is already close.
    """
    gen = torch.Generator().manual_seed(seed)
    best, best_loss = None, float("inf")
    size = target.norm() ** 2
    for _ in range(restarts):
        z = (start.expand(1, 1, 8, 48) + 0.1 * torch.randn(1, 1, 8, 48, generator=gen, dtype=torch.float64)).requires_grad_(True)
        opt = torch.optim.LBFGS([z], lr=1, max_iter=steps, max_eval=2 * steps, history_size=100, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-14, tolerance_change=1e-16)

        def closure():
            opt.zero_grad()
            g = gradient(w, z[:, :, :7], z[:, :, 7], graph=True)
            loss = torch.log(((g - target) ** 2).sum() / size + 1e-24)
            loss = loss + 1e-2 * (torch.relu(lo - z) ** 2 + torch.relu(z - hi) ** 2).mean()
            loss.backward()
            return loss
        opt.step(closure)
        val = closure().item()
        if np.isfinite(val) and val < best_loss:
            best, best_loss = z.detach().clamp(lo, hi)[0, 0], val
    return best, best_loss


def main() -> None:
    torch.set_num_threads(1)
    homes = Homes(load_from_stores()[0])
    x, y = homes.windows("train")
    x, y = x.double(), y.double()
    average_day = homes.load[:, :273].mean((0, 1)).double()
    c = CFG["clip_norm"][10]
    m = int(CFG["sample_rate"] * homes.n)
    records, example = [], {}
    for h in range(N_HOMES):
        w = init_vector(CFG["seeds"][0]).double()[None]
        gen = torch.Generator().manual_seed(100 + h)
        xh, yh = x[h, WINDOW][None, None], y[h, WINDOW][None, None]
        g = gradient(w.clone(), xh, yh).detach()
        clipped = clip(g, c)
        cases = {"gradient": g, "clipped": clipped}
        cases["update"] = (w - local_train(w.clone(), x[h:h + 1], y[h:h + 1], 1, CFG["learning_rate"], 32, gen)).detach()
        for e in CFG["eps_year"]:
            cases[f"noised_eps{e}"] = noise_share(clip(g, CFG["clip_norm"][e]), calibrate_sigma(e, 0.2, 100), CFG["clip_norm"][e], m, gen)
        peers = [MaskingHome(i) for i in range(m)]
        msg = peers[0].message(cases["noised_eps10"][0], [p.public for p in peers])
        cases["masked"] = torch.tensor(msg.astype(np.int32).astype(np.float64) / SCALE)[None]
        mu, sd = homes.mu[h].double(), homes.sd[h].double()
        lo, hi = ((0 - mu) / sd).item(), ((TOP - mu) / sd).item()
        truth = torch.cat([xh[0, 0], yh[0]]) * sd + mu
        guess = average_day * (mu / average_day.mean())
        records.append({"home": h, "case": "average day", "rmse": (truth - guess).pow(2).mean().sqrt().item(), "corr": 0.0})
        for name, vec in cases.items():
            z, loss = invert(w.clone(), vec, (guess - mu) / sd, lo, hi, seed=h)
            rec = z * sd + mu
            corr = np.corrcoef((rec - guess).flatten(), (truth - guess).flatten())[0, 1]
            records.append({"home": h, "case": name, "rmse": (rec - truth).pow(2).mean().sqrt().item(),
                            "corr": float(corr), "match_loss": loss})
            if h == 0 and name in ("gradient", "noised_eps10", "masked"):
                example[name] = rec.flatten().tolist()
        if h == 0:
            example["truth"] = truth.flatten().tolist()
        print(h, {r["case"]: (round(r["rmse"], 3), round(r["corr"], 2)) for r in records if r["home"] == h}, flush=True)
    (ROOT / "results" / "raw" / "inversion.json").write_text(json.dumps({"records": records, "example": example}))


if __name__ == "__main__":
    main()
