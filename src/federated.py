"""Local training and the federated rounds for Arms B, C and D."""
from dataclasses import dataclass, field

import torch

from data import Homes, errors
from ledger import PrivacyLedger, calibrate_sigma
from model import DIM, forward_many, init_vector, predict, unflatten
from privacy import clip, noise_share, plain_sum, secure_sum


def local_train(w0: torch.Tensor, x, y, epochs: int, lr: float, batch: int, gen: torch.Generator) -> torch.Tensor:
    """Train one model per home with Adam. w0: (homes, DIM). Returns the trained weights, same shape."""
    homes, n = y.shape[:2]
    w, m, v, t = w0.clone(), torch.zeros_like(w0), torch.zeros_like(w0), 0
    rows = torch.arange(homes)[:, None]
    for _ in range(epochs):
        order = torch.rand(homes, n, generator=gen).argsort(1)
        for i in range(0, n, batch):
            idx = order[:, i:i + batch]
            w.requires_grad_(True)
            loss = ((forward_many(unflatten(w), x[rows, idx]) - y[rows, idx]) ** 2).mean((1, 2)).sum()
            g, = torch.autograd.grad(loss, w)
            w = w.detach()
            t += 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w = w - lr * (m / (1 - 0.9 ** t)) / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
    return w


@dataclass
class Result:
    weights: torch.Tensor
    averaged: torch.Tensor                       # mean of the last quarter of the models (post-processing)
    curve: list = field(default_factory=list)    # (round, val RMSE, test RMSE)
    joined: list = field(default_factory=list)   # rounds joined by each home
    clipped_share: float = 0.0                   # share of updates longer than C
    ledgers: list = field(default_factory=list)


def train_federated(homes: Homes, seed: int, cfg: dict, eps_year: float = None, clip_norm: float = None,
                    mask: bool = True, use_ledger: bool = True, rounds: int = None, evaluate: Homes = None,
                    sigma: float = None, on_round=None, can_take_part=None) -> Result:
    """Federated averaging with Poisson sampling.

    eps_year None and clip_norm None -> Arm B. clip_norm only -> clipping without noise.
    Both set -> Arm D: ledger check, clip, noise share, mask, sum.
    """
    q, lr, batch, epochs = cfg["sample_rate"], cfg["learning_rate"], cfg["batch_size"], cfg["local_epochs"]
    rounds = rounds or cfg["rounds"]
    evaluate = evaluate or homes
    x, y = homes.windows("train")
    ev = {s: evaluate.windows(s)[0] for s in ("val", "test")}
    gen = torch.Generator().manual_seed(seed)
    w = init_vector(seed)
    if eps_year is not None and sigma is None:
        sigma = calibrate_sigma(eps_year, q, cfg["rounds"], float(cfg["delta"]))
    ledgers = [PrivacyLedger(sigma, q, eps_year, float(cfg["delta"])) for _ in range(homes.n)] if eps_year else []
    joined, tail, curve = torch.zeros(homes.n, dtype=torch.long), torch.zeros(DIM), []
    over = total = 0
    tail_from = rounds - rounds // 4
    for r in range(1, rounds + 1):
        willing = torch.ones(homes.n, dtype=torch.bool)
        if ledgers and use_ledger:                                  # step 1: the home checks its own budget
            willing = torch.tensor([led.can_join() for led in ledgers])
        if can_take_part is not None:                               # consent, checked in the home
            willing &= torch.tensor([can_take_part(h) for h in range(homes.n)])
        selected = (torch.rand(homes.n, generator=gen) < q) & willing   # step 2: Poisson sampling
        idx = selected.nonzero().flatten()
        if len(idx):
            trained = local_train(w.expand(len(idx), -1), x[idx], y[idx], epochs, lr, batch, gen)  # step 3
            update = trained - w
            if clip_norm is None:
                w = w + update.mean(0)
            else:
                over += int((update.norm(dim=1) > clip_norm).sum())
                total += len(idx)
                sent = clip(update, clip_norm)                                                     # step 4
                if sigma:
                    sent = noise_share(sent, sigma, clip_norm, len(idx), gen)
                summed = secure_sum(sent)[0] if mask else plain_sum(sent)                          # step 5
                w = w + summed / (q * homes.n)     # expected, not actual, number of homes
        joined += selected
        for h, led in enumerate(ledgers):                           # step 6: every home records the round
            if willing[h]:
                led.record_round(bool(selected[h]))
        if on_round is not None:
            on_round(r, w, selected, ledgers)
        if r > tail_from:
            tail += w / (rounds - tail_from)
        if r % 5 == 0 or r == rounds:
            curve.append((r, *(errors(evaluate.to_kwh(predict(w, ev[s])), evaluate, s)["rmse"] for s in ("val", "test"))))
    return Result(w, tail, curve, joined.tolist(), over / total if total else 0.0, ledgers)
