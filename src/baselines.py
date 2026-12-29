"""Arm A (centralized), Arm C (clustered, after Briggs et al.), and the no-sharing baselines."""
import numpy as np
import torch
from sklearn.cluster import KMeans

from data import K, SPLITS, Homes
from federated import local_train, train_federated
from model import init_vector


def pooled(homes: Homes) -> Homes:
    """Arm A scales with one pooled mean and SD, because the operator sees all readings."""
    p = Homes(homes.load.numpy())
    train = p.load[:, :SPLITS["train"][1]]
    p.mu, p.sd = train.mean().expand(p.n, 1, 1), train.std().expand(p.n, 1, 1)
    p.z = (p.load - p.mu) / p.sd
    return p


def train_centralized(homes: Homes, seed: int, epochs: int, cfg: dict) -> torch.Tensor:
    x, y = homes.windows("train")
    x, y = x.flatten(0, 1)[None], y.flatten(0, 1)[None]
    gen = torch.Generator().manual_seed(seed)
    return local_train(init_vector(seed)[None], x, y, epochs, cfg["learning_rate"], cfg["batch_size"], gen)[0]


def cluster_homes(homes: Homes, k: int, seed: int) -> np.ndarray:
    """Group homes by their scaled mean daily profile over the training months."""
    profile = homes.z[:, :SPLITS["train"][1]].mean(1).numpy()
    return KMeans(k, n_init=10, random_state=seed).fit_predict(profile)


def train_clustered(homes: Homes, seed: int, cfg: dict):
    """One FedAvg model per cluster. Returns one weight vector per home and the labels."""
    labels = cluster_homes(homes, cfg["clusters"], seed)
    w = torch.zeros(homes.n, len(init_vector(seed)))
    for c in range(cfg["clusters"]):
        idx = np.flatnonzero(labels == c)
        w[idx] = train_federated(homes.subset(idx), seed + 1000 * (c + 1), cfg).weights
    return w, labels


def fine_tune(w: torch.Tensor, homes: Homes, seed: int, epochs: int, cfg: dict) -> torch.Tensor:
    """Each home continues training on its own data; nothing more is shared."""
    w = w if w.dim() == 2 else w.expand(homes.n, -1)
    x, y = homes.windows("train")
    gen = torch.Generator().manual_seed(seed + 77)
    return local_train(w, x, y, epochs, cfg["learning_rate"], cfg["batch_size"], gen)


def seven_day_average(homes: Homes, split: str) -> torch.Tensor:
    return homes.windows(split, raw=True)[0].mean(2)


def last_week(homes: Homes, split: str) -> torch.Tensor:
    """Same half-hour, same weekday, one week earlier."""
    return homes.windows(split, raw=True)[0][:, :, K - 7]
