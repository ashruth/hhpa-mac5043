"""Windows and splits. Readings come from the encrypted home stores and stay in memory only."""
import datetime as dt

import numpy as np
import torch

from home_store import HOMES_DIR, connect, read_range
from generate_synthetic import dosm_snapshot, generate

YEAR, K = 2025, 7
doy = lambda m: (dt.date(YEAR, m, 1) - dt.date(YEAR, 1, 1)).days  # noqa: E731
SPLITS = {"train": (K, doy(10)), "val": (doy(10), doy(11)), "test": (doy(11), 365)}


def load_from_stores():
    """Return (load, regions, pids) for every home. load: (homes, 365, 48) kWh.

    Homes are put in meter order so that a seed selects the same homes on every machine
    (pseudonyms depend on each machine's secret key). Only the simulation can do this.
    """
    found = []
    for path in sorted(HOMES_DIR.glob("*.db")):
        conn = connect(path.stem)
        rows = read_range(conn, f"{YEAR}-01-01", f"{YEAR}-12-31")
        meter = conn.execute("SELECT meter_id FROM key_vault").fetchone()[0]
        region = conn.execute("SELECT region FROM household").fetchone()[0]
        found.append((meter, np.array([r[2] for r in rows], dtype=np.float32).reshape(-1, 48), region, path.stem))
        conn.close()
    found.sort(key=lambda f: f[0])
    return np.stack([f[1] for f in found]), np.array([f[2] for f in found]), [f[3] for f in found]


def extra_homes(n: int, seed: int) -> np.ndarray:
    """Homes outside the federation, from the same generator: attack non-members, shadows, scale test."""
    return generate(n, seed, dosm_snapshot()).astype(np.float32)


class Homes:
    """Per-home windows, scaled with each home's own training mean and SD (which never leave the home)."""

    def __init__(self, load: np.ndarray):
        self.load = torch.tensor(load)
        self.n = len(load)
        train = self.load[:, :SPLITS["train"][1]]
        self.mu = train.mean((1, 2))[:, None, None]
        self.sd = train.std((1, 2))[:, None, None]
        self.z = (self.load - self.mu) / self.sd

    def windows(self, split: str, raw: bool = False):
        """x: (homes, windows, 7, 48), y: (homes, windows, 48). A window predicts the day after its 7 days."""
        a, b = SPLITS[split]
        src = self.load if raw else self.z
        x = torch.stack([src[:, d - K:d] for d in range(a, b)], 1)
        return x, src[:, a:b]

    def to_kwh(self, pred: torch.Tensor) -> torch.Tensor:
        return pred * self.sd + self.mu

    def subset(self, idx) -> "Homes":
        return Homes(self.load[idx].numpy())


def errors(pred_kwh: torch.Tensor, homes: Homes, split: str) -> dict:
    """Errors per half-hour in kWh: over all homes, per home, and for fixed groups of 10 homes.

    The group error is what the utility would see, because it only receives group forecasts (FR6).
    """
    y = homes.windows(split, raw=True)[1]
    e = pred_kwh - y
    n = homes.n // 10 * 10
    ge, gy = (t[:n].reshape(n // 10, 10, *t.shape[1:]).sum(1) for t in (e, y))
    return {"rmse": (e ** 2).mean().sqrt().item(), "mae": e.abs().mean().item(),
            "home_rmse": (e ** 2).mean((1, 2)).sqrt().tolist(),
            "group_mape": 100 * (ge.abs() / gy).mean().item(), "group_rmse": (ge ** 2).mean().sqrt().item()}
