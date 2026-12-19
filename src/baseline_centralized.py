"""Arm A: centralized, non-private baseline (proof of setup).

Reads every home's readings from its encrypted store, trains one LSTM on the pooled
data and reports next-day RMSE and MAE in kWh on the test months.
Writes results/baseline_metrics.json
"""
import json
import platform
import time

import numpy as np
import torch
from torch import nn

from common import ROOT, load_config, set_seed
from home_store import HOMES_DIR, read_range
from model import LoadLSTM, count_parameters
import sqlcipher3
from common import get_secret


def load_home(path, year: int) -> np.ndarray:
    conn = sqlcipher3.connect(str(path))
    conn.execute(f"PRAGMA key = \"x'{get_secret('db_key')}'\"")
    t0 = time.perf_counter()
    rows = read_range(conn, f"{year}-01-01", f"{year}-12-31")
    elapsed = time.perf_counter() - t0
    conn.close()
    kwh = np.array([r[2] for r in rows], dtype=np.float32)
    return kwh.reshape(-1, 48), elapsed


def make_windows(days: np.ndarray, start: int, end: int, k: int):
    xs, ys = [], []
    for d in range(max(start, k), end):
        xs.append(days[d - k:d]); ys.append(days[d])
    return xs, ys


def main() -> None:
    cfg = load_config("baseline.yaml")
    set_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    t_start = time.time()
    year, k = cfg["year"], cfg["input_days"]
    # day indices: Jan-Sep train, Oct validation, Nov-Dec test
    import datetime as dt
    doy = lambda m: (dt.date(year, m, 1) - dt.date(year, 1, 1)).days
    tr_end, va_end = doy(10), doy(11)
    sets = {"train": ([], []), "val": ([], []), "test": ([], [])}
    query_times = []
    homes = sorted(HOMES_DIR.glob("*.db"))
    for path in homes:
        days, qt = load_home(path, year)
        query_times.append(qt)
        for name, (a, b) in {"train": (0, tr_end), "val": (tr_end, va_end), "test": (va_end, len(days))}.items():
            x, y = make_windows(days, a, b, k)
            sets[name][0].extend(x); sets[name][1].extend(y)
    to_t = lambda v: torch.tensor(np.stack(v))
    Xtr, Ytr = to_t(sets["train"][0]), to_t(sets["train"][1])
    Xva, Yva = to_t(sets["val"][0]), to_t(sets["val"][1])
    Xte, Yte = to_t(sets["test"][0]), to_t(sets["test"][1])
    mu, sd = Xtr.mean(), Xtr.std()
    norm = lambda t: (t - mu) / sd

    model = LoadLSTM(hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    loss_fn = nn.MSELoss()
    g = torch.Generator().manual_seed(cfg["seed"])
    t_train = time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(norm(Xtr[idx])), norm(Ytr[idx]))
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val_rmse = torch.sqrt(loss_fn(model(norm(Xva)) * sd + mu, Yva)).item()
        print(f"epoch {epoch + 1}/{cfg['epochs']}  validation RMSE = {val_rmse:.4f} kWh")
    train_seconds = time.time() - t_train
    model.eval()
    with torch.no_grad():
        pred = model(norm(Xte)) * sd + mu
        rmse = torch.sqrt(((pred - Yte) ** 2).mean()).item()
        mae = (pred - Yte).abs().mean().item()
    metrics = {
        "arm": "A_centralized_nonprivate",
        "seed": cfg["seed"],
        "homes": len(homes),
        "train_windows": len(Xtr), "val_windows": len(Xva), "test_windows": len(Xte),
        "model_parameters": count_parameters(model),
        "epochs": cfg["epochs"],
        "test_rmse_kwh": round(rmse, 4),
        "test_mae_kwh": round(mae, 4),
        "train_seconds": round(train_seconds, 1),
        "total_seconds": round(time.time() - t_start, 1),
        "max_365_day_query_seconds": round(max(query_times), 3),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "machine": platform.platform(),
    }
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    (out / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
