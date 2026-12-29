"""Time, traffic and memory per round for Arms B and D (RQ3), one process, nothing else running."""
import json
import os
import platform
import time

import numpy as np
import torch

from common import ROOT
from data import Homes, load_from_stores
from federated import local_train
from ledger import calibrate_sigma
from model import DIM, init_vector
from privacy import MaskingHome, clip, decode, noise_share
from runs import CFG

ROUNDS = 30


def peak_mb() -> float:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:              # Windows
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(f"f{i}", ctypes.c_size_t) for i in range(8)]
        c = PMC(); c.cb = ctypes.sizeof(c)
        k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.WinDLL("psapi").GetProcessMemoryInfo(wintypes.HANDLE(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
        return c.f0 / 2 ** 20


def main() -> None:
    torch.set_num_threads(1)
    homes = Homes(load_from_stores()[0])
    x, y = homes.windows("train")
    c, sigma = CFG["clip_norm"][10], calibrate_sigma(10, 0.2, 100)
    rows = []
    for m in (10, 20, 40):
        w, gen = init_vector(0), torch.Generator().manual_seed(0)
        for r in range(ROUNDS + 2):
            idx = torch.randperm(homes.n, generator=gen)[:m]
            t0 = time.perf_counter()
            update = local_train(w.expand(m, -1), x[idx], y[idx], 1, CFG["learning_rate"], 32, gen) - w
            t1 = time.perf_counter()
            update.mean(0)
            t2 = time.perf_counter()
            sent = noise_share(clip(update, c), sigma, c, m, gen)
            t3 = time.perf_counter()
            peers = [MaskingHome(i) for i in range(m)]
            pubs = [p.public for p in peers]
            msgs = [p.message(v, pubs) for p, v in zip(peers, sent)]
            t4 = time.perf_counter()
            total = np.zeros(DIM, dtype=np.uint32)
            for msg in msgs:
                total = total + msg
            decode(total)
            t5 = time.perf_counter()
            if r >= 2:                # two warm-up rounds
                rows.append(dict(m=m, train=t1 - t0, plain_sum=t2 - t1, clip_noise=t3 - t2, mask=t4 - t3, masked_sum=t5 - t4))
    weights = DIM * 4
    out = {"rows": rows, "peak_memory_mb": peak_mb(), "params": DIM,
           "bytes_up_B": weights, "bytes_down_B": weights,
           "bytes_up_D": {m: weights + 32 for m in (10, 20, 40)},              # own public key
           "bytes_down_D": {m: weights + 32 * (m - 1) + 4 for m in (10, 20, 40)},  # peers' keys and m
           "store_mb_per_home": np.mean([p.stat().st_size for p in (ROOT / "data" / "homes").glob("*.db")]) / 2 ** 20,
           "csv_mb_per_home": (ROOT / "data" / "raw" / "synthetic_readings.csv").stat().st_size / 2 ** 20 / 100,
           "machine": {"os": platform.platform(), "cpu_count": os.cpu_count(), "python": platform.python_version(), "torch": torch.__version__}}
    (ROOT / "results" / "raw" / "efficiency.json").write_text(json.dumps(out))
    for m in (10, 20, 40):
        s = {k: np.mean([r[k] for r in rows if r["m"] == m]) for k in rows[0] if k != "m"}
        b, d = s["train"] + s["plain_sum"], s["train"] + s["clip_noise"] + s["mask"] + s["masked_sum"]
        print(f"m={m}: B {b:.3f} s, D {d:.3f} s, ratio {d / b:.2f}", {k: round(v, 4) for k, v in s.items()})


if __name__ == "__main__":
    main()
