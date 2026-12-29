"""Run the experiment matrix. Every run writes one JSON file to results/raw/ and its weights to results/models/.

  python runs.py pilot      tune on October with a separate seed
  python runs.py main       Arms A to D, clipping only, no-ledger ablation, no-sharing baselines
  python runs.py scale      Arm D with 300 and 1,000 homes
  python runs.py shadow     attacker's shadow models
Finished runs are skipped, so an interrupted sweep can be restarted.
"""
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch

from baselines import (fine_tune, last_week, pooled, seven_day_average, train_centralized,
                       train_clustered)
from common import ROOT, load_config
from data import Homes, errors, extra_homes, load_from_stores
from federated import train_federated
from ledger import epsilon
from model import init_vector, predict

RAW, MODELS = ROOT / "results" / "raw", ROOT / "results" / "models"
CFG = load_config("federated.yaml")
_homes = None


def fed_homes() -> Homes:
    global _homes
    if _homes is None:
        _homes = Homes(load_from_stores()[0])
    return _homes


def score(w, homes, split="test"):
    return errors(homes.to_kwh(predict(w, homes.windows(split)[0])), homes, split)


def run(job: dict) -> dict:
    """job: name, arm, seed and options. Returns the record that is saved."""
    arm, seed = job["arm"], job["seed"]
    cfg = {**CFG, "clip_norm": CFG["clip_norm"].get(job.get("eps", 10)), **job.get("cfg", {})}
    split = job.get("split", "test")
    homes = Homes(extra_homes(job["homes"], job["cohort"])) if "cohort" in job else fed_homes()
    out, w = {}, None
    if arm in ("A", "A_home"):
        h = pooled(homes) if arm == "A" else homes
        w = train_centralized(h, seed, cfg["centralized_epochs"], cfg)
        out = score(w, h, split)
    elif arm == "C":
        w, labels = train_clustered(homes, seed, cfg)
        out = score(w, homes, split)
        out["cluster_sizes"] = np.bincount(labels).tolist()
        out["fine_tuned"] = score(fine_tune(w, homes, seed, cfg["fine_tune_epochs"], cfg), homes, split)
    elif arm == "local":
        w = fine_tune(init_vector(seed), homes, seed, cfg["local_only_epochs"], cfg)
        out = score(w, homes, split)
    elif arm in ("avg7", "lastweek"):
        out = errors((seven_day_average if arm == "avg7" else last_week)(homes, split), homes, split)
    else:                                   # B, clip, D, D_noledger, D_nomask, scale
        members = homes
        if "extra" in job:
            members = Homes(np.concatenate([homes.load.numpy(), extra_homes(job["extra"], 9000 + seed)]))
        r = train_federated(members, seed, cfg, eps_year=job.get("eps"), clip_norm=cfg["clip_norm"] if arm != "B" else None,
                            mask=job.get("mask", True), use_ledger=arm != "D_noledger", rounds=job.get("rounds"), evaluate=homes)
        w = r.weights
        out = score(w, homes, split)
        if arm in ("B", "D") and "extra" not in job:      # stays in the home, so it costs no privacy
            out["fine_tuned"] = score(fine_tune(w, homes, seed, cfg["fine_tune_epochs"], cfg), homes, split)
        out["averaged"] = {k: v for k, v in score(r.averaged, homes, split).items()}
        out["averaged_val_rmse"] = score(r.averaged, homes, "val")["rmse"]
        out.update(curve=r.curve, joined=r.joined, clipped_share=r.clipped_share)
        if r.ledgers:
            led = r.ledgers[0]
            out.update(sigma=led.sigma, eps_outsider=max(x.outsider() for x in r.ledgers),
                       eps_coordinator=[round(x.coordinator(), 4) for x in r.ledgers],
                       eps_joined_only=[round(epsilon(led.sigma, led.q, j), 4) for j in r.joined])
        np.save(MODELS / f"{job['name']}__avg.npy", r.averaged.numpy())
    if w is not None and arm != "local":
        np.save(MODELS / f"{job['name']}.npy", w.numpy())
    return out


def worker(job: dict) -> str:
    path = RAW / f"{job['name']}.json"
    if path.exists():
        return f"skip {job['name']}"
    torch.set_num_threads(1)
    t = time.time()
    rec = {"job": job, **run(job), "wall_seconds": None}
    rec["wall_seconds"] = round(time.time() - t, 1)
    path.write_text(json.dumps(rec))
    return f"{job['name']:<28} rmse={rec['rmse']:.4f}  {rec['wall_seconds']:.0f}s"


def execute(jobs: list) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("WORKERS", os.cpu_count() or 2))
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for i, line in enumerate(pool.imap_unordered(worker, jobs, chunksize=1), 1):
            print(f"[{i}/{len(jobs)}] {line}", flush=True)


def pilot_jobs():
    p, s = CFG["pilot"], CFG["pilot_seed"]
    j = lambda name, arm, cfg, **k: dict(name=f"pilot_{name}", arm=arm, seed=s, split="val", cfg=cfg, **k)  # noqa: E731
    for lr in p["learning_rate"]:
        yield j(f"B_lr{lr}", "B", {"learning_rate": lr})
        for c in p["clip_norm"]:
            yield j(f"D_lr{lr}_C{c}", "D", {"learning_rate": lr, "clip_norm": c}, eps=10)
    for e in p["eps_year"]:                   # clipping limit again for each other budget
        for c in p["clip_norm"][:3]:
            yield j(f"D_eps{e}_C{c}", "D", {"clip_norm": c}, eps=e)
    for n in CFG["scale_homes"]:              # and for the tight budget in larger federations
        for c in p["clip_norm"][1:3]:
            yield j(f"scale{n}_eps1_C{c}", "D", {"clip_norm": c}, eps=1, extra=n - 100, mask=False)
    for e in p["centralized_epochs"]:
        yield j(f"A_ep{e}", "A", {"centralized_epochs": e})
    for e in p["fine_tune_epochs"]:
        yield j(f"C_ft{e}", "C", {"fine_tune_epochs": e})
    for e in p["local_only_epochs"]:
        yield j(f"local_ep{e}", "local", {"local_only_epochs": e})


def main_jobs():
    yield dict(name="avg7", arm="avg7", seed=0)
    yield dict(name="lastweek", arm="lastweek", seed=0)
    for s in CFG["seeds"]:
        yield dict(name=f"B_s{s}", arm="B", seed=s)
        for e in CFG["eps_year"]:
            yield dict(name=f"D_eps{e}_s{s}", arm="D", seed=s, eps=e)
        yield dict(name=f"clip_s{s}", arm="clip", seed=s)
        yield dict(name=f"A_s{s}", arm="A", seed=s)
        yield dict(name=f"C_s{s}", arm="C", seed=s)
        yield dict(name=f"local_s{s}", arm="local", seed=s)
        yield dict(name=f"D_nomask_s{s}", arm="D_nomask", seed=s, eps=10, mask=False)
        yield dict(name=f"D_noledger_s{s}", arm="D_noledger", seed=s, eps=10, rounds=200)
        yield dict(name=f"A_home_s{s}", arm="A_home", seed=s)


def scale_jobs():
    for n in CFG["scale_homes"]:
        for s in CFG["scale_seeds"]:
            for e in CFG["scale_eps"]:
                yield dict(name=f"scale{n}_eps{e}_s{s}", arm="D", seed=s, eps=e, extra=n - 100, mask=False,
                           cfg={"clip_norm": CFG["scale_clip_norm"][n][e]})


def shadow_jobs():
    """Four shadow federations per setup, trained on homes that are not in the real one."""
    for k in range(4):
        base = dict(seed=300 + k, homes=100, cohort=5000 + k)
        yield dict(name=f"shadow_A_{k}", arm="A", **base)
        yield dict(name=f"shadow_B_{k}", arm="B", **base)
        yield dict(name=f"shadow_C_{k}", arm="C", **base)
        yield dict(name=f"shadow_clip_{k}", arm="clip", **base)
        for e in CFG["eps_year"]:
            yield dict(name=f"shadow_D_eps{e}_{k}", arm="D", eps=e, **base)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        print("==", stage, flush=True)
        execute(list(globals()[f"{stage}_jobs"]()))
