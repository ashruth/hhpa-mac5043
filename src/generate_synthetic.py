"""Generate one year of half-hourly load for synthetic Malaysian households.

Calibration: the average household's monthly kWh is set to DOSM monthly domestic
consumption (sector 'local_domestic', millions of kWh) divided by the number of
households. DOSM's domestic sector includes public lighting, so this slightly
overstates household use. The daily shape, weekday/weekend pattern and spread
between homes are synthetic design parameters, not measured facts.
Output: data/raw/synthetic_readings.csv (meter_id, region, timestamp, kwh)
"""
import io
import sys

import numpy as np
import pandas as pd
import requests

from common import ROOT, load_config, set_seed


def dosm_monthly_kwh_per_household(cfg: dict) -> pd.Series:
    resp = requests.get(cfg["dosm_electricity_csv"], timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), parse_dates=["date"])
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_dir / "dosm_electricity_consumption.csv", index=False)
    dom = df[(df["sector"] == cfg["dosm_sector"]) & (df["date"].dt.year == cfg["year"])]
    if len(dom) != 12:
        sys.exit(f"Expected 12 months of DOSM data for {cfg['year']}, found {len(dom)}")
    # consumption is in millions of kWh
    per_hh = dom.set_index(dom["date"].dt.month)["consumption"] * 1e6 / cfg["households_2025"]
    return per_hh


def daily_shape(rng: np.random.Generator) -> np.ndarray:
    """48-slot synthetic daily shape: overnight cooling, morning rise, evening peak."""
    t = np.arange(48) / 2.0  # hour of day
    peak_hour = 20.5 + rng.normal(0, 0.75)
    shape = (0.35
             + 0.25 * np.exp(-0.5 * ((t - 7.0) / 1.2) ** 2)
             + 0.80 * np.exp(-0.5 * ((t - peak_hour) / 1.8) ** 2)
             + 0.40 * ((t >= 23) | (t < 6)))
    return shape / shape.mean()


def main() -> None:
    cfg = load_config("generator.yaml")
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    target = dosm_monthly_kwh_per_household(cfg)

    days = pd.date_range(f"{cfg['year']}-01-01", f"{cfg['year']}-12-31", freq="D")
    slots = pd.timedelta_range(0, periods=48, freq="30min")
    regions = np.array(cfg["regions"])[np.arange(cfg["n_homes"]) % len(cfg["regions"])]
    scales = rng.lognormal(mean=0.0, sigma=0.35, size=cfg["n_homes"])
    scales = scales / scales.mean()

    frames = []
    for h in range(cfg["n_homes"]):
        shape = daily_shape(rng)
        weekend_lift = 1.0 + rng.uniform(0.05, 0.20)
        loads = []
        for d in days:
            factor = weekend_lift if d.dayofweek >= 5 else 1.0
            day = shape * factor * rng.lognormal(0, 0.10) * rng.lognormal(0, 0.15, size=48)
            loads.append(day)
        loads = np.concatenate(loads)
        ts = np.repeat(days.values, 48) + np.tile(slots.values, len(days))
        month = pd.DatetimeIndex(ts).month
        # scale each month so this home's total equals its share of the DOSM target
        for m in range(1, 13):
            idx = month == m
            loads[idx] *= target[m] * scales[h] / loads[idx].sum()
        frames.append(pd.DataFrame({
            "meter_id": f"MTR-{h + 1:04d}",
            "region": regions[h],
            "timestamp": pd.DatetimeIndex(ts).strftime("%Y-%m-%dT%H:%M:%S+08:00"),
            "kwh": np.round(loads, 4),
        }))
    out = pd.concat(frames, ignore_index=True)
    path = ROOT / "data" / "raw" / "synthetic_readings.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {len(out):,} readings for {cfg['n_homes']} homes to {path}")
    print("DOSM target kWh per household per month:", target.round(1).to_dict())


if __name__ == "__main__":
    main()
