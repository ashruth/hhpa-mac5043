"""Profile the dataset: size, features, missingness, identifiers, per-region load.

Writes results/profile.json and results/fig_profile.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "raw" / "synthetic_readings.csv")
    ts = pd.to_datetime(df["timestamp"].str[:19])
    daily = df.assign(date=ts.dt.date).groupby(["meter_id", "date"])["kwh"].sum()
    profile = {
        "rows": int(len(df)),
        "homes": int(df["meter_id"].nunique()),
        "first_timestamp": df["timestamp"].min(),
        "last_timestamp": df["timestamp"].max(),
        "interval_minutes": 30,
        "features": list(df.columns),
        "missing_share": {c: float(df[c].isna().mean()) for c in df.columns},
        "negative_kwh_rows": int((df["kwh"] < 0).sum()),
        "duplicate_rows": int(df.duplicated(["meter_id", "timestamp"]).sum()),
        "kwh_per_reading": df["kwh"].describe().round(4).to_dict(),
        "mean_daily_kwh_per_home": round(float(daily.mean()), 3),
        "mean_daily_kwh_by_region": df.assign(date=ts.dt.date).groupby(["region", "meter_id", "date"])["kwh"]
                                      .sum().groupby("region").mean().round(3).to_dict(),
        "direct_identifiers": ["meter_id"],
        "quasi_identifiers": ["region", "timestamp (with load pattern)"],
        "sensitive_attributes": ["kwh series (reveals occupancy and routines)"],
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "profile.json").write_text(json.dumps(profile, indent=2, default=str))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    one = df[df["meter_id"] == "MTR-0001"].head(48 * 7)
    ax[0].plot(range(len(one)), one["kwh"].to_numpy(), color="black", lw=0.8)
    ax[0].set_title("MTR-0001, first 7 days"); ax[0].set_xlabel("Half-hour slot"); ax[0].set_ylabel("kWh")
    monthly = df.assign(m=ts.dt.month).groupby(["m", "meter_id"])["kwh"].sum().groupby("m").mean()
    ax[1].bar(monthly.index, monthly.to_numpy(), color="grey", edgecolor="black")
    ax[1].set_title("Mean kWh per home by month"); ax[1].set_xlabel("Month")
    fig.tight_layout(); fig.savefig(out / "fig_profile.png", dpi=150)
    print(json.dumps(profile, indent=2, default=str))


if __name__ == "__main__":
    main()
