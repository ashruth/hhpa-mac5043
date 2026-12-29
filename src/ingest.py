"""FR1/PR2: ingest synthetic readings into one encrypted store per home.

Meter IDs are replaced with keyed HMAC-SHA256 pseudonyms at ingestion. The
meter_id to pseudonym link is kept only in the home's own key_vault table.
"""
import shutil
import time

import pandas as pd
import pandera.pandas as pa

from common import ROOT, load_config
from home_store import HOMES_DIR, connect, now, pseudonym, write_day

SCHEMA = pa.DataFrameSchema({
    "meter_id": pa.Column(str, pa.Check.str_matches(r"^MTR-\d{4}$")),
    "region": pa.Column(str),
    "timestamp": pa.Column(str),
    "kwh": pa.Column(float, pa.Check.ge(0), nullable=True),
}, unique=["meter_id", "timestamp"])


def main() -> None:
    cfg = load_config("generator.yaml")
    df = pd.read_csv(ROOT / "data" / "raw" / "synthetic_readings.csv")
    SCHEMA.validate(df, lazy=True)
    df["date"] = df["timestamp"].str[:10]
    shutil.rmtree(HOMES_DIR, ignore_errors=True)      # start clean: stores from an older version use other keys
    t0 = time.time()
    flagged_days = 0
    for meter_id, g in df.groupby("meter_id"):
        pid = pseudonym(meter_id)
        conn = connect(pid)
        conn.execute("INSERT OR REPLACE INTO household VALUES (?,?)", (pid, g["region"].iloc[0]))
        conn.execute("INSERT OR REPLACE INTO key_vault VALUES (?,?)", (meter_id, pid))
        conn.execute("INSERT OR REPLACE INTO consent VALUES ('load_forecasting', 'v1', ?, NULL)", (now(),))
        for date_str, day in g.groupby("date"):
            missing = day["kwh"].isna().mean()
            if len(day) != 48 or missing > 0.05:
                flagged_days += 1
                continue
            write_day(conn, pid, date_str, day["kwh"].to_numpy())
        conn.commit()
        conn.close()
    print(f"Ingested {df['meter_id'].nunique()} homes in {time.time() - t0:.1f} s; flagged days: {flagged_days}")


if __name__ == "__main__":
    main()
