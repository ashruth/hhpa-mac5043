"""Encrypted home-node store (SQLite + SQLCipher), one table partition per day.

Each home has its own database file in data/homes/. The database key and the
HMAC pseudonymisation key come from the OS keystore (see common.get_secret).
"""
import hashlib
import hmac
from pathlib import Path

import sqlcipher3

from common import ROOT, get_secret

HOMES_DIR = ROOT / "data" / "homes"


def pseudonym(meter_id: str) -> str:
    key = get_secret("hmac_key").encode()
    return hmac.new(key, meter_id.encode(), hashlib.sha256).hexdigest()[:32]


def connect(home_pid: str):
    HOMES_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlcipher3.connect(str(HOMES_DIR / f"{home_pid}.db"))
    db_key = get_secret("db_key")
    conn.execute(f"PRAGMA key = \"x'{db_key}'\"")
    conn.execute("CREATE TABLE IF NOT EXISTS household (household_pid TEXT PRIMARY KEY, region TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS key_vault (meter_id TEXT PRIMARY KEY, household_pid TEXT)")
    return conn


def partition_name(date_str: str) -> str:
    return "d_" + date_str.replace("-", "")


def write_day(conn, pid: str, date_str: str, slots_kwh) -> None:
    t = partition_name(date_str)
    conn.execute(f"CREATE TABLE IF NOT EXISTS {t} (household_pid TEXT, reading_date TEXT, slot INTEGER, kwh REAL, "
                 f"PRIMARY KEY (household_pid, reading_date, slot))")
    conn.executemany(f"INSERT OR REPLACE INTO {t} VALUES (?,?,?,?)",
                     [(pid, date_str, s, float(v)) for s, v in enumerate(slots_kwh)])


def list_partitions(conn) -> list:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'd_[0-9]*' ORDER BY name").fetchall()
    return [r[0] for r in rows]


def read_range(conn, start: str, end: str):
    """Return (reading_date, slot, kwh) rows for dates start..end inclusive (YYYY-MM-DD)."""
    lo, hi = partition_name(start), partition_name(end)
    parts = [p for p in list_partitions(conn) if lo <= p <= hi]
    if not parts:
        return []
    sql = " UNION ALL ".join(f"SELECT reading_date, slot, kwh FROM {p}" for p in parts)
    return conn.execute(sql + " ORDER BY reading_date, slot").fetchall()


def drop_before(conn, cutoff: str) -> int:
    """Retention: drop whole day partitions older than cutoff (PR5). Returns count dropped."""
    dropped = 0
    for p in list_partitions(conn):
        if p < partition_name(cutoff):
            conn.execute(f"DROP TABLE {p}")
            dropped += 1
    conn.commit()
    return dropped
