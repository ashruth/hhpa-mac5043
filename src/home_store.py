"""Encrypted home-node store (SQLite + SQLCipher), one table partition per day.

Each home has its own database file in data/homes/ and its own keys: one HMAC key
for the pseudonym and one database key, both derived per home (common.derive_key).
"""
import csv
import datetime as dt
import hashlib
import hmac

import sqlcipher3

from common import ROOT, derive_key

HOMES_DIR = ROOT / "data" / "homes"
SCHEMA = """
CREATE TABLE IF NOT EXISTS household (household_pid TEXT PRIMARY KEY, region TEXT);
CREATE TABLE IF NOT EXISTS key_vault (meter_id TEXT PRIMARY KEY, household_pid TEXT);
CREATE TABLE IF NOT EXISTS consent (purpose TEXT PRIMARY KEY, notice_version TEXT, given_at TEXT, withdrawn_at TEXT);
CREATE TABLE IF NOT EXISTS privacy_ledger (round_no INTEGER PRIMARY KEY, selected INTEGER, sigma REAL,
    sample_rate REAL, delta REAL, eps_outsider REAL, eps_coordinator REAL);
CREATE TABLE IF NOT EXISTS request_log (kind TEXT, requested_at TEXT, done_at TEXT, detail TEXT);
"""


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def pseudonym(meter_id: str) -> str:
    key = bytes.fromhex(derive_key("hmac", meter_id))
    return hmac.new(key, meter_id.encode(), hashlib.sha256).hexdigest()[:32]


def open_file(path, key_hex: str):
    conn = sqlcipher3.connect(str(path))
    conn.execute("PRAGMA cipher_log_level = NONE")
    conn.execute(f"PRAGMA key = \"x'{key_hex}'\"")
    return conn


def connect(home_pid: str):
    HOMES_DIR.mkdir(parents=True, exist_ok=True)
    conn = open_file(HOMES_DIR / f"{home_pid}.db", derive_key("db", home_pid))
    conn.executescript(SCHEMA)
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


def has_consent(conn, purpose: str = "load_forecasting") -> bool:
    row = conn.execute("SELECT withdrawn_at FROM consent WHERE purpose=?", (purpose,)).fetchone()
    return row is not None and row[0] is None


def withdraw_consent(conn, purpose: str = "load_forecasting") -> None:
    conn.execute("UPDATE consent SET withdrawn_at=? WHERE purpose=?", (now(), purpose))
    conn.commit()


def drop_before(conn, cutoff: str) -> int:
    """Retention: drop whole day partitions older than cutoff (PR5). Returns count dropped."""
    old = [p for p in list_partitions(conn) if p < partition_name(cutoff)]
    for p in old:
        conn.execute(f"DROP TABLE {p}")
    conn.commit()
    return len(old)


def export_csv(conn, path) -> int:
    """Access and portability (PR8): write every stored reading to CSV. Returns rows written."""
    rows = read_range(conn, "0000-00-00", "9999-99-99")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reading_date", "slot", "kwh"])
        w.writerows(rows)
    return len(rows)


def erase(conn) -> int:
    """Erasure (PR5): drop all readings, the meter link and the consent. The ledger is kept.

    VACUUM rewrites the file so that the dropped pages are not left behind.
    """
    parts = list_partitions(conn)
    start = now()
    for p in parts:
        conn.execute(f"DROP TABLE {p}")
    for t in ("key_vault", "household", "consent"):
        conn.execute(f"DELETE FROM {t}")
    conn.execute("INSERT INTO request_log VALUES ('erasure', ?, ?, ?)", (start, now(), f"{len(parts)} partitions dropped"))
    conn.commit()
    conn.execute("VACUUM")
    return len(parts)
