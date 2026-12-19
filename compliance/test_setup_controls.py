"""Proof-of-setup checks for PR2 (pseudonymisation) and encryption at rest.

1. No home store file can be opened with a wrong key.
2. Raw meter IDs appear only in each home's key_vault table, never in a day partition.
3. Every day partition holds 48 non-negative readings.
Prints PASS/FAIL per check and writes compliance/setup_checks.log
"""
import secrets
import sys
from pathlib import Path

import sqlcipher3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import ROOT, get_secret  # noqa: E402
from home_store import HOMES_DIR, list_partitions  # noqa: E402

results = []
homes = sorted(HOMES_DIR.glob("*.db"))

# 1. wrong key cannot read
bad = 0
for p in homes:
    c = sqlcipher3.connect(str(p))
    c.execute("PRAGMA cipher_log_level = NONE")
    c.execute(f"PRAGMA key = \"x'{secrets.token_hex(32)}'\"")
    try:
        c.execute("SELECT count(*) FROM sqlite_master").fetchone(); bad += 1
    except sqlcipher3.DatabaseError:
        pass
    c.close()
results.append(("Wrong key cannot open any home store", bad == 0, f"{len(homes) - bad}/{len(homes)} refused"))

# 2 and 3
leaks, wrong_days = 0, 0
for p in homes:
    c = sqlcipher3.connect(str(p))
    c.execute(f"PRAGMA key = \"x'{get_secret('db_key')}'\"")
    for t in list_partitions(c):
        rows = c.execute(f"SELECT household_pid, kwh FROM {t}").fetchall()
        leaks += sum(1 for pid, _ in rows if pid.startswith("MTR-"))
        if len(rows) != 48 or any(k < 0 for _, k in rows):
            wrong_days += 1
    c.close()
results.append(("No raw meter ID outside key_vault", leaks == 0, f"{leaks} matches"))
results.append(("Every day partition has 48 non-negative readings", wrong_days == 0, f"{wrong_days} bad partitions"))

lines = [f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})" for name, ok, detail in results]
print("\n".join(lines))
(ROOT / "compliance" / "setup_checks.log").write_text("\n".join(lines) + "\n")
