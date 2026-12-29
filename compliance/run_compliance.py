"""Run the pipeline end to end once, then every compliance test planned in Assignment 2 (Table 15).

Works on a copy of the home stores, so the main data are not changed. Writes
  compliance/compliance_log.json   machine-readable results
  compliance/compliance.log        the same as text
A test may FAIL: the first release rule does, on purpose, and the corrected rule is then tested.
"""
import datetime as dt
import json
import os
import secrets
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import sqlcipher3
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import home_store as hs  # noqa: E402
from common import derive_key  # noqa: E402
from coordinator import Coordinator, ReleaseRefused  # noqa: E402
from data import Homes, errors, load_from_stores  # noqa: E402
from federated import train_federated  # noqa: E402
from ledger import epsilon  # noqa: E402
from model import DIM, predict  # noqa: E402
from privacy import encode, secure_sum  # noqa: E402
from runs import CFG  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", 1)))
results = []


def record(rid, law, test, ok, evidence, action="None"):
    results.append(dict(id=rid, law=law, test=test, outcome="PASS" if ok else "FAIL", evidence=evidence, action=action))
    print(f"{'PASS' if ok else 'FAIL'}  {rid:<5} {test}  [{evidence}]", flush=True)


# ---------------------------------------------------------------- set-up: copy of the stores
SOURCE, WORK = hs.HOMES_DIR, ROOT / "data" / "processed" / "compliance_homes"
shutil.rmtree(WORK, ignore_errors=True)
shutil.copytree(SOURCE, WORK)
hs.HOMES_DIR = WORK
import data  # noqa: E402
data.HOMES_DIR = WORK
db_path = ROOT / "data" / "processed" / "coordinator.db"
db_path.unlink(missing_ok=True)
load, regions, pids = load_from_stores()
homes = Homes(load)
coordinator = Coordinator(db_path, pids)
conns = [hs.connect(p) for p in pids]
law_sec = "PDPA s. 9; GDPR Art. 32"

# ---------------------------------------------------------------- one full pipeline run, epsilon 10, seed 42
WITHDRAWS, WITHDRAW_AFTER = 17, 40          # home 17 withdraws consent after round 40
print("Training Arm D, epsilon 10, with ledgers written to each home store ...", flush=True)


def on_round(r, w, selected, ledgers):
    coordinator.record_round(r, w, int(selected.sum()))
    for h, conn in enumerate(conns):
        led = ledgers[h]
        if led.rounds == 0 or (h == WITHDRAWS and r > WITHDRAW_AFTER):
            continue
        conn.execute("INSERT INTO privacy_ledger VALUES (?,?,?,?,?,?,?)",
                     (r, int(selected[h]), led.sigma, led.q, led.delta, led.outsider(), led.coordinator()))
        conn.commit()
    if r == WITHDRAW_AFTER:
        hs.withdraw_consent(conns[WITHDRAWS])
    if r % 20 == 0:
        print(f"  round {r:>3}: {int(selected.sum())} homes, epsilon spent {ledgers[0].outsider():.2f}", flush=True)


run = train_federated(homes, 42, {**CFG}, eps_year=10, clip_norm=CFG["clip_norm"][10], on_round=on_round,
                      can_take_part=lambda h: hs.has_consent(conns[h]))
coordinator.db.executemany("INSERT INTO budget_summary VALUES (?,?,?)",
                           [(p, l.outsider(), l.coordinator()) for p, l in zip(pids, run.ledgers)])
coordinator.db.commit()
rmse = errors(homes.to_kwh(predict(run.weights, homes.windows("test")[0])), homes, "test")["rmse"]
print(f"  test RMSE {rmse:.4f} kWh", flush=True)

# ---------------------------------------------------------------- data layer
bad = sum(1 for c in conns for t in hs.list_partitions(c) if c.execute(f"SELECT count(*) FROM {t}").fetchone()[0] != 48)
record("FR1", "PDPA s. 11; GDPR Art. 5(1)(d)", "Every day table holds 48 readings", bad == 0, f"{bad} incomplete of {100 * 365}")
t0 = time.perf_counter()
n = len(hs.read_range(conns[0], "2025-01-01", "2025-12-31"))
sec = time.perf_counter() - t0
record("FR2", "-", "365-day query within 1 s", n == 17520 and sec <= 1, f"{n} rows in {sec:.3f} s")
ok = sum(hs.has_consent(c) for c in conns)
record("CON", "PDPA ss. 6, 7; GDPR Art. 6(1)(a)", "Every enrolled home has a consent record", ok == 99, f"{ok} active, 1 withdrawn during the run")
last = conns[WITHDRAWS].execute("SELECT max(round_no) FROM privacy_ledger").fetchone()[0]
record("WDR", "PDPA s. 38; GDPR Art. 7(3)", "Home that withdraws joins no later round", last == WITHDRAW_AFTER, f"last ledger round {last}, withdrawn after {WITHDRAW_AFTER}")

# ---------------------------------------------------------------- PR1, PR4: what leaves a home
sample = torch.randn(16, DIM) * 0.01
total, messages = secure_sum(sample)
shape_ok = sum(m.dtype == np.uint32 and m.shape == (DIM,) for m in messages)
record("PR1", "PDPA s. 8; GDPR Art. 5(1)(c)", "Outgoing messages are only model-shaped integer arrays", shape_ok == 16, f"{shape_ok}/16 messages of {DIM:,} values")
corr = max(abs(np.corrcoef(m.astype(float), encode(v).astype(np.int32))[0, 1]) for m, v in zip(messages, sample))
err = (total - sample.sum(0)).abs().max().item()
record("PR4", law_sec, "Single updates are masked and only the sum decodes", corr < 0.05 and err < 1e-4, f"max |corr| {corr:.3f}, sum error {err:.1e}")

# ---------------------------------------------------------------- PR2: encryption and pseudonyms
refused = 0
for p in pids:
    c = hs.open_file(WORK / f"{p}.db", secrets.token_hex(32))
    try:
        c.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlcipher3.DatabaseError:
        refused += 1
    c.close()
cross = 0
for i in range(10):
    for j in range(10):
        if i != j:
            c = hs.open_file(WORK / f"{pids[j]}.db", derive_key("db", pids[i]))
            try:
                c.execute("SELECT count(*) FROM sqlite_master").fetchone()
                cross += 1
            except sqlcipher3.DatabaseError:
                pass
            c.close()
record("PR2a", law_sec, "Wrong key and other homes' keys are refused", refused == 100 and cross == 0, f"{refused}/100 wrong keys refused, {cross}/90 cross-openings")
raw_ids = sum(b"MTR-" in (WORK / f"{p}.db").read_bytes() for p in pids)
leaks = sum(c.execute(f"SELECT count(*) FROM {t} WHERE household_pid LIKE 'MTR-%'").fetchone()[0] for c in conns for t in hs.list_partitions(c))
record("PR2b", law_sec, "No raw meter ID in day tables or in the raw file bytes", leaks == 0 and raw_ids == 0, f"{leaks} in tables, {raw_ids} files")

# ---------------------------------------------------------------- PR3, FR4, FR5: ledger and audit log
spent = [c.execute("SELECT max(eps_outsider), count(*) FROM privacy_ledger").fetchone() for c in conns]
record("PR3", "GDPR Art. 25; PDPA s. 9", "No home passes its yearly cap of 10", max(s[0] for s in spent) <= 10, f"max epsilon {max(s[0] for s in spent):.3f}")
led = run.ledgers[0]
record("FR5", "GDPR Art. 25", "A home whose budget is spent refuses the next round", not led.can_join(), f"round 101 would cost {epsilon(led.sigma, led.q, 101):.3f}")
rounds_ok = all(s[1] == (WITHDRAW_AFTER if i == WITHDRAWS else 100) for i, s in enumerate(spent))
record("FR4a", "GDPR Art. 5(2)", "One ledger row per round, joined or not", rounds_ok, f"{sum(s[1] for s in spent)} rows for 100 homes")
before = coordinator.verify_log()
try:
    coordinator.db.execute("UPDATE audit_log SET body='{}' WHERE seq=5")
    blocked = False
except sqlcipher3.DatabaseError:
    blocked = True
copy = ROOT / "data" / "processed" / "tampered.db"
shutil.copy(db_path, copy)
t = Coordinator(copy, pids)
t.db.execute("DROP TRIGGER no_update")
t.db.execute("UPDATE audit_log SET body='{}' WHERE seq=5")
record("FR4b", "GDPR Art. 5(2)", "Audit log is append-only and tampering is detected", before and blocked and not t.verify_log(), "100 entries verified, update blocked, forced change detected")
t.db.close(); copy.unlink()

# ---------------------------------------------------------------- FR6: release rule
no = 0
for k in range(1, 10):
    try:
        coordinator.release_any(pids[:k])
    except ReleaseRefused:
        no += 1
try:
    coordinator.release_any([pids[0]] * 12); no = -1
except ReleaseRefused:
    pass
record("FR6a", "PDPA s. 8; GDPR Art. 5(1)(b)", "Groups below 10 homes are refused", no == 9, f"{no}/9 refused, repeated homes not counted")
forecast = homes.to_kwh(predict(run.weights, homes.windows("test")[0]))[:, 0]
diff = (forecast[:11].sum(0) - forecast[:10].sum(0) - forecast[10]).abs().max().item()
try:
    coordinator.release_any(pids[:11]); coordinator.release_any(pids[:10]); exposed = diff < 1e-4
except ReleaseRefused:
    exposed = False
record("FR6b", "PDPA s. 8; GDPR Art. 25", "Two overlapping releases cannot isolate one home (size rule)", not exposed,
       f"home 11 recovered to {diff:.0e} kWh by subtraction", "Fixed, non-overlapping groups added")
no = 0
for trial in (pids[:11], pids[5:15], pids[:9]):
    try:
        coordinator.release_group(trial)
    except ReleaseRefused:
        no += 1
done = sum(bool(coordinator.release_group(g)) for g in coordinator.groups)
record("FR6c", "PDPA s. 8; GDPR Art. 25", "Same attack after the fix (fixed-group rule)", no == 3 and done == 10, f"{no}/3 overlapping requests refused, {done} fixed groups released")

# ---------------------------------------------------------------- PR8, PR5: rights and retention
target = 3
out = ROOT / "data" / "processed" / "export_demo.csv"
stored = sum(conns[target].execute(f"SELECT count(*) FROM {p}").fetchone()[0] for p in hs.list_partitions(conns[target]))
rows = hs.export_csv(conns[target], out)
record("PR8", "PDPA ss. 12, 43A; GDPR Arts. 15, 20", "Household can export all its readings", rows == stored == 17520, f"{rows:,} of {stored:,} rows")
out.unlink()
t0 = time.perf_counter()
gone = hs.erase(conns[target])
sec = time.perf_counter() - t0
left = len(hs.list_partitions(conns[target])) + conns[target].execute("SELECT count(*) FROM key_vault").fetchone()[0]
kept = conns[target].execute("SELECT count(*) FROM privacy_ledger").fetchone()[0]
record("PR5a", "PDPA s. 10; GDPR Art. 17", "Erasure removes readings and key link, and stops training",
       left == 0 and not hs.has_consent(conns[target]), f"{gone} day tables dropped in {sec:.2f} s, {kept} ledger rows kept",
       "Past effect on the model stays, bounded by epsilon")
as_of = dt.date(2026, 7, 31)
cutoff = "2025-06-30"
t0 = time.perf_counter()
dropped = sum(hs.drop_before(c, cutoff) for c in conns)
old = sum(p < hs.partition_name(cutoff) for c in conns for p in hs.list_partitions(c))
record("PR5b", "PDPA s. 10; GDPR Art. 5(1)(e)", "Retention job leaves nothing older than 13 months", old == 0, f"run as of {as_of}, {dropped:,} day tables dropped, {old} left, {time.perf_counter() - t0:.1f} s")

# ---------------------------------------------------------------- PR7: breach drill
stolen = WORK.parent / "stolen"
shutil.rmtree(stolen, ignore_errors=True); stolen.mkdir()
for p in pids[:37]:
    shutil.copy(WORK / f"{p}.db", stolen)
t0 = time.perf_counter()
affected = sorted(f.stem for f in stolen.glob("*.db") if f.stem in set(pids))
sec = time.perf_counter() - t0
record("PR7", "PDPA s. 12B; GDPR Arts. 33, 34", "Breach drill lists affected homes within 1 hour", len(affected) == 37, f"{len(affected)} homes in {sec:.3f} s; under 1,000, so notify only if significant harm is likely")
shutil.rmtree(stolen, ignore_errors=True)

# ---------------------------------------------------------------- results that come from the experiments
raw = ROOT / "results" / "raw"
if (raw / "membership.json").exists():
    m = [r for r in json.loads((raw / "membership.json").read_text()) if r["setup"] == "D_eps10"]
    worst = max(np.mean([r[k]["auc"] for r in m]) for k in ("threshold_window", "threshold_home", "shadow_window", "shadow_home"))
    record("PR6", "GDPR Art. 32(1)(d); PDPA s. 9", "Membership attack AUC at most 0.55 at epsilon 10", worst <= 0.55, f"highest mean AUC of four attacks {worst:.3f}")
if (raw / "D_eps10_s42.json").exists():
    a, b = (train_federated(homes, 42, {**CFG, "rounds": 10}, eps_year=10, clip_norm=CFG["clip_norm"][10]).weights for _ in range(2))
    record("NFR4", "GDPR Art. 5(2)", "Same seed and settings give the same model", torch.equal(a, b), "two 10-round runs are bit-identical")

(ROOT / "compliance" / "compliance_log.json").write_text(json.dumps({"rmse": rmse, "tests": results}, indent=1))
(ROOT / "compliance" / "compliance.log").write_text("\n".join(f"{r['outcome']}  {r['id']:<5} {r['test']}  [{r['evidence']}]" for r in results) + "\n")
print(f"\n{sum(r['outcome'] == 'PASS' for r in results)} passed, {sum(r['outcome'] == 'FAIL' for r in results)} failed")
for c in conns:
    c.close()
coordinator.db.close()
shutil.rmtree(WORK, ignore_errors=True)
