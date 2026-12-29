"""Coordinator: model registry, append-only hash-chained audit log, budget summary and release rule."""
import hashlib
import json

import numpy as np
import sqlcipher3

from home_store import now

MIN_GROUP = 10
SCHEMA = """
CREATE TABLE IF NOT EXISTS model_round (round_no INTEGER PRIMARY KEY, weights_sha256 TEXT, homes_joined INTEGER, released_at TEXT);
CREATE TABLE IF NOT EXISTS budget_summary (household_pid TEXT PRIMARY KEY, eps_outsider REAL, eps_coordinator REAL);
CREATE TABLE IF NOT EXISTS audit_log (seq INTEGER PRIMARY KEY, at TEXT, kind TEXT, body TEXT, prev_hash TEXT, hash TEXT);
CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON audit_log BEGIN SELECT RAISE(ABORT, 'audit_log is append only'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON audit_log BEGIN SELECT RAISE(ABORT, 'audit_log is append only'); END;
"""


class ReleaseRefused(Exception):
    pass


class Coordinator:
    def __init__(self, path, home_pids: list):
        self.db = sqlcipher3.connect(str(path))
        self.db.executescript(SCHEMA)
        # Release groups are fixed once and never overlap, so two releases cannot be subtracted.
        n = max(1, len(home_pids) // MIN_GROUP)
        self.groups = [list(g) for g in np.array_split(home_pids, n)]

    @staticmethod
    def _hash(at, kind, body, prev):
        return hashlib.sha256("|".join((at, kind, body, prev)).encode()).hexdigest()

    def log(self, kind: str, body: dict) -> None:
        last = self.db.execute("SELECT seq, hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone() or (0, "0" * 64)
        at, text = now(), json.dumps(body, sort_keys=True)
        self.db.execute("INSERT INTO audit_log VALUES (?,?,?,?,?,?)",
                        (last[0] + 1, at, kind, text, last[1], self._hash(at, kind, text, last[1])))
        self.db.commit()

    def verify_log(self) -> bool:
        prev = "0" * 64
        for _, at, kind, body, p, h in self.db.execute("SELECT * FROM audit_log ORDER BY seq"):
            if p != prev or h != self._hash(at, kind, body, prev):
                return False
            prev = h
        return True

    def record_round(self, round_no: int, weights, joined: int) -> None:
        digest = hashlib.sha256(weights.numpy().tobytes()).hexdigest()
        self.db.execute("INSERT OR REPLACE INTO model_round VALUES (?,?,?,?)", (round_no, digest, joined, now()))
        self.log("round", {"round": round_no, "homes_joined": joined, "weights_sha256": digest})

    def release_any(self, pids: list) -> list:
        """First version of the release rule (size check only). Kept because a test shows how it fails."""
        distinct = sorted(set(pids))
        if len(distinct) < MIN_GROUP:
            self.log("release_refused", {"homes": len(distinct)})
            raise ReleaseRefused(f"{len(distinct)} homes, at least {MIN_GROUP} needed")
        self.log("release", {"homes": len(distinct)})
        return distinct

    def release_group(self, pids: list) -> list:
        """Rule in use: only a complete fixed group may be released."""
        if sorted(set(pids)) not in [sorted(g) for g in self.groups]:
            self.log("release_refused", {"homes": len(set(pids)), "reason": "not a fixed group"})
            raise ReleaseRefused("not a fixed group")
        return self.release_any(pids)
