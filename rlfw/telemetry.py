"""SQLite telemetry sink read by the Streamlit dashboard (WAL mode, so the
dashboard can read while the firewall writes)."""
from __future__ import annotations

import json
import sqlite3
import time
from typing import Iterable, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS ticks (
  policy TEXT, tick INTEGER, ts REAL,
  benign_pkts INTEGER, benign_dropped INTEGER, mal_pkts INTEGER, mal_dropped INTEGER,
  tp INTEGER, fp INTEGER, fn INTEGER, tn INTEGER, novel INTEGER, novel_flagged INTEGER,
  rules INTEGER, events INTEGER, reward REAL, epsilon REAL, loss REAL, grad_steps INTEGER,
  PRIMARY KEY (policy, tick)
);
CREATE TABLE IF NOT EXISTS rule_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, policy TEXT, tick INTEGER, ts REAL, kind TEXT,
  rule_id INTEGER, src TEXT, action TEXT, reason TEXT, confidence REAL, commands TEXT
);
CREATE TABLE IF NOT EXISTS active_rules (
  policy TEXT, rule_id INTEGER, src TEXT, action TEXT, created INTEGER, expires INTEGER,
  reason TEXT, confidence REAL, hits INTEGER
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class Telemetry:
    def __init__(self, path: str, reset: bool = True):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        if reset:
            for t in ("ticks", "rule_events", "active_rules", "meta"):
                self.conn.execute(f"DROP TABLE IF EXISTS {t}")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def set_meta(self, **kv) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)",
                              [(k, json.dumps(v)) for k, v in kv.items()])
        self.conn.commit()

    def write_tick(self, policy, row: dict, rules: Iterable, events: Iterable,
                   epsilon: Optional[float] = None, loss: Optional[float] = None,
                   grad_steps: Optional[int] = None) -> None:
        now = time.time()
        c = self.conn
        c.execute(
            "INSERT OR REPLACE INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (policy, row["tick"], now, row["benign_pkts"], row["benign_dropped"], row["mal_pkts"],
             row["mal_dropped"], row["tp"], row["fp"], row["fn"], row["tn"], row["novel"],
             row["novel_flagged"], row["rules"], row["events"], _num(row.get("reward")),
             epsilon, _num(loss), grad_steps),
        )
        c.executemany(
            "INSERT INTO rule_events (policy,tick,ts,kind,rule_id,src,action,reason,confidence,commands)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(policy, e.tick, now, e.kind, e.rule.id, e.rule.src, e.rule.action_name, e.rule.reason,
              e.rule.confidence, "\n".join(" ".join(cmd) for cmd in e.commands)) for e in events],
        )
        c.execute("DELETE FROM active_rules WHERE policy = ?", (policy,))
        c.executemany(
            "INSERT INTO active_rules VALUES (?,?,?,?,?,?,?,?,?)",
            [(policy, r.id, r.src, r.action_name, r.created, r.expires, r.reason, r.confidence, r.hits)
             for r in rules],
        )

    def commit(self) -> None:
        self.conn.commit()


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if x != x else x  # NaN -> NULL
