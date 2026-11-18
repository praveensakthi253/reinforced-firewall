"""SQLite telemetry + command channel shared by the engine and the dashboard.

The engine writes metrics, rules and events; the dashboard reads them and
writes analyst/demo commands into `commands`, which the engine polls every
tick. WAL mode lets both sides work concurrently.
"""
from __future__ import annotations

import json
import sqlite3
import time
from typing import Iterable, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS ticks (
  policy TEXT, tick INTEGER, ts REAL,
  benign_pkts INTEGER, benign_dropped INTEGER, mal_pkts INTEGER, mal_dropped INTEGER,
  tp INTEGER, fp INTEGER, fn INTEGER, tn INTEGER, novel INTEGER, novel_flagged INTEGER,
  rules INTEGER, events INTEGER, reward REAL, epsilon REAL, loss REAL, grad_steps INTEGER,
  sources INTEGER, latency_us REAL, buffer INTEGER, online INTEGER,
  PRIMARY KEY (policy, tick)
);
CREATE TABLE IF NOT EXISTS rule_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, policy TEXT, tick INTEGER, ts REAL, kind TEXT,
  rule_id INTEGER, src TEXT, action TEXT, reason TEXT, confidence REAL, commands TEXT,
  category TEXT, explanation TEXT, factors TEXT
);
CREATE TABLE IF NOT EXISTS active_rules (
  policy TEXT, rule_id INTEGER, src TEXT, action TEXT, created INTEGER, expires INTEGER,
  reason TEXT, confidence REAL, hits INTEGER, category TEXT, explanation TEXT, factors TEXT
);
CREATE TABLE IF NOT EXISTS sources (
  src TEXT PRIMARY KEY, pkts INTEGER, bytes INTEGER, dport INTEGER, ports INTEGER,
  q_allow REAL, q_rate REAL, q_block REAL, rl_action TEXT, static_action TEXT, label TEXT
);
CREATE TABLE IF NOT EXISTS campaigns (
  id INTEGER PRIMARY KEY, kind TEXT, injected INTEGER, start INTEGER, end INTEGER, n INTEGER,
  first_seen INTEGER, rl_first_block INTEGER, static_first_block INTEGER,
  rl_blocked INTEGER, static_blocked INTEGER
);
CREATE TABLE IF NOT EXISTS commands (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, kind TEXT, arg TEXT,
  status TEXT DEFAULT 'pending', result TEXT
);
CREATE TABLE IF NOT EXISTS allowlist (entry TEXT PRIMARY KEY, ts REAL, note TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""
TABLES = ("ticks", "rule_events", "active_rules", "sources", "campaigns", "commands", "allowlist", "meta")


def connect(path: str) -> sqlite3.Connection:
    c = sqlite3.connect(path, check_same_thread=False, timeout=5)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA busy_timeout=5000")
    return c


def send_command(path: str, command: str, **arg) -> None:
    """Used by the dashboard (or any client) to queue a command for the engine."""
    with connect(path) as c:
        c.executescript(SCHEMA)
        c.execute("INSERT INTO commands (ts, kind, arg) VALUES (?,?,?)", (time.time(), command, json.dumps(arg)))


def read_meta(path: str) -> dict:
    try:
        with connect(path) as c:
            return {k: json.loads(v) for k, v in c.execute("SELECT key, value FROM meta")}
    except sqlite3.Error:
        return {}


class Telemetry:
    def __init__(self, path: str, reset: bool = True):
        self.conn = connect(path)
        if reset:
            for t in TABLES:
                self.conn.execute(f"DROP TABLE IF EXISTS {t}")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ---------------------------------------------------------------- meta
    def set_meta(self, **kv) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)",
                              [(k, json.dumps(v)) for k, v in kv.items()])

    # ------------------------------------------------------------ commands
    def pending_commands(self) -> List[tuple]:
        return self.conn.execute(
            "SELECT id, kind, arg FROM commands WHERE status='pending' ORDER BY id").fetchall()

    def finish_command(self, cid: int, ok: bool, result: str) -> None:
        self.conn.execute("UPDATE commands SET status=?, result=? WHERE id=?",
                          ("done" if ok else "error", result, cid))

    def set_allowlist(self, entries: dict) -> None:
        self.conn.execute("DELETE FROM allowlist")
        self.conn.executemany("INSERT INTO allowlist VALUES (?,?,?)",
                              [(e, time.time(), note) for e, note in entries.items()])

    # -------------------------------------------------------------- writes
    def write_tick(self, policy, row: dict, rules: Iterable, events: Iterable,
                   epsilon: Optional[float] = None, loss: Optional[float] = None,
                   grad_steps: Optional[int] = None, sources: int = 0, latency_us: float = 0.0,
                   buffer: Optional[int] = None, online: Optional[bool] = None) -> None:
        now = time.time()
        c = self.conn
        c.execute(
            "INSERT OR REPLACE INTO ticks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (policy, row["tick"], now, row["benign_pkts"], row["benign_dropped"], row["mal_pkts"],
             row["mal_dropped"], row["tp"], row["fp"], row["fn"], row["tn"], row["novel"],
             row["novel_flagged"], row["rules"], row["events"], _num(row.get("reward")),
             epsilon, _num(loss), grad_steps, sources, latency_us, buffer,
             None if online is None else int(online)),
        )
        c.executemany(
            "INSERT INTO rule_events (policy,tick,ts,kind,rule_id,src,action,reason,confidence,commands,"
            "category,explanation,factors) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(policy, e.tick, now, e.kind, e.rule.id, e.rule.src, e.rule.action_name, e.rule.reason,
              e.rule.confidence, "\n".join(" ".join(cmd) for cmd in e.commands),
              e.rule.category, e.rule.explanation, json.dumps(e.rule.factors)) for e in events],
        )
        c.execute("DELETE FROM active_rules WHERE policy = ?", (policy,))
        c.executemany(
            "INSERT INTO active_rules VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(policy, r.id, r.src, r.action_name, r.created, r.expires, r.reason, r.confidence, r.hits,
              r.category, r.explanation, json.dumps(r.factors)) for r in rules],
        )

    def write_sources(self, rows: List[tuple]) -> None:
        self.conn.execute("DELETE FROM sources")
        self.conn.executemany("INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)

    def write_campaigns(self, rows: List[tuple]) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO campaigns VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)

    def prune(self, tick: int, keep_ticks: int = 5000, keep_events: int = 5000) -> None:
        self.conn.execute("DELETE FROM ticks WHERE tick < ?", (tick - keep_ticks,))
        self.conn.execute("DELETE FROM rule_events WHERE id <= (SELECT MAX(id) FROM rule_events) - ?",
                          (keep_events,))
        self.conn.execute("DELETE FROM commands WHERE status != 'pending' AND ts < ?", (time.time() - 3600,))

    def commit(self) -> None:
        self.conn.commit()


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if x != x else x  # NaN -> NULL
