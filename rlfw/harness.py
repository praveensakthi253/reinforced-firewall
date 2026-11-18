"""Runs several firewall policies side by side on the *same* traffic stream.

Per tick, for each policy:
  1. expire stale rules
  2. enforce current rules on this tick's packets   (packet-level metrics)
  3. decide on every active source (timed)           (decision-level metrics)
  4. feed back rewards / learn if the policy is online
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional

import numpy as np

from .metrics import Scoreboard
from .traffic import KNOWN_ATTACKS, NOVEL_ATTACKS, SimConfig, TrafficSimulator


def step_policies(t: int, flows: list, policies: list, boards: List[Scoreboard],
                  label_noise: float = 0.0, rng: Optional[np.random.Generator] = None,
                  label_fn: Optional[Callable] = None) -> List[dict]:
    """Advance every policy by one tick on `flows`. Returns one metrics row per policy."""
    rows = []
    for p, sb in zip(policies, boards):
        p.engine.expire(t)
        for f in flows:
            sb.record_packets(f, p.engine.enforce(f.src, f.pkts))
        t0 = time.perf_counter_ns()
        p.decide(t, flows)
        ns = time.perf_counter_ns() - t0
        for f in flows:
            sb.record_decision(t, f, p.engine.action_for(f.src))
        n_rew = len(getattr(p, "rewards", []))
        p.learn(t, flows, label_noise=label_noise, rng=rng, label_fn=label_fn)
        new = getattr(p, "rewards", [])[n_rew:]
        events = p.engine.drain_events()
        row = dict(sb.record_tick(t, len(p.engine.rules), len(events), ns, len(flows),
                                  float(np.mean(new)) if new else float("nan")))
        row["_events"] = events
        row["_ns"] = ns
        rows.append(row)
    return rows


def run(policies: list, ticks: int, seed: int = 0, include_novel: bool = True,
        label_noise: float = 0.0,
        on_tick: Optional[Callable[[int, list, list, List[dict]], None]] = None,
        tick_delay: float = 0.0,
        sim_config: Optional[SimConfig] = None) -> List[Scoreboard]:
    cfg = sim_config or SimConfig()
    cfg.attack_kinds = KNOWN_ATTACKS + (NOVEL_ATTACKS if include_novel else ())
    sim = TrafficSimulator(cfg, seed=seed)
    boards = [Scoreboard(p.name) for p in policies]
    fb_rng = np.random.default_rng(seed + 1)
    for t in range(ticks):
        flows = sim.step()
        rows = step_policies(t, flows, policies, boards, label_noise, fb_rng)
        if on_tick:
            on_tick(t, flows, policies, rows)
        if tick_delay:
            time.sleep(tick_delay)
    return boards
