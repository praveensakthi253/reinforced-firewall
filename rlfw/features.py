"""Turns per-tick FlowStats into fixed-size, normalised observation vectors.

Keeps a small amount of per-source history (EMAs, distinct ports ever seen,
activity over the last N ticks) so the policy can catch slow attacks that look
harmless in any single tick.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Dict, List, Mapping

import numpy as np

from .traffic import FlowStats

FEATURE_NAMES = [
    "log_pkts", "log_bytes", "syn_ratio", "completion_ratio", "fail_ratio",
    "log_uniq_ports", "log_uniq_hosts", "mean_size", "size_cv", "entropy",
    "conn_churn", "port_web", "port_ssh", "port_dns", "port_other",
    "ema_log_pkts", "log_distinct_ports_seen", "activity_ratio", "ema_fail_ratio",
    "log_age", "current_action", "log_peers_same_port", "ema_size_cv",
]
N_FEATURES = len(FEATURE_NAMES)

HISTORY = 20
EMA_ALPHA = 0.3
MAX_PORTS_TRACKED = 4096


@dataclass
class _SrcState:
    first_tick: int
    ema_pkts: float = 0.0
    ema_fail: float = 0.0
    ema_cv: float = 0.0
    seen_ports: set = field(default_factory=set)
    active: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    last_tick: int = -1


class FeatureExtractor:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.tick = 0
        self.state: Dict[str, _SrcState] = {}

    def transform(self, flows: List[FlowStats], current_actions: Mapping[str, int]) -> np.ndarray:
        """Return an (len(flows), N_FEATURES) float32 matrix and advance one tick."""
        out = np.zeros((len(flows), N_FEATURES), dtype=np.float32)
        peers = Counter(f.dport for f in flows)
        for i, f in enumerate(flows):
            st = self.state.get(f.src)
            if st is None:
                st = self.state[f.src] = _SrcState(first_tick=self.tick)
            # Mark inactive ticks since last seen so activity_ratio decays.
            gap = self.tick - st.last_tick - 1 if st.last_tick >= 0 else 0
            for _ in range(min(gap, HISTORY)):
                st.active.append(0)
            st.active.append(1)
            st.last_tick = self.tick

            conns = max(f.conns, 1)
            log_pkts = np.log1p(f.pkts) / 9.0
            fail_ratio = f.failed / conns
            cv = min(f.size_cv, 2.0) / 2.0
            if len(st.seen_ports) < MAX_PORTS_TRACKED:
                st.seen_ports.update(f.ports)
            first = len(st.active) == 1
            a = 1.0 if first else EMA_ALPHA
            st.ema_pkts += a * (log_pkts - st.ema_pkts)
            st.ema_fail += a * (fail_ratio - st.ema_fail)
            st.ema_cv += a * (cv - st.ema_cv)

            out[i] = (
                log_pkts,
                np.log1p(f.bytes) / 16.0,
                f.syn / max(f.pkts, 1),
                f.completed / conns,
                fail_ratio,
                np.log1p(f.uniq_ports) / 6.0,
                np.log1p(f.uniq_hosts) / 4.0,
                min(f.mean_size, 1500) / 1500.0,
                cv,
                f.entropy / 8.0,
                f.conns / max(f.pkts, 1),
                float(f.dport in (80, 443, 8080)),
                float(f.dport == 22),
                float(f.dport == 53),
                float(f.dport not in (80, 443, 8080, 22, 53)),
                st.ema_pkts,
                np.log1p(len(st.seen_ports)) / 8.0,
                sum(st.active) / HISTORY,
                st.ema_fail,
                np.log1p(self.tick - st.first_tick) / 6.0,
                current_actions.get(f.src, 0) / 2.0,
                np.log1p(peers[f.dport]) / 5.0,
                st.ema_cv,
            )
        np.clip(out, 0.0, 2.0, out=out)
        self.tick += 1
        # Forget sources idle for a long time to bound memory.
        if self.tick % 50 == 0:
            cutoff = self.tick - 200
            self.state = {k: v for k, v in self.state.items() if v.last_tick >= cutoff}
        return out
