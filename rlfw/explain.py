"""Why did the policy block this IP?

Occlusion attribution: for a decision `a`, the score is Q(s, a) - Q(s, ALLOW).
Each feature is replaced in turn by its value in *normal* traffic (a running
mean of observations the policy allowed); the drop in score is that feature's
contribution. All 23 occluded copies go through the network as one batch, so
an explanation costs one ~20 µs forward pass and is computed only when a rule
is created or changed, not on every decision.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .features import FEATURE_NAMES, N_FEATURES
from .rewards import ALLOW

# feature -> (human label, inverse transform to raw units, format)
_SPEC = {
    "log_pkts": ("packet rate", lambda v: np.expm1(v * 9), "{:,.0f} pkt/s"),
    "log_bytes": ("byte rate", lambda v: np.expm1(v * 16), "{:,.0f} B/s"),
    "syn_ratio": ("SYN ratio", lambda v: v, "{:.0%}"),
    "completion_ratio": ("handshake completion", lambda v: v, "{:.0%}"),
    "fail_ratio": ("failed/reset connections", lambda v: v, "{:.0%}"),
    "log_uniq_ports": ("destination ports / s", lambda v: np.expm1(v * 6), "{:,.0f}"),
    "log_uniq_hosts": ("destination hosts / s", lambda v: np.expm1(v * 4), "{:,.0f}"),
    "mean_size": ("mean packet size", lambda v: v * 1500, "{:,.0f} B"),
    "size_cv": ("packet-size variation", lambda v: v * 2, "{:.2f}"),
    "entropy": ("payload entropy", lambda v: v * 8, "{:.1f} bits/B"),
    "conn_churn": ("new connections per packet", lambda v: v, "{:.0%}"),
    "port_web": ("targets web ports", lambda v: v, "{:.0f}"),
    "port_ssh": ("targets SSH", lambda v: v, "{:.0f}"),
    "port_dns": ("targets DNS", lambda v: v, "{:.0f}"),
    "port_other": ("targets unusual ports", lambda v: v, "{:.0f}"),
    "ema_log_pkts": ("sustained packet rate", lambda v: np.expm1(v * 9), "{:,.0f} pkt/s"),
    "log_distinct_ports_seen": ("distinct ports probed (total)", lambda v: np.expm1(v * 8), "{:,.0f}"),
    "activity_ratio": ("persistence (last 20 s)", lambda v: v, "{:.0%}"),
    "ema_fail_ratio": ("sustained failure rate", lambda v: v, "{:.0%}"),
    "log_age": ("time active", lambda v: np.expm1(v * 6), "{:,.0f} s"),
    "current_action": ("existing rule", lambda v: v * 2, "{:.0f}"),
    "log_peers_same_port": ("peers hitting same port", lambda v: np.expm1(v * 5), "{:,.0f}"),
    "ema_size_cv": ("sustained size variation", lambda v: v * 2, "{:.2f}"),
}
_SKIP = {"current_action", "log_age"}  # bookkeeping features: true, but not a useful "why"

CATEGORIES = {
    "reconnaissance": {"log_uniq_ports", "log_distinct_ports_seen", "port_other"},
    "volumetric flood": {"log_pkts", "log_bytes", "ema_log_pkts", "syn_ratio"},
    "credential attack": {"fail_ratio", "ema_fail_ratio", "port_ssh"},
    "data exfiltration": {"port_dns", "entropy", "mean_size"},
    "bot / L7 flood": {"size_cv", "ema_size_cv", "conn_churn", "log_peers_same_port", "activity_ratio"},
}


class Explainer:
    def __init__(self, agent, alpha: float = 0.01):
        self.agent = agent
        self.alpha = alpha
        self.baseline: Optional[np.ndarray] = None

    def update_baseline(self, obs: np.ndarray, actions: np.ndarray) -> None:
        """Running mean of what 'normal' (allowed) traffic looks like."""
        allowed = obs[actions == ALLOW]
        if len(allowed) == 0:
            return
        m = allowed.mean(axis=0)
        self.baseline = m if self.baseline is None else self.baseline + self.alpha * (m - self.baseline)

    def explain(self, x: np.ndarray, action: int, top_k: int = 3) -> dict:
        if action == ALLOW or self.baseline is None:
            return {"factors": [], "category": None}
        occluded = np.repeat(x[None, :], N_FEATURES, axis=0)
        idx = np.arange(N_FEATURES)
        occluded[idx, idx] = self.baseline
        q = self.agent.q_values(np.vstack([x[None, :], occluded]))
        score = q[:, action] - q[:, ALLOW]
        contrib = score[0] - score[1:]
        order = [i for i in np.argsort(-contrib)
                 if FEATURE_NAMES[i] not in _SKIP and contrib[i] > 0
                 and abs(x[i] - self.baseline[i]) > 0.05  # ignore 'differences' that aren't
                 and not (FEATURE_NAMES[i].startswith("port_") and x[i] < 0.5)]  # absence isn't a reason
        # instantaneous and sustained versions of a signal count once
        twins = {"ema_log_pkts": "log_pkts", "ema_fail_ratio": "fail_ratio", "ema_size_cv": "size_cv",
                 "log_bytes": "log_pkts"}
        picked, groups = [], set()
        for i in order:
            g = twins.get(FEATURE_NAMES[i], FEATURE_NAMES[i])
            if g not in groups:
                groups.add(g)
                picked.append(i)
        factors = []
        for i in picked[:top_k]:
            name = FEATURE_NAMES[i]
            label, inv, fmt = _SPEC[name]
            factors.append({
                "feature": name,
                "label": label,
                "value": "yes" if name.startswith("port_") else fmt.format(float(inv(x[i]))),
                "normal": (f"{self.baseline[i]:.0%} of sources" if name.startswith("port_")
                           else fmt.format(float(inv(self.baseline[i])))),
                "direction": "high" if x[i] > self.baseline[i] else "low",
                "weight": round(float(contrib[i]), 3),
            })
        return {"factors": factors,
                "category": tag_pattern(x) or categorize([f["feature"] for f in factors])}


def tag_pattern(x: np.ndarray) -> Optional[str]:
    """Analyst-facing pattern tag from the traffic shape itself.

    This does not drive the decision (the RL policy does); it labels what the
    blocked traffic looks like so an analyst can triage it quickly.
    """
    f = {n: x[i] for i, n in enumerate(FEATURE_NAMES)}
    ports_now = np.expm1(f["log_uniq_ports"] * 6)
    ports_total = np.expm1(f["log_distinct_ports_seen"] * 8)
    pps = np.expm1(f["log_pkts"] * 9)
    if ports_now >= 10 or ports_total >= 50:
        return "reconnaissance"
    if f["port_ssh"] and f["ema_fail_ratio"] > 0.3:
        return "credential attack"
    if f["port_dns"] and (f["mean_size"] * 1500 > 150 or f["entropy"] * 8 > 5):
        return "data exfiltration"
    if pps >= 500 or (f["syn_ratio"] > 0.8 and f["completion_ratio"] < 0.2):
        return "volumetric flood"
    if f["port_web"] and f["size_cv"] * 2 < 0.15:
        return "bot / L7 flood"
    return None


def categorize(features: List[str]) -> Optional[str]:
    """Map the top contributing features to a coarse attack pattern."""
    if not features:
        return None
    best, best_score = None, 0.0
    for cat, feats in CATEGORIES.items():
        # earlier (stronger) factors weigh more
        score = sum(1.0 / (rank + 1) for rank, f in enumerate(features) if f in feats)
        if score > best_score:
            best, best_score = cat, score
    return best or "anomalous behaviour"


def summarize(expl: dict) -> str:
    parts = [f"{f['label']} {f['value']} (normal {f['normal']})" for f in expl.get("factors", [])]
    return "; ".join(parts)
