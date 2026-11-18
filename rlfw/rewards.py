"""Reward shaping shared by training, evaluation and online learning."""
from __future__ import annotations

from dataclasses import dataclass

from .traffic import SEVERITY, FlowStats

ALLOW, RATE_LIMIT, BLOCK = 0, 1, 2
ACTION_NAMES = {ALLOW: "ALLOW", RATE_LIMIT: "RATE_LIMIT", BLOCK: "BLOCK"}


@dataclass
class RewardConfig:
    benign_allow: float = 0.1
    benign_rate_limit: float = -0.6
    benign_block: float = -1.5     # availability matters: false positives hurt most
    mal_allow: float = -1.0
    mal_rate_limit: float = 0.4
    mal_block: float = 1.0
    churn_penalty: float = 0.05    # discourages rule flapping


def reward(flow: FlowStats, action: int, prev_action: int, malicious: bool,
           cfg: RewardConfig = RewardConfig()) -> float:
    """Reward for taking `action` on `flow`'s source.

    `malicious` is passed explicitly (instead of read from the flow) so the
    caller can inject feedback noise; in production this signal would come
    from IDS alerts, honeypot hits, analyst triage or service-health SLOs.
    """
    if malicious:
        sev = SEVERITY.get(flow.label, 1.0)
        r = {ALLOW: cfg.mal_allow, RATE_LIMIT: cfg.mal_rate_limit, BLOCK: cfg.mal_block}[action] * sev
    else:
        r = {ALLOW: cfg.benign_allow, RATE_LIMIT: cfg.benign_rate_limit, BLOCK: cfg.benign_block}[action]
    if action != prev_action:
        r -= cfg.churn_penalty
    return float(r)
