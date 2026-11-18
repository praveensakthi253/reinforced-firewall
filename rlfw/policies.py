"""Firewall policies that drive a RuleEngine: static baseline and RL agent."""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .agent import DQNAgent, TransitionStitcher
from .features import FEATURE_NAMES, FeatureExtractor
from .rewards import ACTION_NAMES, ALLOW, BLOCK, RATE_LIMIT, RewardConfig, reward
from .rules import RuleEngine
from .traffic import FlowStats


class StaticFirewall:
    """A conventional, hand-tuned rule set (iptables + fail2ban style).

    Thresholds are what an admin would plausibly configure for the *known*
    attacks. Bans are sticky for `ban_ttl` ticks, like fail2ban's bantime.
    """

    name = "static"
    BLOCKED_PORTS = {23, 135, 139, 445, 3389}

    def __init__(self, engine: Optional[RuleEngine] = None, ban_ttl: int = 60,
                 flood_pps: int = 1000, rate_pps: int = 250, scan_ports: int = 20,
                 ssh_fail: int = 5):
        self.engine = engine or RuleEngine(ttl=ban_ttl, origin="static")
        self.ban_ttl = ban_ttl
        self.flood_pps, self.rate_pps = flood_pps, rate_pps
        self.scan_ports, self.ssh_fail = scan_ports, ssh_fail

    def classify(self, f: FlowStats):
        if f.dport in self.BLOCKED_PORTS:
            return BLOCK, f"blocked port {f.dport}"
        if f.pkts >= self.flood_pps:
            return BLOCK, f"flood {f.pkts} pps >= {self.flood_pps}"
        if f.syn / max(f.pkts, 1) > 0.8 and f.uniq_ports >= self.scan_ports:
            return BLOCK, f"scan {f.uniq_ports} ports"
        if f.dport == 22 and f.failed >= self.ssh_fail:
            return BLOCK, f"ssh auth failures {f.failed}"
        if f.pkts >= self.rate_pps:
            return RATE_LIMIT, f"rate {f.pkts} pps >= {self.rate_pps}"
        return ALLOW, ""

    def decide(self, tick: int, flows: List[FlowStats]) -> None:
        for f in flows:
            a, why = self.classify(f)
            if a != ALLOW:
                cur = self.engine.action_for(f.src)
                if cur != BLOCK or a == BLOCK:  # never downgrade an active ban
                    self.engine.decide(f.src, a, tick, reason=why, confidence=1.0,
                                       ttl=self.ban_ttl, remove_on_allow=False)

    def learn(self, tick, flows, label_noise=0.0, rng=None) -> None:  # static: nothing to learn
        pass


class RLFirewall:
    """DQN policy. With online=True it keeps learning from feedback while deployed."""

    def __init__(self, agent: DQNAgent, name: str = "rl", engine: Optional[RuleEngine] = None,
                 online: bool = False, epsilon: float = 0.0, counterfactual: bool = True,
                 reward_cfg: Optional[RewardConfig] = None):
        self.agent = agent
        self.name = name
        self.engine = engine or RuleEngine(ttl=30, origin=name)
        self.online = online
        self.epsilon = epsilon
        self.counterfactual = counterfactual
        self.fx = FeatureExtractor()
        self.stitcher = TransitionStitcher(agent, FEATURE_NAMES.index("current_action"))
        self.reward_cfg = reward_cfg or RewardConfig()
        self.rewards: List[float] = []
        self._last = None

    def decide(self, tick: int, flows: List[FlowStats]) -> None:
        prev = self.engine.actions()
        obs = self.fx.transform(flows, prev)
        q = self.agent.q_values(obs) if len(flows) else np.zeros((0, 3))
        acts = np.argmax(q, axis=1)
        if self.epsilon > 0 and len(flows):
            explore = self.agent.rng.random(len(flows)) < self.epsilon
            acts[explore] = self.agent.rng.integers(0, 3, size=int(explore.sum()))
        for f, a, qrow in zip(flows, acts, q):
            srt = np.sort(qrow)
            margin = float(srt[-1] - srt[-2])
            self.engine.decide(f.src, int(a), tick,
                               reason=f"Q={qrow[int(a)]:.2f} ({ACTION_NAMES[int(a)]})",
                               confidence=margin)
        self._last = (obs, acts, prev)

    def learn(self, tick: int, flows: List[FlowStats], label_noise: float = 0.0,
              rng: Optional[np.random.Generator] = None) -> None:
        """Turn feedback on the last decisions into rewards (and gradient steps if online)."""
        if self._last is None:
            return
        obs, acts, prev = self._last
        rng = rng or self.agent.rng
        for i, f in enumerate(flows):
            mal = bool(f.malicious)
            if label_noise and rng.random() < label_noise:
                mal = not mal
            a, p = int(acts[i]), prev.get(f.src, ALLOW)
            r = reward(f, a, p, mal, self.reward_cfg)
            self.rewards.append(r)
            if self.online:
                cf = None
                if self.counterfactual:
                    cf = {a2: reward(f, a2, p, mal, self.reward_cfg) for a2 in (0, 1, 2) if a2 != a}
                self.stitcher.before_decision(f.src, obs[i])
                self.stitcher.after_decision(f.src, obs[i], a, r, cf)
                self.agent.observe_step()
        self._last = None
