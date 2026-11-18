"""Gymnasium environment (the maintained successor of OpenAI Gym).

One environment step = one firewall decision for one active source IP.
Each tick of simulated traffic yields a batch of sources; the env walks
through them one by one, then advances the simulator.

Observation : N_FEATURES float32 vector (see features.FEATURE_NAMES)
Action      : Discrete(3) -> ALLOW, RATE_LIMIT, BLOCK
Reward      : rewards.reward(), optionally with label noise to emulate
              imperfect real-world feedback.

`info["src"]` names the source the returned observation belongs to, which
lets a trainer stitch together per-source transitions (s_t -> s_t+1 for the
same IP) instead of treating consecutive, unrelated IPs as a trajectory.
"""
from __future__ import annotations

from typing import Dict, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .features import N_FEATURES, FeatureExtractor
from .rewards import ALLOW, RewardConfig, reward
from .traffic import KNOWN_ATTACKS, NOVEL_ATTACKS, SimConfig, TrafficSimulator


class FirewallEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        episode_ticks: int = 200,
        include_novel: bool = False,
        label_noise: float = 0.0,
        sim_config: Optional[SimConfig] = None,
        reward_config: Optional[RewardConfig] = None,
    ):
        super().__init__()
        cfg = sim_config or SimConfig()
        cfg.attack_kinds = KNOWN_ATTACKS + (NOVEL_ATTACKS if include_novel else ())
        self.sim = TrafficSimulator(cfg)
        self.fx = FeatureExtractor()
        self.episode_ticks = episode_ticks
        self.label_noise = label_noise
        self.reward_cfg = reward_config or RewardConfig()
        self.observation_space = spaces.Box(0.0, 2.0, shape=(N_FEATURES,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        self.actions: Dict[str, int] = {}

    # ------------------------------------------------------------------ gym
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        sim_seed = int(self.np_random.integers(0, 2**31 - 1))
        self.sim.reset(sim_seed)
        self.fx.reset()
        self.actions = {}
        self.tick = 0
        self._load_tick()
        return self.obs[self.i].copy(), self._info()

    def step(self, action):
        action = int(action)
        flow = self.flows[self.i]
        prev = self.actions.get(flow.src, ALLOW)
        mal = bool(flow.malicious)
        if self.label_noise and self.np_random.random() < self.label_noise:
            mal = not mal
        r = reward(flow, action, prev, mal, self.reward_cfg)
        if action == ALLOW:
            self.actions.pop(flow.src, None)
        else:
            self.actions[flow.src] = action
        decided = {"src": flow.src, "label": flow.label, "malicious": flow.malicious, "action": action}

        self.i += 1
        terminated = False
        if self.i >= len(self.flows):
            self.tick += 1
            if self.tick >= self.episode_ticks:
                terminated = True
            else:
                self._load_tick()
        if terminated:
            obs = np.zeros(N_FEATURES, dtype=np.float32)
            info = {"src": None, "decided": decided, "tick": self.tick}
        else:
            obs = self.obs[self.i].copy()
            info = self._info()
            info["decided"] = decided
        return obs, r, terminated, False, info

    # ------------------------------------------------------------- helpers
    def _load_tick(self) -> None:
        flows = self.sim.step()
        while not flows:  # extremely unlikely, but never hand back an empty tick
            flows = self.sim.step()
        self.flows = flows
        self.obs = self.fx.transform(flows, self.actions)
        self.i = 0

    def _info(self) -> dict:
        f = self.flows[self.i]
        return {"src": f.src, "label": f.label, "malicious": f.malicious, "tick": self.tick}
