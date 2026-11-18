"""Offline training loop: DQN agent on FirewallEnv (known attacks only)."""
from __future__ import annotations

import json
import os
import time
from typing import Optional

import numpy as np

from .agent import DQNAgent, DQNConfig, TransitionStitcher
from .env import FirewallEnv
from .features import N_FEATURES


def train(episodes: int = 30, episode_ticks: int = 200, seed: int = 0,
          label_noise: float = 0.05, model_path: str = "models/dqn.keras",
          history_path: Optional[str] = "results/train_history.json",
          verbose: bool = True) -> DQNAgent:
    env = FirewallEnv(episode_ticks=episode_ticks, include_novel=False, label_noise=label_noise)
    agent = DQNAgent(DQNConfig(obs_dim=N_FEATURES), seed=seed)
    history = []
    for ep in range(episodes):
        t0 = time.time()
        obs, info = env.reset(seed=seed + ep)
        stitch = TransitionStitcher(agent)
        ep_ret, losses = 0.0, []
        tp = fp = fn = tn = 0
        while True:
            src = info["src"]
            stitch.before_decision(src, obs)
            a = agent.act(obs)
            obs2, r, term, trunc, info2 = env.step(a)
            stitch.after_decision(src, obs, a, r)
            loss = agent.observe_step()
            if loss is not None:
                losses.append(loss)
            ep_ret += r
            mal, flagged = bool(info2["decided"]["malicious"]), a != 0
            tp += mal and flagged
            fp += (not mal) and flagged
            fn += mal and not flagged
            tn += (not mal) and not flagged
            obs, info = obs2, info2
            if term or trunc:
                stitch.flush()
                break
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        row = {
            "episode": ep + 1,
            "return": round(ep_ret, 2),
            "decisions": tp + fp + fn + tn,
            "mean_loss": round(float(np.mean(losses)), 5) if losses else None,
            "epsilon": round(agent.epsilon, 3),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
            "fpr": round(fp / max(fp + tn, 1), 4),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        if verbose:
            print(f"ep {ep + 1:3d}/{episodes} return={row['return']:9.1f} f1={row['f1']:.3f} "
                  f"fpr={row['fpr']:.3f} eps={row['epsilon']:.2f} loss={row['mean_loss']} "
                  f"({row['seconds']}s)", flush=True)
    agent.save(model_path)
    if history_path:
        os.makedirs(os.path.dirname(history_path) or ".", exist_ok=True)
        with open(history_path, "w") as fh:
            json.dump(history, fh, indent=2)
    return agent
