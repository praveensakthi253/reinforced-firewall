"""Head-to-head evaluation: static firewall vs RL (frozen) vs RL (online).

All three see the identical traffic stream, which includes the *novel*
attacks (low-and-slow scan, DNS exfiltration) that the agent never saw in
training. That measures both accuracy on known threats and adaptation to new
ones.
"""
from __future__ import annotations

import json
import os
from typing import List

from .agent import DQNAgent
from .harness import run
from .metrics import Scoreboard
from .policies import RLFirewall, StaticFirewall


def _windows(sb: Scoreboard, size: int) -> List[dict]:
    out = []
    for i in range(0, len(sb.series), size):
        chunk = sb.series[i:i + size]
        s = {k: sum(r[k] for r in chunk) for k in ("tp", "fp", "fn", "tn", "novel", "novel_flagged",
                                                     "benign_pkts", "benign_dropped", "mal_pkts", "mal_dropped")}
        p = s["tp"] / max(s["tp"] + s["fp"], 1)
        r = s["tp"] / max(s["tp"] + s["fn"], 1)
        out.append({
            "tick_start": chunk[0]["tick"],
            "f1": round(2 * p * r / max(p + r, 1e-9), 4),
            "fpr": round(s["fp"] / max(s["fp"] + s["tn"], 1), 4),
            "novel_detection": round(s["novel_flagged"] / s["novel"], 4) if s["novel"] else None,
            "mal_dropped_pct": round(100 * s["mal_dropped"] / max(s["mal_pkts"], 1), 2),
            "benign_dropped_pct": round(100 * s["benign_dropped"] / max(s["benign_pkts"], 1), 3),
        })
    return out


def evaluate(model_path: str = "models/dqn.keras", ticks: int = 2000, seed: int = 1000,
             label_noise: float = 0.05, online_epsilon: float = 0.0, window: int = 100,
             out_path: str = "results/eval.json", verbose: bool = True) -> dict:
    policies = [
        StaticFirewall(),
        RLFirewall(DQNAgent.load(model_path), name="rl_frozen"),
        RLFirewall(DQNAgent.load(model_path), name="rl_online", online=True, epsilon=online_epsilon),
    ]
    boards = run(policies, ticks=ticks, seed=seed, include_novel=True, label_noise=label_noise)
    result = {
        "config": {"model": model_path, "ticks": ticks, "seed": seed, "label_noise": label_noise,
                   "online_epsilon": online_epsilon, "window": window},
        "summary": [b.summary() for b in boards],
        "windows": {b.name: _windows(b, window) for b in boards},
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)
    if verbose:
        print(markdown_table(result["summary"]))
    return result


ROWS = [
    ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("fpr", "False-positive rate"),
    ("attack_sources_detected", "Attack sources detected"),
    ("benign_sources_ever_blocked", "Benign sources ever blocked/limited"),
    ("mean_ticks_to_mitigate", "Mean time-to-mitigate (ticks)"),
    ("malicious_pkts_dropped_pct", "Malicious packets dropped %"),
    ("benign_pkts_dropped_pct", "Benign packets dropped % (collateral)"),
    ("decision_latency_us", "Decision latency (µs / flow)"),
    ("decisions_per_sec", "Decisions per second"),
    ("mean_rules", "Mean active rules"),
    ("rule_changes_per_tick", "Rule changes per tick"),
]


def markdown_table(summary: List[dict]) -> str:
    names = [s["policy"] for s in summary]
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, label in ROWS:
        lines.append(f"| {label} | " + " | ".join(str(s[key]) for s in summary) + " |")
    labels = sorted({k for s in summary for k in s["detection_rate_by_label"]})
    lines += ["", "| Detection rate by traffic type | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    for lbl in labels:
        lines.append(f"| {lbl} | " + " | ".join(
            f"{100 * s['detection_rate_by_label'].get(lbl, 0):.1f}%" for s in summary) + " |")
    return "\n".join(lines)
