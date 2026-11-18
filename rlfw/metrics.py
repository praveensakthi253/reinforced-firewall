"""Detection-accuracy and efficiency bookkeeping for one policy."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from .rewards import ALLOW
from .traffic import NOVEL_ATTACKS


def _safe(a: float, b: float) -> float:
    return a / b if b else 0.0


class Scoreboard:
    def __init__(self, name: str):
        self.name = name
        self.tp = self.fp = self.tn = self.fn = 0
        self.label_total: Dict[str, int] = defaultdict(int)
        self.label_flagged: Dict[str, int] = defaultdict(int)
        self.pk = {"benign": 0, "benign_dropped": 0, "mal": 0, "mal_dropped": 0}
        self.first_seen: Dict[str, int] = {}
        self.first_flag: Dict[str, int] = {}
        self.src_label: Dict[str, str] = {}
        self.src_mal: Dict[str, bool] = {}
        self.decision_ns = 0
        self.decisions = 0
        self.rule_counts: List[int] = []
        self.rule_events = 0
        self.series: List[dict] = []
        self._win = defaultdict(int)

    def record_packets(self, f, dropped: int) -> None:
        key = "mal" if f.malicious else "benign"
        self.pk[key] += f.pkts
        self.pk[key + "_dropped"] += dropped
        self._win[key + "_pkts"] += f.pkts
        self._win[key + "_dropped"] += dropped

    def record_decision(self, tick: int, f, action: int) -> None:
        flagged = action != ALLOW
        mal = bool(f.malicious)
        self.tp += flagged and mal
        self.fp += flagged and not mal
        self.fn += (not flagged) and mal
        self.tn += (not flagged) and not mal
        self.label_total[f.label] += 1
        self.label_flagged[f.label] += flagged
        self.first_seen.setdefault(f.src, tick)
        self.src_label[f.src] = f.label
        self.src_mal[f.src] = mal
        if flagged:
            self.first_flag.setdefault(f.src, tick)
        self._win["tp"] += flagged and mal
        self._win["fp"] += flagged and not mal
        self._win["fn"] += (not flagged) and mal
        self._win["tn"] += (not flagged) and not mal
        if f.label in NOVEL_ATTACKS:
            self._win["novel"] += 1
            self._win["novel_flagged"] += flagged

    def record_tick(self, tick: int, n_rules: int, n_events: int, ns: int, n_decisions: int,
                    mean_reward: float = float("nan")) -> dict:
        self.decision_ns += ns
        self.decisions += n_decisions
        self.rule_counts.append(n_rules)
        self.rule_events += n_events
        w = self._win
        row = {
            "tick": tick,
            "benign_pkts": w["benign_pkts"], "benign_dropped": w["benign_dropped"],
            "mal_pkts": w["mal_pkts"], "mal_dropped": w["mal_dropped"],
            "tp": w["tp"], "fp": w["fp"], "fn": w["fn"], "tn": w["tn"],
            "novel": w["novel"], "novel_flagged": w["novel_flagged"],
            "rules": n_rules, "events": n_events, "reward": mean_reward,
        }
        self.series.append(row)
        self._win = defaultdict(int)
        return row

    def summary(self) -> dict:
        p = _safe(self.tp, self.tp + self.fp)
        r = _safe(self.tp, self.tp + self.fn)
        mal_srcs = [s for s, m in self.src_mal.items() if m]
        ben_srcs = [s for s, m in self.src_mal.items() if not m]
        detected = [s for s in mal_srcs if s in self.first_flag]
        ttm = [self.first_flag[s] - self.first_seen[s] for s in detected]
        per_label = {
            lbl: round(_safe(self.label_flagged[lbl], n), 4)
            for lbl, n in sorted(self.label_total.items())
        }
        return {
            "policy": self.name,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(_safe(2 * p * r, p + r), 4),
            "fpr": round(_safe(self.fp, self.fp + self.tn), 4),
            "accuracy": round(_safe(self.tp + self.tn, self.tp + self.tn + self.fp + self.fn), 4),
            "attack_sources_detected": f"{len(detected)}/{len(mal_srcs)}",
            "benign_sources_ever_blocked": f"{sum(s in self.first_flag for s in ben_srcs)}/{len(ben_srcs)}",
            "mean_ticks_to_mitigate": round(sum(ttm) / len(ttm), 2) if ttm else None,
            "malicious_pkts_dropped_pct": round(100 * _safe(self.pk["mal_dropped"], self.pk["mal"]), 2),
            "benign_pkts_dropped_pct": round(100 * _safe(self.pk["benign_dropped"], self.pk["benign"]), 3),
            "decision_latency_us": round(_safe(self.decision_ns, self.decisions) / 1000, 2),
            "decisions_per_sec": round(_safe(self.decisions, self.decision_ns / 1e9)),
            "mean_rules": round(_safe(sum(self.rule_counts), len(self.rule_counts)), 1),
            "peak_rules": max(self.rule_counts, default=0),
            "rule_changes_per_tick": round(_safe(self.rule_events, len(self.rule_counts)), 2),
            "detection_rate_by_label": per_label,
        }
