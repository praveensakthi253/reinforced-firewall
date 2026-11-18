"""Static PNG charts for the README (training curve, comparison, adaptation)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"static": "#8a8f98", "rl_frozen": "#3b82c4", "rl_online": "#d9822b"}
LABELS = {"static": "Static rules", "rl_frozen": "RL (frozen)", "rl_online": "RL (online)"}


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def make_report(eval_path="results/eval.json", history_path="results/train_history.json",
                out_dir="docs") -> list:
    os.makedirs(out_dir, exist_ok=True)
    written = []

    if os.path.exists(history_path):
        hist = json.load(open(history_path))
        ep = [h["episode"] for h in hist]
        fig, ax1 = plt.subplots(figsize=(8, 3.6))
        ax1.plot(ep, [h["f1"] for h in hist], color="#3b82c4", lw=2, label="F1")
        ax1.plot(ep, [h["fpr"] for h in hist], color="#c43b3b", lw=2, label="False-positive rate")
        ax1.plot(ep, [h["epsilon"] for h in hist], color="#8a8f98", lw=1.5, ls="--", label="ε (exploration)")
        ax1.set_xlabel("training episode")
        ax1.set_ylim(0, 1.05)
        ax1.legend(frameon=False, loc="center right")
        _style(ax1, "DQN training on known attacks")
        fig.tight_layout()
        p = os.path.join(out_dir, "training_curve.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

    if os.path.exists(eval_path):
        ev = json.load(open(eval_path))
        summ = {s["policy"]: s for s in ev["summary"]}
        names = list(summ)

        # headline metrics
        metrics = [("recall", "Recall"), ("precision", "Precision"), ("f1", "F1"), ("fpr", "FPR")]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        w = 0.8 / len(names)
        for i, n in enumerate(names):
            vals = [summ[n][k] for k, _ in metrics]
            xs = [j + i * w for j in range(len(metrics))]
            ax.bar(xs, vals, w, color=COLORS.get(n), label=LABELS.get(n, n))
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks([j + w * (len(names) - 1) / 2 for j in range(len(metrics))])
        ax.set_xticklabels([m for _, m in metrics])
        ax.set_ylim(0, 1.15)
        ax.legend(frameon=False, ncol=3, loc="upper center")
        _style(ax, "Detection accuracy (incl. never-seen attacks)")
        fig.tight_layout()
        p = os.path.join(out_dir, "comparison.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

        # per attack type
        attacks = ["port_scan", "syn_flood", "ssh_bruteforce", "http_flood",
                   "low_and_slow_scan", "dns_exfiltration"]
        fig, ax = plt.subplots(figsize=(9, 3.8))
        for i, n in enumerate(names):
            vals = [summ[n]["detection_rate_by_label"].get(a, 0) for a in attacks]
            ax.bar([j + i * w for j in range(len(attacks))], vals, w, color=COLORS.get(n),
                   label=LABELS.get(n, n))
        ax.set_xticks([j + w * (len(names) - 1) / 2 for j in range(len(attacks))])
        ax.set_xticklabels([a.replace("_", "\n") for a in attacks], fontsize=9)
        ax.axvspan(3.6, 5.8, color="#d9822b", alpha=0.07)
        ax.text(4.7, 1.08, "novel (not in training)", ha="center", fontsize=9, color="#b0661f")
        ax.set_ylim(0, 1.15)
        ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
        _style(ax, "Detection rate by attack type")
        fig.tight_layout()
        p = os.path.join(out_dir, "per_attack.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)

        # adaptation over time
        fig, ax = plt.subplots(figsize=(8, 3.4))
        for n, rows in ev["windows"].items():
            pts = [(r["tick_start"], r["novel_detection"]) for r in rows if r["novel_detection"] is not None]
            if pts:
                ax.plot(*zip(*pts), marker="o", ms=3, lw=2, color=COLORS.get(n), label=LABELS.get(n, n))
        ax.set_xlabel("tick")
        ax.set_ylabel("novel-attack detection")
        ax.set_ylim(-0.05, 1.3)
        ax.legend(frameon=False, loc="upper center", ncol=3)
        _style(ax, "Adapting to unseen attacks over time")
        fig.tight_layout()
        p = os.path.join(out_dir, "adaptation.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(p)
    return written
