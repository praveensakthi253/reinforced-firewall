"""Command-line entry point: python -m rlfw <command> ..."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rlfw", description="Adaptive reinforcement-learning firewall")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train the DQN policy on known attacks")
    t.add_argument("--episodes", type=int, default=40)
    t.add_argument("--ticks", type=int, default=200, help="ticks per episode")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--label-noise", type=float, default=0.05)
    t.add_argument("--model", default="models/dqn.keras")

    e = sub.add_parser("evaluate", help="static vs RL-frozen vs RL-online on identical traffic")
    e.add_argument("--model", default="models/dqn.keras")
    e.add_argument("--ticks", type=int, default=2000)
    e.add_argument("--seed", type=int, default=1000)
    e.add_argument("--label-noise", type=float, default=0.05)
    e.add_argument("--out", default="results/eval.json")

    sub.add_parser("report", help="render PNG charts from results/ into docs/")

    sv = sub.add_parser("serve", aliases=["live"],
                        help="run the firewall engine (simulated or live traffic) for the dashboard")
    sv.add_argument("--model", default="models/dqn.keras")
    sv.add_argument("--db", default="runs/live.db")
    sv.add_argument("--source", choices=["sim", "live"], default="sim",
                    help="sim = traffic simulator, live = sniff a network interface (root)")
    sv.add_argument("--iface", default=None, help="interface for --source live (default: scapy's)")
    sv.add_argument("--honeypot-ports", default="", help="comma list; any source touching them is malicious")
    sv.add_argument("--tick", type=float, default=None,
                    help="seconds per tick (default 0.5 for sim, 1.0 for live)")
    sv.add_argument("--ticks", type=int, default=None, help="stop after N ticks")
    sv.add_argument("--seed", type=int, default=7)
    sv.add_argument("--frozen", action="store_true", help="disable online learning")
    sv.add_argument("--enforce", "--apply-iptables", dest="enforce", action="store_true",
                    help="really execute iptables commands (Linux + root). Default: shadow / dry-run")

    sub.add_parser("dashboard", help="launch the Streamlit dashboard")

    pc = sub.add_parser("pcap", help="replay a .pcap through the trained policy")
    pc.add_argument("path")
    pc.add_argument("--model", default="models/dqn.keras")

    a = ap.parse_args(argv)
    if a.cmd == "train":
        from .train import train
        train(a.episodes, a.ticks, a.seed, a.label_noise, a.model)
    elif a.cmd == "evaluate":
        from .evaluate import evaluate
        evaluate(a.model, a.ticks, a.seed, a.label_noise, out_path=a.out)
    elif a.cmd == "report":
        from .report import make_report
        for p in make_report():
            print("wrote", p)
    elif a.cmd in ("serve", "live"):
        from .engine import Engine
        os.makedirs(os.path.dirname(a.db) or ".", exist_ok=True)
        tick = a.tick if a.tick is not None else (0.5 if a.source == "sim" else 1.0)
        ports = [int(p) for p in a.honeypot_ports.split(",") if p.strip()]
        eng = Engine(a.model, a.db, source=a.source, tick_seconds=tick, seed=a.seed,
                     online=not a.frozen, apply_iptables=a.enforce, iface=a.iface,
                     honeypot_ports=ports, verbose=True)
        mode = "ENFORCING iptables" if a.enforce else "shadow mode (iptables dry-run)"
        print(f"engine: source={a.source} tick={tick}s {mode} -> {a.db}. Ctrl-C to stop")
        try:
            eng.run(a.ticks)
        except KeyboardInterrupt:
            print("stopped")
    elif a.cmd == "dashboard":
        app = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "streamlit_app.py")
        return subprocess.call([sys.executable, "-m", "streamlit", "run", app])
    elif a.cmd == "pcap":
        from .pcap import analyze_pcap
        print(json.dumps(analyze_pcap(a.path, a.model), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
