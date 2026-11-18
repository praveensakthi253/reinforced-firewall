"""Live mode: stream traffic through the static and RL firewalls side by side,
let the RL agent keep learning, and write everything to SQLite for the
dashboard. RL rules are rendered as iptables commands (dry-run by default)."""
from __future__ import annotations

from typing import Optional

from .agent import DQNAgent
from .harness import run
from .policies import RLFirewall, StaticFirewall
from .rules import IptablesBackend, RuleEngine
from .telemetry import Telemetry


def live(model_path: str = "models/dqn.keras", db_path: str = "runs/live.db",
         ticks: Optional[int] = None, tick_delay: float = 0.5, seed: int = 7,
         online: bool = True, label_noise: float = 0.05, apply_iptables: bool = False) -> None:
    backend = IptablesBackend(dry_run=not apply_iptables)
    if apply_iptables:
        backend.setup()
    rl = RLFirewall(DQNAgent.load(model_path), name="rl", online=online,
                    engine=RuleEngine(backend=backend, ttl=30, origin="rl"))
    static = StaticFirewall()
    tel = Telemetry(db_path)
    tel.set_meta(model=model_path, online=online, label_noise=label_noise, tick_delay=tick_delay,
                 iptables="live" if apply_iptables else "dry-run", chain=backend.chain,
                 policies=["rl", "static"])

    def on_tick(t, flows, policies, rows):
        for p, row in zip(policies, rows):
            is_rl = p is rl
            tel.write_tick(
                p.name, row, p.engine.rules.values(), row["_events"],
                epsilon=p.epsilon if is_rl else None,
                loss=p.agent.last_loss if is_rl else None,
                grad_steps=p.agent.grad_steps if is_rl else None,
            )
        tel.commit()
        if t % 20 == 0:
            r = rows[0]
            print(f"tick {t:6d}  rules={r['rules']:3d}  mal_dropped={r['mal_dropped']}/{r['mal_pkts']}  "
                  f"benign_dropped={r['benign_dropped']}/{r['benign_pkts']}", flush=True)

    print(f"live mode -> {db_path}  (iptables {'LIVE' if apply_iptables else 'dry-run'}); Ctrl-C to stop")
    try:
        run([rl, static], ticks=ticks or 10**9, seed=seed, include_novel=True,
            label_noise=label_noise, on_tick=on_tick, tick_delay=tick_delay)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if apply_iptables:
            backend.teardown()
