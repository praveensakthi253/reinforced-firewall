"""The firewall engine: a long-running service with a real-time tick loop.

Each tick it pulls per-source traffic (simulator or live capture), runs the
RL policy and the static baseline side by side, applies rules, learns from
feedback, writes telemetry, and executes commands queued by the dashboard
(inject an attack, unblock an IP, allowlist a subnet, toggle learning...).

Run standalone (`python -m rlfw serve`) or embedded in the dashboard process.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Dict, Iterable, Optional

import numpy as np

from .agent import DQNAgent
from .harness import step_policies
from .metrics import Scoreboard
from .policies import RLFirewall, StaticFirewall
from .rewards import ACTION_NAMES, ALLOW, BLOCK
from .rules import IptablesBackend, RuleEngine
from .telemetry import Telemetry
from .traffic import KNOWN_ATTACKS, NOVEL_ATTACKS, SEVERITY, SimConfig, TrafficSimulator

INJECTABLE = tuple(SEVERITY) + ("flash_crowd",)


class Engine:
    def __init__(self, model_path: str = "models/dqn.keras", db_path: str = "runs/live.db",
                 source: str = "sim", tick_seconds: float = 0.5, seed: int = 7, online: bool = True,
                 label_noise: float = 0.05, apply_iptables: bool = False, iface: Optional[str] = None,
                 honeypot_ports: Iterable[int] = (), max_new_per_tick: int = 50,
                 auto_attacks: bool = True, verbose: bool = False):
        self.db_path = db_path
        self.source = source
        self.tick_seconds = tick_seconds
        self.label_noise = label_noise
        self.honeypot_ports = frozenset(int(p) for p in honeypot_ports)
        self.verbose = verbose
        self.apply_iptables = apply_iptables

        self.backend = IptablesBackend(dry_run=not apply_iptables)
        self.rl = RLFirewall(
            DQNAgent.load(model_path), name="rl", online=online, explain=True,
            engine=RuleEngine(backend=self.backend, ttl=30, origin="rl", max_new_per_tick=max_new_per_tick))
        self.static = StaticFirewall()
        self.policies = [self.rl, self.static]
        self.boards = [Scoreboard(p.name) for p in self.policies]
        self.rng = np.random.default_rng(seed + 1)
        self.analyst: Dict[str, bool] = {}       # src -> analyst verdict (True = malicious)
        self.allow_notes: Dict[str, str] = {}
        self.paused = False
        self.tick = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._camp_state: Dict[int, dict] = {}
        self.health = {"step_ms": 0.0, "lag_ms": 0.0, "slow_steps": 0, "stalls": 0}

        self.sim = None
        self.capture = None
        if source == "sim":
            cfg = SimConfig(attack_kinds=KNOWN_ATTACKS + NOVEL_ATTACKS)
            if not auto_attacks:
                cfg.campaigns_per_100_ticks = 0.0
                cfg.flash_crowds_per_100_ticks = 0.0
            self.sim = TrafficSimulator(cfg, seed=seed)
        elif source == "live":
            from .pcap import LiveCapture
            self.capture = LiveCapture(iface)
            # guardrail: never block this machine's own address
            self._allow(self.capture.local_ip, "this host (automatic)")
        else:
            raise ValueError("source must be 'sim' or 'live'")

        self.tel = Telemetry(db_path)
        self.tel.set_allowlist(self.allow_notes)
        self._write_meta(started=time.time())
        self.tel.commit()

    # ------------------------------------------------------------ feedback
    def label_fn(self, f) -> Optional[bool]:
        """Feedback signal used for online learning.

        Priority: analyst verdicts > honeypot hits > (simulation only) noisy
        ground truth. In live mode, sources nobody has labelled teach nothing.
        """
        if f.src in self.analyst:
            return self.analyst[f.src]
        if self.honeypot_ports and f.ports & self.honeypot_ports:
            return True
        if self.sim is not None and f.malicious is not None:
            mal = bool(f.malicious)
            if self.label_noise and self.rng.random() < self.label_noise:
                mal = not mal
            return mal
        return None

    # ------------------------------------------------------------ commands
    def _allow(self, entry: str, note: str = "") -> None:
        self.rl.engine.allow(entry, self.tick)
        self.static.engine.allow(entry, self.tick)
        self.allow_notes[entry] = note

    def handle(self, kind: str, arg: dict) -> str:
        if kind == "inject":
            if self.sim is None:
                raise ValueError("attack injection is only available in simulation mode")
            what = arg["kind"]
            if what not in INJECTABLE:
                raise ValueError(f"unknown scenario {what}")
            rec = (self.sim.spawn_flash_crowd(injected=True) if what == "flash_crowd"
                   else self.sim.spawn_campaign(what, injected=True))
            return f"launched {what} from {len(rec['ips'])} source(s)"
        if kind == "pause":
            self.paused = True
            return "paused"
        if kind == "resume":
            self.paused = False
            return "resumed"
        if kind == "speed":
            self.tick_seconds = float(np.clip(float(arg["seconds"]), 0.05, 5.0))
            return f"tick = {self.tick_seconds}s"
        if kind == "learning":
            self.rl.online = bool(arg["on"])
            return f"online learning {'on' if self.rl.online else 'off'}"
        if kind == "unblock":   # analyst says: false positive
            src = arg["src"]
            self.analyst[src] = False
            self.rl.engine.pinned[src] = ALLOW
            self.rl.engine.decide(src, ALLOW, self.tick, force=True)
            return f"unblocked {src}; marked benign (policy will learn from it)"
        if kind == "block":     # analyst says: malicious
            src = arg["src"]
            self.analyst[src] = True
            self.rl.engine.pinned[src] = BLOCK
            ev = self.rl.engine.decide(src, BLOCK, self.tick, reason="analyst", confidence=1.0, force=True)
            if ev is not None:
                ev.rule.category, ev.rule.explanation = "analyst", "blocked manually by an analyst"
            return f"blocked {src}; marked malicious"
        if kind == "release":   # drop an analyst pin, hand the IP back to the policy
            self.rl.engine.pinned.pop(arg["src"], None)
            self.analyst.pop(arg["src"], None)
            return f"released {arg['src']} back to the policy"
        if kind == "allow":
            self._allow(arg["entry"], arg.get("note", "analyst"))
            return f"allowlisted {arg['entry']}"
        if kind == "disallow":
            self.rl.engine.disallow(arg["entry"])
            self.static.engine.disallow(arg["entry"])
            self.allow_notes.pop(arg["entry"], None)
            return f"removed {arg['entry']} from allowlist"
        raise ValueError(f"unknown command {kind}")

    def _process_commands(self) -> None:
        for cid, kind, arg in self.tel.pending_commands():
            try:
                self.tel.finish_command(cid, True, self.handle(kind, json.loads(arg or "{}")))
            except Exception as e:  # report back to the dashboard instead of crashing the loop
                self.tel.finish_command(cid, False, f"{type(e).__name__}: {e}")
        self.tel.set_allowlist(self.allow_notes)

    # ---------------------------------------------------------------- loop
    def step(self) -> None:
        self._process_commands()
        if self.paused:
            self._write_meta()
            self.tel.commit()
            return
        t = self.tick
        flows = self.sim.step() if self.sim is not None else self.capture.flush()
        rows = step_policies(t, flows, self.policies, self.boards, rng=self.rng, label_fn=self.label_fn)
        agent = self.rl.agent
        for p, row in zip(self.policies, rows):
            is_rl = p is self.rl
            self.tel.write_tick(
                p.name, row, p.engine.rules.values(), row["_events"],
                epsilon=self.rl.epsilon if is_rl else None,
                loss=agent.last_loss if is_rl else None,
                grad_steps=agent.grad_steps if is_rl else None,
                sources=len(flows), latency_us=row["_ns"] / 1000 / max(len(flows), 1),
                buffer=agent.buffer.n if is_rl else None,
                online=self.rl.online if is_rl else None,
            )
        self._write_sources(flows)
        self._track_campaigns(t, flows)
        self.tick += 1
        self._write_meta()
        if t % 200 == 0:
            self.tel.prune(t)
        self.tel.commit()
        if self.verbose and t % 20 == 0:
            r = rows[0]
            print(f"tick {t:6d} sources={len(flows):4d} rules={r['rules']:3d} "
                  f"mal_dropped={r['mal_dropped']}/{r['mal_pkts']} "
                  f"benign_dropped={r['benign_dropped']}/{r['benign_pkts']}", flush=True)

    def _write_sources(self, flows) -> None:
        view = self.rl.last_view
        if view is None or not flows:
            self.tel.write_sources([])
            return
        vflows, q, acts = view
        order = np.argsort([-f.pkts for f in vflows])[:300]
        rows = []
        for i in order:
            f = vflows[i]
            rows.append((f.src, f.pkts, f.bytes, f.dport, f.uniq_ports,
                         float(q[i][0]), float(q[i][1]), float(q[i][2]),
                         ACTION_NAMES[self.rl.engine.action_for(f.src)],
                         ACTION_NAMES[self.static.engine.action_for(f.src)],
                         f.label if self.sim is not None else None))
        self.tel.write_sources(rows)

    def _track_campaigns(self, t: int, flows) -> None:
        if self.sim is None:
            return
        active = {f.src for f in flows}
        out = []
        for c in self.sim.campaigns:
            if t > c["end"] + 30:
                continue
            st = self._camp_state.setdefault(c["id"], {"seen": None, "rl": None, "st": None,
                                                       "rl_ips": set(), "st_ips": set()})
            ips = c["ips"]
            if st["seen"] is None and active & set(ips):
                st["seen"] = t
            for ip in ips:
                if self.rl.engine.action_for(ip) != ALLOW:
                    st["rl_ips"].add(ip)
                    st["rl"] = t if st["rl"] is None else st["rl"]
                if self.static.engine.action_for(ip) != ALLOW:
                    st["st_ips"].add(ip)
                    st["st"] = t if st["st"] is None else st["st"]
            out.append((c["id"], c["kind"], int(c["injected"]), c["start"], c["end"], len(ips),
                        st["seen"], st["rl"], st["st"], len(st["rl_ips"]), len(st["st_ips"])))
        if out:
            self.tel.write_campaigns(out)

    def _write_meta(self, **extra) -> None:
        self.tel.set_meta(
            heartbeat=time.time(), tick=self.tick, source=self.source, paused=self.paused,
            online=self.rl.online, tick_seconds=self.tick_seconds,
            iptables="enforcing" if self.apply_iptables else "dry-run",
            shadow=not self.apply_iptables, chain=self.backend.chain,
            suppressed=self.rl.engine.suppressed, honeypot_ports=sorted(self.honeypot_ports),
            analyst_labels=len(self.analyst), health=self.health, **extra)

    def run(self, ticks: Optional[int] = None) -> None:
        if self.capture is not None:
            self.capture.start()
        if self.apply_iptables:
            self.backend.setup()
        nxt = time.monotonic()
        try:
            while not self._stop.is_set() and (ticks is None or self.tick < ticks):
                t0 = time.monotonic()
                self.step()
                work = time.monotonic() - t0
                self.health["step_ms"] = round(1000 * work, 1)
                if work > max(1.0, 4 * self.tick_seconds):
                    self.health["slow_steps"] += 1
                    if self.verbose:
                        print(f"warning: tick {self.tick} took {work:.2f}s of work", flush=True)
                nxt += self.tick_seconds
                delay = nxt - time.monotonic()
                if delay > 0:
                    self._stop.wait(delay)
                    late = time.monotonic() - nxt
                    self.health["lag_ms"] = round(1000 * max(0.0, late), 1)
                    if late > max(1.0, 4 * self.tick_seconds):
                        # The OS woke us up late (e.g. macOS throttling a background-priority process).
                        self.health["stalls"] += 1
                        if self.verbose:
                            print(f"warning: scheduler woke the engine {late:.2f}s late at tick {self.tick}",
                                  flush=True)
                else:
                    nxt = time.monotonic()  # fell behind: don't try to catch up in a burst
        finally:
            if self.capture is not None:
                self.capture.stop()
            if self.apply_iptables:
                self.backend.teardown()

    def start(self) -> "Engine":
        self._thread = threading.Thread(target=self.run, name="rlfw-engine", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
