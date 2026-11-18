"""Synthetic network traffic simulator.

Produces per-source, per-tick (1 tick ~= 1 second) flow statistics that mirror
what a firewall can count from packet headers: packets, bytes, SYNs, connection
attempts / completions / failures, destination ports and hosts, packet-size
variance and payload entropy.

Benign profiles: web browsing, DNS clients, SSH admins, nightly backup jobs and
"flash crowd" surges (legitimate spikes that trip naive rate limits).

Attack profiles ("known" ones appear in training, "novel" ones only at
evaluation/live time to measure adaptation to concept drift):
  known : port_scan, syn_flood, ssh_bruteforce, http_flood (distributed botnet)
  novel : low_and_slow_scan, dns_exfiltration
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional

import numpy as np

KNOWN_ATTACKS = ("port_scan", "syn_flood", "ssh_bruteforce", "http_flood")
NOVEL_ATTACKS = ("low_and_slow_scan", "dns_exfiltration")
BENIGN_PROFILES = ("web_user", "dns_client", "ssh_admin", "backup_job", "flash_crowd_user")

SEVERITY = {
    "port_scan": 0.6,
    "syn_flood": 1.0,
    "ssh_bruteforce": 0.8,
    "http_flood": 1.0,
    "low_and_slow_scan": 0.6,
    "dns_exfiltration": 1.0,
}


@dataclass
class FlowStats:
    """Aggregated counters for one source IP during one tick."""

    src: str
    pkts: int
    bytes: int
    syn: int
    conns: int
    completed: int
    failed: int
    ports: FrozenSet[int]
    uniq_hosts: int
    dport: int
    size_cv: float
    entropy: float
    label: str = "unknown"
    malicious: Optional[bool] = None

    @property
    def uniq_ports(self) -> int:
        return len(self.ports)

    @property
    def mean_size(self) -> float:
        return self.bytes / max(self.pkts, 1)


@dataclass
class Source:
    ip: str
    profile: str
    start: int
    end: int
    params: Dict[str, float] = field(default_factory=dict)
    port_cursor: int = 0

    @property
    def malicious(self) -> bool:
        return self.profile in SEVERITY


@dataclass
class SimConfig:
    n_web: int = 18
    n_dns: int = 5
    n_ssh_admin: int = 3
    n_backup: int = 2
    attack_kinds: tuple = KNOWN_ATTACKS
    campaigns_per_100_ticks: float = 2.5
    flash_crowds_per_100_ticks: float = 0.6


def _poisson(rng: np.random.Generator, lam: float) -> int:
    return int(rng.poisson(max(lam, 0.0)))


class TrafficSimulator:
    def __init__(self, config: Optional[SimConfig] = None, seed: Optional[int] = None):
        self.config = config or SimConfig()
        self.reset(seed)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.sources: List[Source] = []
        self._used_ips: set = set()
        self.flash_until = -1
        self.flash_mult = 1.0
        self.campaigns: List[dict] = []
        c = self.config
        for _ in range(c.n_web):
            self._add("web_user", self._benign_ip(), {"base": self.rng.uniform(10, 60)})
        for _ in range(c.n_dns):
            self._add("dns_client", self._benign_ip(), {"base": self.rng.uniform(2, 6)})
        for _ in range(c.n_ssh_admin):
            self._add("ssh_admin", self._benign_ip(), {"base": self.rng.uniform(15, 35)})
        for _ in range(c.n_backup):
            self._add(
                "backup_job",
                self._benign_ip(),
                {"base": self.rng.uniform(400, 900), "phase": self.rng.integers(0, 100)},
            )

    def _add(self, profile: str, ip: str, params: dict, start: int = 0, end: int = 10**9) -> Source:
        s = Source(ip=ip, profile=profile, start=start, end=end, params=params)
        self.sources.append(s)
        return s

    def _unique(self, make) -> str:
        for _ in range(10_000):
            ip = make()
            if ip not in self._used_ips:
                self._used_ips.add(ip)
                return ip
        raise RuntimeError("IP pool exhausted")

    def _benign_ip(self) -> str:
        r = self.rng
        return self._unique(lambda: f"10.0.{r.integers(0, 255)}.{r.integers(1, 255)}")

    def _attacker_ip(self) -> str:
        # RFC 5737 TEST-NET blocks and RFC 6598 shared space: never real hosts.
        r = self.rng
        pools = [
            lambda: f"192.0.2.{r.integers(1, 255)}",
            lambda: f"198.51.100.{r.integers(1, 255)}",
            lambda: f"203.0.113.{r.integers(1, 255)}",
            lambda: f"100.{r.integers(64, 128)}.{r.integers(0, 255)}.{r.integers(1, 255)}",
        ]
        return self._unique(pools[r.integers(0, len(pools))])

    # --------------------------------------------------------------- events
    def _maybe_spawn_events(self) -> None:
        c, r = self.config, self.rng
        if c.attack_kinds and r.random() < c.campaigns_per_100_ticks / 100:
            self.spawn_campaign(c.attack_kinds[r.integers(0, len(c.attack_kinds))])
        if self.t > self.flash_until and r.random() < c.flash_crowds_per_100_ticks / 100:
            self.spawn_flash_crowd()

    def spawn_campaign(self, kind: str, n: Optional[int] = None, duration: Optional[int] = None,
                       injected: bool = False) -> dict:
        """Start an attack campaign now. Returns a record with the attacker IPs."""
        if kind not in SEVERITY:
            raise ValueError(f"unknown attack kind {kind!r}")
        r, t = self.rng, self.t
        dur = int(duration or r.integers(20, 80))
        if n is None:
            n = {"http_flood": int(r.integers(8, 20)),
                 "low_and_slow_scan": int(r.integers(2, 5))}.get(kind, int(r.integers(1, 4)))
        ips = []
        for _ in range(n):
            params = {
                "port_scan": {"base": r.uniform(80, 250)},
                "syn_flood": {"base": r.uniform(1500, 5000)},
                "ssh_bruteforce": {"base": r.uniform(60, 120)},
                "http_flood": {"base": r.uniform(40, 90), "port": 443 if r.random() < 0.5 else 80},
                "low_and_slow_scan": {"base": r.uniform(2, 6)},
                "dns_exfiltration": {"base": r.uniform(30, 70)},
            }[kind]
            ips.append(self._add(kind, self._attacker_ip(), params, start=t, end=t + dur).ip)
        rec = {"id": len(self.campaigns) + 1, "kind": kind, "start": t, "end": t + dur,
               "ips": ips, "injected": injected}
        self.campaigns.append(rec)
        return rec

    def spawn_flash_crowd(self, injected: bool = False) -> dict:
        """Legitimate traffic surge: existing web users speed up and new users arrive."""
        r, t = self.rng, self.t
        dur = int(r.integers(15, 40))
        self.flash_until = t + dur
        self.flash_mult = r.uniform(2.5, 5.0)
        ips = [self._add("flash_crowd_user", self._benign_ip(), {"base": r.uniform(15, 50)},
                         start=t, end=t + dur).ip for _ in range(int(r.integers(6, 14)))]
        rec = {"id": len(self.campaigns) + 1, "kind": "flash_crowd", "start": t, "end": t + dur,
               "ips": ips, "injected": injected}
        self.campaigns.append(rec)
        return rec

    # ------------------------------------------------------------- per tick
    def step(self) -> List[FlowStats]:
        self._maybe_spawn_events()
        flows = []
        for s in self.sources:
            if s.start <= self.t < s.end:
                f = self._generate(s)
                if f is not None and f.pkts > 0:
                    flows.append(f)
        self.sources = [s for s in self.sources if s.end > self.t]
        self.t += 1
        return flows

    def _generate(self, s: Source) -> Optional[FlowStats]:
        r = self.rng
        p = s.params
        flash = self.flash_mult if self.t <= self.flash_until else 1.0
        kind = s.profile

        def mk(pkts, size, cv, conns, completed, failed, ports, hosts, dport, entropy, syn=None):
            pkts = int(max(pkts, 0))
            if pkts == 0:
                return None
            conns = int(max(min(conns, pkts), 0))
            completed = int(min(completed, conns))
            failed = int(min(failed, conns))
            return FlowStats(
                src=s.ip,
                pkts=pkts,
                bytes=int(pkts * max(size, 40)),
                syn=int(conns if syn is None else min(syn, pkts)),
                conns=conns,
                completed=completed,
                failed=failed,
                ports=frozenset(ports),
                uniq_hosts=int(max(hosts, 1)),
                dport=dport,
                size_cv=float(max(cv, 0.0)),
                entropy=float(np.clip(entropy, 0, 8)),
                label=kind,
                malicious=s.malicious,
            )

        if kind in ("web_user", "flash_crowd_user"):
            active = 0.95 if kind == "flash_crowd_user" else 0.7
            if r.random() > active:
                return None
            pkts = _poisson(r, p["base"] * flash)
            conns = max(1, pkts // 15)
            dport = 443 if r.random() < 0.8 else 80
            ports = {dport} | ({80} if r.random() < 0.2 else set())
            return mk(
                pkts, r.uniform(400, 1000), r.uniform(0.5, 1.2), conns,
                r.binomial(conns, 0.97), r.binomial(conns, 0.02), ports,
                r.integers(1, 7), dport,
                r.uniform(7.2, 7.9) if dport == 443 else r.uniform(4.5, 5.5),
            )
        if kind == "dns_client":
            if r.random() > 0.5:
                return None
            pkts = _poisson(r, p["base"]) + 1
            return mk(pkts, r.uniform(70, 110), r.uniform(0.2, 0.4), pkts,
                      r.binomial(pkts, 0.98), r.binomial(pkts, 0.01), {53},
                      r.integers(1, 3), 53, r.uniform(3.8, 4.6), syn=0)
        if kind == "ssh_admin":
            if r.random() > 0.3:
                return None
            pkts = _poisson(r, p["base"])
            return mk(pkts, r.uniform(100, 200), r.uniform(0.6, 1.0), 1, 1,
                      int(r.random() < 0.05), {22}, 1, 22, r.uniform(7.5, 7.9))
        if kind == "backup_job":
            if (self.t + int(p["phase"])) % 100 >= 30:
                return None
            pkts = _poisson(r, p["base"])
            return mk(pkts, r.uniform(1350, 1460), r.uniform(0.05, 0.15), 1, 1, 0,
                      {873}, 1, 873, r.uniform(7.8, 8.0))
        if kind == "port_scan":
            pkts = _poisson(r, p["base"])
            n_ports = min(pkts, int(r.integers(50, 200)))
            ports = range(s.port_cursor + 1, s.port_cursor + 1 + n_ports)
            s.port_cursor = (s.port_cursor + n_ports) % 65000
            done = r.binomial(pkts, 0.03)
            return mk(pkts, 60, r.uniform(0.0, 0.08), pkts, done, pkts - done,
                      ports, r.integers(1, 4), 0, 0.0, syn=int(pkts * 0.97))
        if kind == "syn_flood":
            pkts = _poisson(r, p["base"])
            return mk(pkts, 60, r.uniform(0.0, 0.04), pkts, 0, r.binomial(pkts, 0.05),
                      {80}, 1, 80, 0.0, syn=pkts)
        if kind == "ssh_bruteforce":
            pkts = _poisson(r, p["base"])
            conns = int(r.integers(8, 21))
            done = r.binomial(conns, 0.95)
            return mk(pkts, r.uniform(100, 140), r.uniform(0.15, 0.35), conns, done,
                      r.binomial(done, 0.9), {22}, 1, 22, r.uniform(7.3, 7.7))
        if kind == "http_flood":
            pkts = _poisson(r, p["base"])
            port = int(p["port"])
            conns = max(1, pkts // 3)
            return mk(pkts, r.uniform(300, 500), r.uniform(0.02, 0.08), conns,
                      r.binomial(conns, 0.99), r.binomial(conns, 0.01), {port}, 1, port,
                      r.uniform(7.4, 7.8) if port == 443 else r.uniform(4.8, 5.2))
        if kind == "low_and_slow_scan":
            pkts = _poisson(r, p["base"]) + 2
            ports = range(s.port_cursor + 1, s.port_cursor + 1 + pkts)
            s.port_cursor = (s.port_cursor + pkts) % 65000
            done = r.binomial(pkts, 0.08)
            return mk(pkts, 60, r.uniform(0.0, 0.08), pkts, done, pkts - done,
                      ports, 1, 0, 0.0, syn=int(pkts * 0.9))
        if kind == "dns_exfiltration":
            pkts = _poisson(r, p["base"])
            return mk(pkts, r.uniform(200, 260), r.uniform(0.05, 0.15), pkts,
                      r.binomial(pkts, 0.98), 0, {53}, 1, 53, r.uniform(5.5, 6.2), syn=0)
        raise ValueError(f"unknown profile {kind}")
