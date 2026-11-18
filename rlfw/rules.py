"""Rule engine: turns policy decisions into concrete, expiring filter rules.

The engine is backend-agnostic. `MemoryBackend` enforces rules in-process
(used by the simulator), `IptablesBackend` renders/executes real Linux
iptables commands in a dedicated chain so it never touches existing rules.

Every rule carries a TTL. Rules for sources that stop sending simply expire,
and the RL policy re-evaluates active sources every tick and can lift a block
it now believes was wrong: that is the "self-healing" behaviour.
"""
from __future__ import annotations

import ipaddress
import itertools
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .rewards import ACTION_NAMES, ALLOW, BLOCK, RATE_LIMIT

RATE_LIMIT_PPS = 50


@dataclass
class Rule:
    id: int
    src: str
    action: int
    created: int
    expires: int
    origin: str
    reason: str = ""
    confidence: float = 0.0
    hits: int = 0

    @property
    def action_name(self) -> str:
        return ACTION_NAMES[self.action]


@dataclass
class RuleEvent:
    tick: int
    kind: str          # ADD | UPDATE | REMOVE | EXPIRE
    rule: Rule
    commands: List[List[str]] = field(default_factory=list)


def validate_ip(src: str) -> str:
    """Reject anything that is not a literal IP/CIDR (defence against injection)."""
    return str(ipaddress.ip_network(src, strict=False)) if "/" in src else str(ipaddress.ip_address(src))


# ------------------------------------------------------------------ backends
class MemoryBackend:
    name = "memory"

    def install(self, rule: Rule) -> List[List[str]]:
        return []

    def remove(self, rule: Rule) -> List[List[str]]:
        return []


class IptablesBackend:
    """Renders rules as iptables argv lists inside a dedicated chain.

    dry_run=True (default) only records commands. Live mode requires Linux,
    root and the iptables binary; argv lists are executed without a shell.
    """

    name = "iptables"

    def __init__(self, chain: str = "RLFW", dry_run: bool = True, rate_pps: int = RATE_LIMIT_PPS):
        if not chain.isalnum() or len(chain) > 28:
            raise ValueError("chain must be alphanumeric and <= 28 chars")
        self.chain = chain
        self.dry_run = dry_run
        self.rate_pps = int(rate_pps)
        self.log: List[str] = []
        if not dry_run:
            if platform.system() != "Linux" or shutil.which("iptables") is None:
                raise RuntimeError("live iptables mode needs Linux with iptables installed")
            import os

            if os.geteuid() != 0:
                raise RuntimeError("live iptables mode needs root (or CAP_NET_ADMIN)")

    def _rule_spec(self, rule: Rule) -> List[str]:
        src = validate_ip(rule.src)
        tag = ["-m", "comment", "--comment", f"rlfw:{rule.id}"]
        if rule.action == BLOCK:
            return ["-s", src, *tag, "-j", "DROP"]
        if rule.action == RATE_LIMIT:
            return [
                "-s", src, *tag, "-m", "hashlimit",
                "--hashlimit-above", f"{self.rate_pps}/sec",
                "--hashlimit-mode", "srcip",
                "--hashlimit-name", f"rlfw{rule.id}",
                "-j", "DROP",
            ]
        raise ValueError("ALLOW needs no rule")

    def setup_commands(self) -> List[List[str]]:
        return [["iptables", "-N", self.chain], ["iptables", "-I", "INPUT", "1", "-j", self.chain]]

    def teardown_commands(self) -> List[List[str]]:
        return [
            ["iptables", "-D", "INPUT", "-j", self.chain],
            ["iptables", "-F", self.chain],
            ["iptables", "-X", self.chain],
        ]

    def _run(self, cmds: List[List[str]]) -> List[List[str]]:
        for c in cmds:
            self.log.append(" ".join(c))
            if not self.dry_run:
                subprocess.run(c, check=True, capture_output=True, timeout=5)
        return cmds

    def setup(self) -> List[List[str]]:
        return self._run(self.setup_commands())

    def teardown(self) -> List[List[str]]:
        return self._run(self.teardown_commands())

    def install(self, rule: Rule) -> List[List[str]]:
        return self._run([["iptables", "-A", self.chain, *self._rule_spec(rule)]])

    def remove(self, rule: Rule) -> List[List[str]]:
        return self._run([["iptables", "-D", self.chain, *self._rule_spec(rule)]])


# ------------------------------------------------------------------- engine
class RuleEngine:
    def __init__(self, backend=None, ttl: int = 30, origin: str = "rl", rate_pps: int = RATE_LIMIT_PPS):
        self.backend = backend or MemoryBackend()
        self.ttl = ttl
        self.origin = origin
        self.rate_pps = rate_pps
        self.rules: Dict[str, Rule] = {}
        self._ids = itertools.count(1)
        self.events: List[RuleEvent] = []

    def action_for(self, src: str) -> int:
        r = self.rules.get(src)
        return r.action if r else ALLOW

    def actions(self) -> Dict[str, int]:
        return {s: r.action for s, r in self.rules.items()}

    def enforce(self, src: str, pkts: int) -> int:
        """Return number of packets dropped for `src` this tick."""
        r = self.rules.get(src)
        if r is None:
            return 0
        r.hits += pkts
        if r.action == BLOCK:
            return pkts
        return max(0, pkts - self.rate_pps)

    def decide(self, src: str, action: int, tick: int, reason: str = "",
               confidence: float = 0.0, ttl: Optional[int] = None,
               remove_on_allow: bool = True) -> Optional[RuleEvent]:
        ttl = self.ttl if ttl is None else ttl
        cur = self.rules.get(src)
        if action == ALLOW:
            if cur is not None and remove_on_allow:
                return self._remove(cur, tick, "REMOVE")
            return None
        if cur is not None and cur.action == action:
            cur.expires = tick + ttl  # refresh, no backend churn
            cur.confidence = confidence
            return None
        cmds: List[List[str]] = []
        kind = "ADD"
        if cur is not None:
            cmds += self.backend.remove(cur)
            kind = "UPDATE"
        rule = Rule(next(self._ids), src, action, tick, tick + ttl, self.origin, reason, confidence)
        cmds += self.backend.install(rule)
        self.rules[src] = rule
        ev = RuleEvent(tick, kind, rule, cmds)
        self.events.append(ev)
        return ev

    def expire(self, tick: int) -> List[RuleEvent]:
        return [self._remove(r, tick, "EXPIRE") for r in list(self.rules.values()) if r.expires <= tick]

    def _remove(self, rule: Rule, tick: int, kind: str) -> RuleEvent:
        cmds = self.backend.remove(rule)
        del self.rules[rule.src]
        ev = RuleEvent(tick, kind, rule, cmds)
        self.events.append(ev)
        return ev

    def drain_events(self) -> Sequence[RuleEvent]:
        ev, self.events = self.events, []
        return ev
