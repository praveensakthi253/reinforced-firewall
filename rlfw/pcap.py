"""Replay a real .pcap through the trained policy.

Packets are bucketed into 1-second windows per source IP and turned into the
same FlowStats the simulator produces, so the agent sees identical features.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

from .traffic import FlowStats


def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    n = len(data)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


class _Bucket:
    __slots__ = ("pkts", "bytes", "sizes", "syn", "conns", "completed", "failed",
                 "ports", "hosts", "payload")

    def __init__(self):
        self.pkts = self.bytes = self.syn = self.conns = self.completed = self.failed = 0
        self.sizes: List[int] = []
        self.ports: Counter = Counter()
        self.hosts: set = set()
        self.payload = bytearray()


def pcap_to_ticks(path: str, window: float = 1.0) -> List[List[FlowStats]]:
    from scapy.all import IP, TCP, UDP, PcapReader  # lazy: scapy is slow to import

    buckets: Dict[int, Dict[str, _Bucket]] = defaultdict(lambda: defaultdict(_Bucket))
    replies: Dict[int, Counter] = defaultdict(Counter)    # SYN-ACKs back to a src
    resets: Dict[int, Counter] = defaultdict(Counter)     # RSTs back to a src
    t0 = None
    with PcapReader(path) as reader:
        for pkt in reader:
            if IP not in pkt:
                continue
            ts = float(pkt.time)
            t0 = ts if t0 is None else t0
            tick = int((ts - t0) // window)
            ip = pkt[IP]
            if TCP in pkt:
                flags = int(pkt[TCP].flags)
                syn, ack, rst = bool(flags & 0x02), bool(flags & 0x10), bool(flags & 0x04)
                if syn and ack:
                    replies[tick][ip.dst] += 1
                if rst:
                    resets[tick][ip.dst] += 1
                if syn and ack or rst:
                    continue  # server responses are attributed to the client above
                b = buckets[tick][ip.src]
                b.syn += syn
                b.conns += syn
                b.ports[pkt[TCP].dport] += 1
                payload = bytes(pkt[TCP].payload)
            elif UDP in pkt:
                if pkt[UDP].sport in (53, 123):  # responses
                    replies[tick][ip.dst] += 1
                    continue
                b = buckets[tick][ip.src]
                b.conns += 1
                b.ports[pkt[UDP].dport] += 1
                payload = bytes(pkt[UDP].payload)
            else:
                b = buckets[tick][ip.src]
                payload = b""
            size = len(ip)
            b.pkts += 1
            b.bytes += size
            b.sizes.append(size)
            b.hosts.add(ip.dst)
            if len(b.payload) < 4096:
                b.payload.extend(payload[:512])

    out: List[List[FlowStats]] = []
    for tick in range(max(buckets) + 1 if buckets else 0):
        flows = []
        for src, b in buckets.get(tick, {}).items():
            sizes = np.asarray(b.sizes, dtype=float)
            cv = float(sizes.std() / sizes.mean()) if len(sizes) > 1 else 0.0
            conns = max(b.conns, 1)
            flows.append(FlowStats(
                src=src, pkts=b.pkts, bytes=b.bytes, syn=b.syn, conns=conns,
                completed=min(replies[tick][src], conns), failed=min(resets[tick][src], conns),
                ports=frozenset(b.ports), uniq_hosts=len(b.hosts),
                dport=b.ports.most_common(1)[0][0] if b.ports else 0,
                size_cv=cv, entropy=_entropy(bytes(b.payload)),
            ))
        out.append(flows)
    return out


def analyze_pcap(path: str, model_path: str) -> List[dict]:
    """Run the trained policy over a pcap; return the rules it would install."""
    from .agent import DQNAgent
    from .policies import RLFirewall
    from .rules import IptablesBackend, RuleEngine

    backend = IptablesBackend(dry_run=True)
    fw = RLFirewall(DQNAgent.load(model_path), engine=RuleEngine(backend=backend))
    report = []
    for t, flows in enumerate(pcap_to_ticks(path)):
        fw.engine.expire(t)
        fw.decide(t, flows)
        for ev in fw.engine.drain_events():
            report.append({"tick": t, "event": ev.kind, "src": ev.rule.src,
                           "action": ev.rule.action_name, "reason": ev.rule.reason,
                           "commands": [" ".join(c) for c in ev.commands]})
    return report
