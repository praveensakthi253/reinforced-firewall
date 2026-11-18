"""Real packets -> FlowStats, from a .pcap file or a live interface.

`PacketAggregator` buckets packets per source IP and turns each bucket into
the same FlowStats the simulator produces, so the trained policy sees
identical features whether traffic is simulated, replayed or live.
"""
from __future__ import annotations

import math
import threading
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from .traffic import FlowStats


def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    n = len(data)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


class _Bucket:
    __slots__ = ("pkts", "bytes", "sizes", "syn", "conns", "ports", "hosts", "payload")

    def __init__(self):
        self.pkts = self.bytes = self.syn = self.conns = 0
        self.sizes: List[int] = []
        self.ports: Counter = Counter()
        self.hosts: set = set()
        self.payload = bytearray()


class PacketAggregator:
    """Accumulates packets for one window; `flush()` emits FlowStats and resets.

    Server responses are attributed to the client they answer: SYN-ACKs count
    as completed handshakes, RSTs as failures, DNS/NTP replies as completions.
    Thread-safe so a capture thread can `add()` while the engine `flush()`es.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._reset()

    def _reset(self):
        self.buckets: Dict[str, _Bucket] = defaultdict(_Bucket)
        self.replies: Counter = Counter()
        self.resets: Counter = Counter()

    def add(self, pkt) -> None:
        from scapy.layers.inet import IP, TCP, UDP

        if IP not in pkt:
            return
        ip = pkt[IP]
        with self._lock:
            if TCP in pkt:
                flags = int(pkt[TCP].flags)
                syn, ack, rst = bool(flags & 0x02), bool(flags & 0x10), bool(flags & 0x04)
                if syn and ack:
                    self.replies[ip.dst] += 1
                    return
                if rst:
                    self.resets[ip.dst] += 1
                    return
                b = self.buckets[ip.src]
                b.syn += syn
                b.conns += syn
                b.ports[pkt[TCP].dport] += 1
                payload = bytes(pkt[TCP].payload)
            elif UDP in pkt:
                if pkt[UDP].sport in (53, 123):
                    self.replies[ip.dst] += 1
                    return
                b = self.buckets[ip.src]
                b.conns += 1
                b.ports[pkt[UDP].dport] += 1
                payload = bytes(pkt[UDP].payload)
            else:
                b = self.buckets[ip.src]
                payload = b""
            size = len(ip)
            b.pkts += 1
            b.bytes += size
            b.sizes.append(size)
            b.hosts.add(ip.dst)
            if len(b.payload) < 4096:
                b.payload.extend(payload[:512])

    def flush(self) -> List[FlowStats]:
        with self._lock:
            buckets, replies, resets = self.buckets, self.replies, self.resets
            self._reset()
        flows = []
        for src, b in buckets.items():
            sizes = np.asarray(b.sizes, dtype=float)
            cv = float(sizes.std() / sizes.mean()) if len(sizes) > 1 else 0.0
            conns = max(b.conns, 1)
            flows.append(FlowStats(
                src=src, pkts=b.pkts, bytes=b.bytes, syn=b.syn, conns=conns,
                completed=min(replies[src], conns), failed=min(resets[src], conns),
                ports=frozenset(b.ports), uniq_hosts=len(b.hosts),
                dport=b.ports.most_common(1)[0][0] if b.ports else 0,
                size_cv=cv, entropy=_entropy(bytes(b.payload)),
            ))
        return flows


def pcap_to_ticks(path: str, window: float = 1.0) -> List[List[FlowStats]]:
    from scapy.all import PcapReader

    ticks: List[List[FlowStats]] = []
    agg = PacketAggregator()
    t0: Optional[float] = None
    cur = 0
    with PcapReader(path) as reader:
        for pkt in reader:
            ts = float(pkt.time)
            t0 = ts if t0 is None else t0
            tick = int((ts - t0) // window)
            while tick > cur:
                ticks.append(agg.flush())
                cur += 1
            agg.add(pkt)
    if t0 is not None:
        ticks.append(agg.flush())
    return ticks


class LiveCapture:
    """Sniffs an interface in a background thread (needs root / BPF access)."""

    def __init__(self, iface: Optional[str] = None, bpf_filter: str = "ip"):
        from scapy.all import AsyncSniffer, conf, get_if_addr

        self.iface = iface or conf.iface
        self.agg = PacketAggregator()
        self.local_ip = get_if_addr(self.iface)
        self._sniffer = AsyncSniffer(iface=self.iface, filter=bpf_filter, store=False, prn=self.agg.add)

    def start(self) -> None:
        self._sniffer.start()

    def stop(self) -> None:
        try:
            self._sniffer.stop()
        except Exception:
            pass

    def flush(self) -> List[FlowStats]:
        return self.agg.flush()


def analyze_pcap(path: str, model_path: str) -> List[dict]:
    """Run the trained policy over a pcap; return the rules it would install."""
    from .agent import DQNAgent
    from .policies import RLFirewall
    from .rules import IptablesBackend, RuleEngine

    backend = IptablesBackend(dry_run=True)
    fw = RLFirewall(DQNAgent.load(model_path), engine=RuleEngine(backend=backend), explain=True)
    report = []
    for t, flows in enumerate(pcap_to_ticks(path)):
        fw.engine.expire(t)
        fw.decide(t, flows)
        for ev in fw.engine.drain_events():
            report.append({"tick": t, "event": ev.kind, "src": ev.rule.src,
                           "action": ev.rule.action_name, "pattern": ev.rule.category,
                           "why": ev.rule.explanation,
                           "commands": [" ".join(c) for c in ev.commands]})
    return report
