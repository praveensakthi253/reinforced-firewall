"""Write a small synthetic demo pcap (normal HTTPS + DNS, a SYN port scan and
a SYN flood) so `python -m rlfw pcap` can be tried without real captures.

    python scripts/make_demo_pcap.py data/demo.pcap
"""
import os
import random
import sys
import warnings

warnings.filterwarnings("ignore")
from scapy.all import IP, TCP, UDP, Ether, Raw, wrpcap  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "data/demo.pcap"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
rnd = random.Random(0)
t0 = 1_700_000_000.0
SERVER = "10.0.0.1"
pkts = []


def add(p, t):
    p.time = t
    pkts.append(p)


for sec in range(20):
    base = t0 + sec
    # benign HTTPS clients
    for c in range(5):
        cli = f"10.0.1.{10 + c}"
        sp = 40000 + sec * 10 + c
        add(Ether() / IP(src=cli, dst=SERVER) / TCP(sport=sp, dport=443, flags="S"), base + 0.01 * c)
        add(Ether() / IP(src=SERVER, dst=cli) / TCP(sport=443, dport=sp, flags="SA"), base + 0.01 * c + 0.001)
        for k in range(rnd.randint(5, 25)):
            add(Ether() / IP(src=cli, dst=SERVER) / TCP(sport=sp, dport=443, flags="PA")
                / Raw(os.urandom(rnd.randint(200, 1200))), base + 0.02 * k + 0.05)
    # benign DNS
    add(Ether() / IP(src="10.0.1.50", dst="10.0.0.53") / UDP(sport=5353, dport=53) / Raw(b"\x00" * 30 + b"example"),
        base + 0.3)
    # port scan from 192.0.2.66 starting at second 5
    if sec >= 5:
        for i in range(120):
            port = 1 + (sec - 5) * 120 + i
            add(Ether() / IP(src="192.0.2.66", dst=SERVER) / TCP(sport=55555, dport=port, flags="S"),
                base + i * 0.005)
            add(Ether() / IP(src=SERVER, dst="192.0.2.66") / TCP(sport=port, dport=55555, flags="RA"),
                base + i * 0.005 + 0.001)
    # SYN flood from 203.0.113.9 during seconds 10-15
    if 10 <= sec < 15:
        for i in range(1500):
            add(Ether() / IP(src="203.0.113.9", dst=SERVER) / TCP(sport=rnd.randint(1024, 65535), dport=80, flags="S"),
                base + i / 1500)

pkts.sort(key=lambda p: p.time)
wrpcap(out, pkts)
print(f"wrote {len(pkts)} packets to {out}")
