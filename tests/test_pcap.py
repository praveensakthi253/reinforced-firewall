import warnings

warnings.filterwarnings("ignore")

from scapy.all import IP, TCP, UDP, Ether, Raw, wrpcap  # noqa: E402

from rlfw.pcap import pcap_to_ticks  # noqa: E402


def test_pcap_extraction(tmp_path):
    pkts = []
    t = 1_700_000_000.0
    # a SYN scan from 192.0.2.66 across 40 ports, answered by RSTs
    for i, port in enumerate(range(1000, 1040)):
        p = Ether() / IP(src="192.0.2.66", dst="10.0.0.1") / TCP(sport=40000, dport=port, flags="S")
        p.time = t + i * 0.01
        r = Ether() / IP(src="10.0.0.1", dst="192.0.2.66") / TCP(sport=port, dport=40000, flags="RA")
        r.time = t + i * 0.01 + 0.001
        pkts += [p, r]
    # a normal HTTPS session from 10.0.0.9
    s = Ether() / IP(src="10.0.0.9", dst="10.0.0.1") / TCP(sport=50000, dport=443, flags="S")
    s.time = t + 0.5
    sa = Ether() / IP(src="10.0.0.1", dst="10.0.0.9") / TCP(sport=443, dport=50000, flags="SA")
    sa.time = t + 0.51
    d = Ether() / IP(src="10.0.0.9", dst="10.0.0.1") / TCP(sport=50000, dport=443, flags="PA") / Raw(bytes(range(256)))
    d.time = t + 0.52
    dns = Ether() / IP(src="10.0.0.9", dst="10.0.0.53") / UDP(sport=5353, dport=53) / Raw(b"example")
    dns.time = t + 0.6
    pkts += [s, sa, d, dns]
    path = str(tmp_path / "t.pcap")
    wrpcap(path, pkts)

    ticks = pcap_to_ticks(path)
    assert len(ticks) == 1
    by = {f.src: f for f in ticks[0]}
    scan = by["192.0.2.66"]
    assert scan.pkts == 40 and scan.syn == 40 and scan.uniq_ports == 40
    assert scan.failed == 40 and scan.completed == 0
    web = by["10.0.0.9"]
    assert web.completed == 1 and web.uniq_hosts == 2 and web.entropy > 7.5
    assert "10.0.0.1" not in by  # responses are attributed to the client
