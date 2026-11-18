import os
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

from rlfw.features import FEATURE_NAMES, N_FEATURES, FeatureExtractor  # noqa: E402
from rlfw.rewards import ALLOW, BLOCK, RATE_LIMIT, reward  # noqa: E402
from rlfw.rules import IptablesBackend, RuleEngine, validate_ip  # noqa: E402
from rlfw.policies import StaticFirewall  # noqa: E402
from rlfw.traffic import KNOWN_ATTACKS, NOVEL_ATTACKS, SimConfig, TrafficSimulator  # noqa: E402


# ------------------------------------------------------------------ traffic
def test_simulator_is_deterministic_per_seed():
    a = [[(f.src, f.pkts) for f in TrafficSimulator(seed=3).step()] for _ in range(1)]
    b = [[(f.src, f.pkts) for f in TrafficSimulator(seed=3).step()] for _ in range(1)]
    assert a == b


def test_simulator_produces_known_attacks_and_labels():
    sim = TrafficSimulator(SimConfig(campaigns_per_100_ticks=10), seed=1)
    labels = {f.label for _ in range(300) for f in sim.step()}
    assert labels & set(KNOWN_ATTACKS)
    assert not labels & set(NOVEL_ATTACKS)
    assert "web_user" in labels


def test_novel_attacks_only_when_enabled():
    cfg = SimConfig(campaigns_per_100_ticks=20, attack_kinds=NOVEL_ATTACKS)
    sim = TrafficSimulator(cfg, seed=2)
    labels = {f.label for _ in range(200) for f in sim.step()}
    assert labels & set(NOVEL_ATTACKS)


# ----------------------------------------------------------------- features
def test_features_shape_and_range():
    sim, fx = TrafficSimulator(seed=0), FeatureExtractor()
    for _ in range(50):
        flows = sim.step()
        X = fx.transform(flows, {})
        assert X.shape == (len(flows), N_FEATURES)
        assert np.isfinite(X).all() and X.min() >= 0 and X.max() <= 2
    assert len(FEATURE_NAMES) == N_FEATURES


def test_current_action_feature_reflects_rule_state():
    sim, fx = TrafficSimulator(seed=0), FeatureExtractor()
    flows = sim.step()
    X = fx.transform(flows, {flows[0].src: BLOCK})
    assert X[0, FEATURE_NAMES.index("current_action")] == 1.0


# ------------------------------------------------------------------ rewards
def test_reward_ordering():
    f = TrafficSimulator(seed=0).step()[0]
    assert reward(f, BLOCK, BLOCK, True) > reward(f, RATE_LIMIT, RATE_LIMIT, True) > reward(f, ALLOW, ALLOW, True)
    assert reward(f, ALLOW, ALLOW, False) > reward(f, RATE_LIMIT, RATE_LIMIT, False) > reward(f, BLOCK, BLOCK, False)
    assert reward(f, BLOCK, ALLOW, True) < reward(f, BLOCK, BLOCK, True)  # churn penalty


# -------------------------------------------------------------------- rules
def test_rule_engine_ttl_refresh_and_expiry():
    eng = RuleEngine(ttl=5)
    eng.decide("192.0.2.1", BLOCK, tick=0)
    assert eng.action_for("192.0.2.1") == BLOCK
    eng.decide("192.0.2.1", BLOCK, tick=3)       # refresh -> expires at 8
    assert not eng.expire(7)
    assert [e.kind for e in eng.expire(8)] == ["EXPIRE"]
    assert eng.action_for("192.0.2.1") == ALLOW


def test_rule_engine_self_heals_on_allow():
    eng = RuleEngine(ttl=30)
    eng.decide("10.0.0.5", BLOCK, tick=0)
    ev = eng.decide("10.0.0.5", ALLOW, tick=1)
    assert ev.kind == "REMOVE" and not eng.rules


def test_enforcement_counts():
    eng = RuleEngine(rate_pps=50)
    eng.decide("192.0.2.1", BLOCK, 0)
    eng.decide("192.0.2.2", RATE_LIMIT, 0)
    assert eng.enforce("192.0.2.1", 100) == 100
    assert eng.enforce("192.0.2.2", 120) == 70
    assert eng.enforce("192.0.2.3", 120) == 0


def test_iptables_commands_are_argv_lists_in_dedicated_chain():
    be = IptablesBackend(dry_run=True)
    eng = RuleEngine(backend=be)
    ev = eng.decide("198.51.100.7", BLOCK, 0)
    assert ev.commands == [["iptables", "-A", "RLFW", "-s", "198.51.100.7", "-m", "comment",
                            "--comment", "rlfw:1", "-j", "DROP"]]
    ev = eng.decide("198.51.100.7", RATE_LIMIT, 1)
    assert ev.kind == "UPDATE" and ev.commands[0][1] == "-D" and "hashlimit" in ev.commands[1]


@pytest.mark.parametrize("bad", ["1.2.3.4; rm -rf /", "$(reboot)", "10.0.0.1 -j ACCEPT", "not-an-ip"])
def test_injection_rejected(bad):
    with pytest.raises(ValueError):
        validate_ip(bad)
    with pytest.raises(ValueError):
        RuleEngine(backend=IptablesBackend()).decide(bad, BLOCK, 0)


def test_live_iptables_refused_off_linux_or_non_root():
    if os.name == "posix" and os.uname().sysname == "Linux" and os.geteuid() == 0:
        pytest.skip("running as root on Linux")
    with pytest.raises(RuntimeError):
        IptablesBackend(dry_run=False)


# ----------------------------------------------------------------- baseline
def test_static_firewall_blocks_scan_and_misses_distributed_flood():
    sim = TrafficSimulator(SimConfig(campaigns_per_100_ticks=15), seed=5)
    fw = StaticFirewall()
    flagged = {}
    for t in range(300):
        flows = sim.step()
        fw.decide(t, flows)
        for f in flows:
            flagged.setdefault(f.label, []).append(fw.engine.action_for(f.src) != ALLOW)
    if "port_scan" in flagged:
        assert np.mean(flagged["port_scan"]) > 0.9
    if "http_flood" in flagged:
        assert np.mean(flagged["http_flood"]) < 0.1
