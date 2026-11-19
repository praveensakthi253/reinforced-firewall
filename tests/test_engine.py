import os
import sqlite3
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")

from rlfw.agent import DQNAgent, DQNConfig  # noqa: E402
from rlfw.engine import Engine  # noqa: E402
from rlfw.explain import Explainer, tag_pattern  # noqa: E402
from rlfw.features import FEATURE_NAMES, N_FEATURES  # noqa: E402
from rlfw.rewards import ALLOW, BLOCK  # noqa: E402
from rlfw.rules import RuleEngine  # noqa: E402
from rlfw.telemetry import send_command  # noqa: E402

TRAINED = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "dqn.keras")


@pytest.fixture
def model(tmp_path):
    if os.path.exists(TRAINED):
        return TRAINED
    p = str(tmp_path / "m.keras")
    DQNAgent(DQNConfig(obs_dim=N_FEATURES), seed=0).save(p)
    return p


def _q(db, sql):
    with sqlite3.connect(db) as c:
        return c.execute(sql).fetchall()


def test_engine_commands_and_telemetry(tmp_path, model):
    db = str(tmp_path / "t.db")
    eng = Engine(model, db, tick_seconds=0, auto_attacks=False, seed=3)
    for _ in range(10):
        eng.step()
    send_command(db, "inject", kind="syn_flood")
    send_command(db, "inject", kind="nonsense")
    send_command(db, "allow", entry="10.0.0.0/8", note="corp")
    send_command(db, "learning", on=False)
    for _ in range(15):
        eng.step()
    status = dict(_q(db, "SELECT kind || ':' || arg, status FROM commands"))
    assert status['inject:{"kind": "syn_flood"}'] == "done"
    assert status['inject:{"kind": "nonsense"}'] == "error"
    assert eng.rl.online is False
    camps = _q(db, "SELECT kind, injected, n, first_seen FROM campaigns")
    assert camps and camps[0][0] == "syn_flood" and camps[0][1] == 1 and camps[0][3] is not None
    assert _q(db, "SELECT entry FROM allowlist") == [("10.0.0.0/8",)]
    assert _q(db, "SELECT COUNT(*) FROM ticks")[0][0] == 2 * 25
    assert _q(db, "SELECT COUNT(*) FROM sources")[0][0] > 0
    # nothing in the allowlisted range may carry a rule
    assert not [s for (s,) in _q(db, "SELECT src FROM active_rules") if s.startswith("10.")]


def test_analyst_pins_override_policy(tmp_path, model):
    db = str(tmp_path / "t.db")
    eng = Engine(model, db, tick_seconds=0, auto_attacks=False, seed=4)
    eng.step()
    victim = eng.sim.sources[0].ip  # a benign web user
    send_command(db, "block", src=victim)
    for _ in range(5):
        eng.step()
    assert eng.rl.engine.action_for(victim) == BLOCK  # policy can't silently lift it
    send_command(db, "unblock", src=victim)
    eng.step()
    assert eng.rl.engine.action_for(victim) == ALLOW
    assert eng.label_fn(type("F", (), {"src": victim, "ports": frozenset(), "malicious": True})()) is False


def test_rate_cap_limits_new_rules():
    eng = RuleEngine(max_new_per_tick=2)
    for i in range(5):
        eng.decide(f"192.0.2.{i + 1}", BLOCK, tick=0)
    assert len(eng.rules) == 2 and eng.suppressed["rate_cap"] == 3
    eng.decide("192.0.2.9", BLOCK, tick=1)
    assert len(eng.rules) == 3


def test_explainer_points_at_what_changed():
    class Linear:  # Q(BLOCK) grows with the syn_ratio feature only
        def q_values(self, x):
            x = np.atleast_2d(x)
            q = np.zeros((len(x), 3))
            q[:, BLOCK] = 5 * x[:, FEATURE_NAMES.index("syn_ratio")]
            return q
    ex = Explainer(Linear())
    ex.baseline = np.full(N_FEATURES, 0.1, np.float32)
    x = ex.baseline.copy()
    x[FEATURE_NAMES.index("syn_ratio")] = 1.0
    out = ex.explain(x, BLOCK)
    assert out["factors"][0]["feature"] == "syn_ratio"
    assert out["factors"][0]["value"] == "100%"


def test_pattern_tags():
    x = np.zeros(N_FEATURES, np.float32)
    x[FEATURE_NAMES.index("log_uniq_ports")] = np.log1p(150) / 6
    assert tag_pattern(x) == "reconnaissance"
    y = np.zeros(N_FEATURES, np.float32)
    y[FEATURE_NAMES.index("port_dns")] = 1
    y[FEATURE_NAMES.index("mean_size")] = 240 / 1500
    assert tag_pattern(y) == "data exfiltration"


def test_live_mode_with_injected_packets(tmp_path, model):
    """Live-capture path end to end, minus the root-only sniff call."""
    from scapy.all import IP, TCP, Ether

    db = str(tmp_path / "t.db")
    eng = Engine(model, db, source="live", tick_seconds=0, honeypot_ports=[2323])
    assert eng.allow_notes  # own interface address is allowlisted automatically
    for sec in range(3):
        for port in range(1, 150):  # port scan, also touching the honeypot port
            eng.capture.agg.add(Ether() / IP(src="192.0.2.99", dst="10.9.9.9") / TCP(dport=port, flags="S"))
        eng.capture.agg.add(Ether() / IP(src="192.0.2.99", dst="10.9.9.9") / TCP(dport=2323, flags="S"))
        for _ in range(20):
            eng.capture.agg.add(Ether() / IP(src="10.9.9.20", dst="10.9.9.9") / TCP(dport=443, flags="PA"))
        eng.step()
    flows = {r[0]: r for r in _q(db, "SELECT src, label FROM sources")}
    assert set(flows) == {"192.0.2.99", "10.9.9.20"} and flows["10.9.9.20"][1] is None
    benign = type("F", (), {"src": "10.9.9.20", "ports": frozenset({443}), "malicious": None})()
    scanner = type("F", (), {"src": "192.0.2.99", "ports": frozenset({2323}), "malicious": None})()
    assert eng.label_fn(benign) is None      # no feedback -> nothing learned
    assert eng.label_fn(scanner) is True     # honeypot hit


def test_run_loop_reports_health(tmp_path, model):
    db = str(tmp_path / "t.db")
    eng = Engine(model, db, tick_seconds=0.01, auto_attacks=False)
    eng.run(ticks=5)
    assert eng.tick == 5
    assert set(eng.health) == {"step_ms", "lag_ms", "slow_steps", "stalls"}
    assert eng.health["step_ms"] > 0
    assert _q(db, "SELECT key FROM meta WHERE key='health'") == [("health",)]
