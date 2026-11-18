import warnings

import numpy as np

warnings.filterwarnings("ignore")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from rlfw.agent import DQNAgent, DQNConfig, TransitionStitcher  # noqa: E402
from rlfw.env import FirewallEnv  # noqa: E402
from rlfw.features import FEATURE_NAMES, N_FEATURES  # noqa: E402
from rlfw.harness import run  # noqa: E402
from rlfw.policies import RLFirewall, StaticFirewall  # noqa: E402


def test_env_passes_gymnasium_checker():
    check_env(FirewallEnv(episode_ticks=5), skip_render_check=True)


def test_env_episode_terminates_and_reports_sources():
    env = FirewallEnv(episode_ticks=3)
    obs, info = env.reset(seed=0)
    assert obs.shape == (N_FEATURES,) and info["src"]
    steps = 0
    while True:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        steps += 1
        assert "decided" in info
        if term:
            break
    assert steps > 3


def test_numpy_forward_matches_keras():
    agent = DQNAgent(DQNConfig(obs_dim=N_FEATURES), seed=0)
    x = np.random.default_rng(0).random((7, N_FEATURES)).astype(np.float32)
    np.testing.assert_allclose(agent.q_values(x), agent.q(x).numpy(), rtol=1e-4, atol=1e-5)


def test_agent_learns_trivial_bandit():
    """Feature 0 high -> BLOCK pays, low -> ALLOW pays. DQN should get it."""
    cfg = DQNConfig(obs_dim=4, gamma=0.0, batch_size=32, train_every=1, sync_every=5, lr=5e-3)
    agent = DQNAgent(cfg, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(1500):
        s = rng.random(4).astype(np.float32)
        a = int(rng.integers(0, 3))
        good = 2 if s[0] > 0.5 else 0
        agent.remember(s, a, 1.0 if a == good else -1.0, s, True)
        agent.observe_step()
    agent._sync_numpy()
    hi, lo = np.array([[0.9, .5, .5, .5]], np.float32), np.array([[0.1, .5, .5, .5]], np.float32)
    assert agent.act(hi, epsilon=0) == 2 and agent.act(lo, epsilon=0) == 0


def test_save_load_roundtrip(tmp_path):
    agent = DQNAgent(DQNConfig(obs_dim=N_FEATURES), seed=1)
    p = str(tmp_path / "m.keras")
    agent.save(p)
    other = DQNAgent.load(p)
    x = np.ones((2, N_FEATURES), np.float32) * 0.3
    np.testing.assert_allclose(agent.q_values(x), other.q_values(x), rtol=1e-6)


def test_counterfactual_stitcher_stores_all_actions():
    agent = DQNAgent(DQNConfig(obs_dim=N_FEATURES, batch_size=10_000), seed=0)
    st = TransitionStitcher(agent, FEATURE_NAMES.index("current_action"))
    s = np.zeros(N_FEATURES, np.float32)
    st.after_decision("1.2.3.4", s, 2, 1.0, {0: -1.0, 1: 0.4})
    st.before_decision("1.2.3.4", s + 0.1)
    assert agent.buffer.n == 3
    idx = FEATURE_NAMES.index("current_action")
    # real transition keeps the true next state; counterfactual ones get patched
    np.testing.assert_allclose(agent.buffer.s2[:3, idx], [0.1, 0.0, 0.5], atol=1e-6)
    np.testing.assert_array_equal(agent.buffer.a[:3], [2, 0, 1])


def test_harness_runs_policies_side_by_side():
    agent = DQNAgent(DQNConfig(obs_dim=N_FEATURES), seed=0)
    boards = run([StaticFirewall(), RLFirewall(agent, online=True)], ticks=30, seed=0)
    for b in boards:
        s = b.summary()
        assert 0 <= s["f1"] <= 1 and s["decision_latency_us"] > 0
