"""Double-DQN policy network in TensorFlow/Keras.

Design notes
- The Keras model is the source of truth for training. For acting, weights are
  mirrored into NumPy so a decision is two small matmuls (~microseconds),
  which is what a packet-path component needs. Weights are re-synced every
  `sync_every` gradient steps.
- Every source IP is treated as its own MDP sharing one policy (parameter
  sharing); `TransitionStitcher` links s_t to the same IP's next observation.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402


@dataclass
class DQNConfig:
    obs_dim: int
    n_actions: int = 3
    hidden: Tuple[int, ...] = (128, 64)
    lr: float = 1e-3
    gamma: float = 0.9
    batch_size: int = 128
    buffer_size: int = 100_000
    train_every: int = 4
    target_update_every: int = 500   # gradient steps
    sync_every: int = 25             # gradient steps between NumPy weight mirrors
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 60_000    # env steps


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.cap = capacity
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int32)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.d = np.zeros(capacity, np.float32)
        self.n = 0
        self.ptr = 0

    def add(self, s, a, r, s2, done) -> None:
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, float(done)
        self.ptr = (self.ptr + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, k: int, rng: np.random.Generator):
        idx = rng.integers(0, self.n, size=k)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]


def build_q_network(obs_dim: int, n_actions: int, hidden=(128, 64)) -> keras.Model:
    inp = keras.Input(shape=(obs_dim,), name="obs")
    x = inp
    for i, h in enumerate(hidden):
        x = keras.layers.Dense(h, activation="relu", name=f"dense_{i}")(x)
    out = keras.layers.Dense(n_actions, name="q_values")(x)
    return keras.Model(inp, out, name="q_network")


class DQNAgent:
    def __init__(self, config: DQNConfig, seed: Optional[int] = None):
        self.cfg = config
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            tf.random.set_seed(seed)
        self.q = build_q_network(config.obs_dim, config.n_actions, config.hidden)
        self.q_target = build_q_network(config.obs_dim, config.n_actions, config.hidden)
        self.q_target.set_weights(self.q.get_weights())
        self.opt = keras.optimizers.Adam(learning_rate=config.lr)
        self.buffer = ReplayBuffer(config.buffer_size, config.obs_dim)
        self.env_steps = 0
        self.grad_steps = 0
        self.last_loss = float("nan")
        self._sync_numpy()

    # ------------------------------------------------------------ acting
    @property
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(self.env_steps / max(c.eps_decay_steps, 1), 1.0)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def _sync_numpy(self) -> None:
        self._np_weights = [w.astype(np.float32) for w in self.q.get_weights()]

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """Fast NumPy forward pass. obs: (n, obs_dim) or (obs_dim,)."""
        x = np.atleast_2d(obs).astype(np.float32)
        w = self._np_weights
        for k in range(0, len(w) - 2, 2):
            x = np.maximum(x @ w[k] + w[k + 1], 0.0)
        return x @ w[-2] + w[-1]

    def act(self, obs: np.ndarray, epsilon: Optional[float] = None) -> int:
        eps = self.epsilon if epsilon is None else epsilon
        if self.rng.random() < eps:
            return int(self.rng.integers(0, self.cfg.n_actions))
        return int(np.argmax(self.q_values(obs)[0]))

    def act_batch(self, obs: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
        if len(obs) == 0:
            return np.zeros(0, dtype=np.int64)
        acts = np.argmax(self.q_values(obs), axis=1)
        if epsilon > 0:
            explore = self.rng.random(len(obs)) < epsilon
            acts[explore] = self.rng.integers(0, self.cfg.n_actions, size=int(explore.sum()))
        return acts

    # ---------------------------------------------------------- learning
    def remember(self, s, a, r, s2, done) -> None:
        self.buffer.add(s, a, r, s2, done)

    def observe_step(self) -> Optional[float]:
        """Call once per environment step; trains every `train_every` steps."""
        self.env_steps += 1
        if self.env_steps % self.cfg.train_every == 0 and self.buffer.n >= self.cfg.batch_size:
            return self.train_step()
        return None

    def train_step(self) -> float:
        s, a, r, s2, d = self.buffer.sample(self.cfg.batch_size, self.rng)
        loss = self._train(
            tf.constant(s), tf.constant(a), tf.constant(r), tf.constant(s2), tf.constant(d)
        )
        self.grad_steps += 1
        if self.grad_steps % self.cfg.target_update_every == 0:
            self.q_target.set_weights(self.q.get_weights())
        if self.grad_steps % self.cfg.sync_every == 0:
            self._sync_numpy()
        self.last_loss = float(loss)
        return self.last_loss

    @tf.function(reduce_retracing=True)
    def _train(self, s, a, r, s2, d):
        # Double DQN: online net picks a', target net evaluates it.
        next_a = tf.argmax(self.q(s2, training=False), axis=1, output_type=tf.int32)
        next_q = tf.gather(self.q_target(s2, training=False), next_a, batch_dims=1)
        target = r + self.cfg.gamma * (1.0 - d) * next_q
        with tf.GradientTape() as tape:
            q = tf.gather(self.q(s, training=True), a, batch_dims=1)
            loss = tf.reduce_mean(keras.losses.huber(tf.expand_dims(target, 1), tf.expand_dims(q, 1)))
        grads = tape.gradient(loss, self.q.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 10.0)
        self.opt.apply_gradients(zip(grads, self.q.trainable_variables))
        return loss

    # -------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.q.save(path)
        meta = asdict(self.cfg)
        meta["env_steps"] = self.env_steps
        with open(path + ".json", "w") as fh:
            json.dump(meta, fh, indent=2)

    @classmethod
    def load(cls, path: str, **overrides) -> "DQNAgent":
        with open(path + ".json") as fh:
            meta = json.load(fh)
        env_steps = meta.pop("env_steps", 0)
        meta["hidden"] = tuple(meta["hidden"])
        meta.update(overrides)
        agent = cls(DQNConfig(**meta))
        agent.q.set_weights(keras.models.load_model(path).get_weights())
        agent.q_target.set_weights(agent.q.get_weights())
        agent.env_steps = env_steps
        agent._sync_numpy()
        return agent


class TransitionStitcher:
    """Builds (s, a, r, s') where s' is the *same source's* next observation.

    Counterfactual mode (`counterfactual` dict passed to after_decision):
    once feedback says whether a source was malicious, the reward of *every*
    action is known, so we also store the actions we did not take. The next
    state for an untaken action is the real next state with its
    `current_action` feature patched. This lets a deployed agent keep learning
    with zero random exploration on production traffic.
    """

    def __init__(self, agent: DQNAgent, action_feature_idx: Optional[int] = None):
        self.agent = agent
        self.pending: Dict[str, tuple] = {}
        self.action_idx = action_feature_idx

    def before_decision(self, src: str, obs: np.ndarray) -> None:
        prev = self.pending.pop(src, None)
        if prev is not None:
            s, a, r, cf = prev
            self.agent.remember(s, a, r, obs, False)
            for a2, r2 in (cf or {}).items():
                s2 = obs.copy()
                if self.action_idx is not None:
                    s2[self.action_idx] = a2 / 2.0
                self.agent.remember(s, a2, r2, s2, False)

    def after_decision(self, src: str, obs: np.ndarray, action: int, reward: float,
                       counterfactual: Optional[Dict[int, float]] = None) -> None:
        self.pending[src] = (obs, action, reward, counterfactual)
        if len(self.pending) > 20_000:  # bound memory in long-running live mode
            self.flush()

    def flush(self) -> None:
        zero = np.zeros(self.agent.cfg.obs_dim, np.float32)
        for s, a, r, cf in self.pending.values():
            self.agent.remember(s, a, r, zero, True)
            for a2, r2 in (cf or {}).items():
                self.agent.remember(s, a2, r2, zero, True)
        self.pending.clear()
