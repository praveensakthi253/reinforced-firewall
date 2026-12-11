# Adaptive RL Firewall

A firewall whose rules are written, refreshed and retired by a **Deep Q-Network** instead of being hand-tuned.
It watches per-source traffic statistics every second, decides `ALLOW / RATE_LIMIT / BLOCK` for each source IP,
turns those decisions into expiring **iptables** rules, and keeps learning from feedback while it runs.
It is benchmarked head-to-head against a conventional static rule set on identical traffic.

![Security console](docs/dashboard.jpg)

To try it, run `streamlit run streamlit_app.py`. This starts the dashboard and a firewall engine on simulated
traffic; launch attacks from the Attack Lab and watch the policy detect, explain and block them.

**Stack:** Python · TensorFlow/Keras (policy network) · Gymnasium (OpenAI Gym API) · iptables · Scapy (pcap replay) · Streamlit + Altair (dashboard) · SQLite (telemetry) · pytest

## Why I built it

Static firewall rules only catch what someone has already written a threshold for: they miss slow or
distributed attacks, and thresholds tight enough to catch those start blocking legitimate traffic. I wanted to
find out whether a reinforcement-learning agent could learn the behaviour of attacks instead, keep learning
once deployed, and still be safe to run against real iptables rules.

## Results

Averaged over 5 unseen traffic seeds (1,500 ticks each), with 5% label noise in the feedback signal.
The test traffic includes two attack types the agent **never saw during training**.

| Metric (mean ± std) | Static rules | RL (frozen) | RL (online) |
|---|---|---|---|
| F1 | 0.357 ± 0.086 | 0.949 ± 0.032 | **0.997 ± 0.001** |
| Precision | 0.576 ± 0.108 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Recall | 0.266 ± 0.078 | 0.905 ± 0.059 | **0.994 ± 0.002** |
| False-positive rate | 0.053 ± 0.016 | 0.000 | 0.000 |
| Benign packets dropped (collateral) | 32.1% ± 5.0 | 0.0% | 0.0% |
| Distributed HTTP flood detected | 0% | 100% | 100% |
| Low-and-slow scan detected *(novel)* | 0% | 100% | 100% |
| DNS exfiltration detected *(novel)* | 0% | 0% | **89% ± 7** |

Single-run detail (seed 1000, 2,000 ticks; `results/eval.json`):

| | Static | RL frozen | RL online |
|---|---|---|---|
| Attack sources detected | 53/211 | 193/211 | 211/211 |
| Benign sources ever blocked or limited | 5/122 | 0/122 | 0/122 |
| Malicious packets dropped | 86.3% | 96.8% | 98.0% |
| Decision latency per flow | 0.6 µs | 14.9 µs | 14.9 µs |
| Decisions per second (1 CPU core) | 1.7 M | 67 k | 67 k |
| Mean active rules | 5.1 | 7.3 | 7.9 |

**How to read this**

- **Static rules** catch the loud attacks they were written for: SYN floods, port scans and SSH brute force.
  They miss anything that stays under a threshold, such as a botnet where each bot sends moderate traffic, or a
  slow scan. They also rate-limit a legitimate nightly backup job, which is where the 32% collateral damage
  comes from.
- **RL (frozen)** learns behavioral signatures, not thresholds. For example, it picks up the low request-size
  variance of bots and the many-short-connections pattern. It generalizes to the low-and-slow scan it was
  never trained on, but misses DNS exfiltration, which looks nothing like anything it has seen.
- **RL (online)** keeps learning while deployed and reaches about 100% detection of DNS exfiltration within
  roughly 200 ticks, with no false positives on the way.
- **Efficiency trade-off:** the neural policy costs about 15 µs per *flow decision*, not per packet, since
  decisions are made once per source per second. That is about 25× slower than threshold checks but still
  about 67k sources per second on one core, and it keeps a similarly small rule table.

| | |
|---|---|
| ![per attack](docs/per_attack.png) | ![adaptation](docs/adaptation.png) |
| ![comparison](docs/comparison.png) | ![training](docs/training_curve.png) |

---

## Architecture

```mermaid
flowchart LR
    T[Traffic<br/>simulator / pcap] -->|per-source stats<br/>every tick| F[Feature extractor<br/>23 features + history]
    F --> Q[DQN policy<br/>Keras MLP 128-64]
    Q -->|ALLOW / RATE_LIMIT / BLOCK| R[Rule engine<br/>TTL, refresh, self-heal]
    R --> B[iptables backend<br/>RLFW chain, dry-run or live]
    R -->|enforced on next tick| T
    FB[Feedback<br/>IDS / honeypot / analyst<br/>simulated: noisy labels] -->|reward| RB[Replay buffer<br/>+ counterfactual transitions]
    RB -->|online gradient steps| Q
    R --> TL[(SQLite telemetry)] --> D[Streamlit dashboard]
```

### The RL problem

| | |
|---|---|
| **Environment** | `rlfw/env.py`: a `gymnasium.Env` that passes `gymnasium.utils.env_checker`. One step is one decision for one active source IP. |
| **State** (23-dim) | packets and bytes (log), SYN ratio, handshake completion ratio, failure/RST ratio, distinct destination ports and hosts, mean size, **size coefficient of variation**, payload entropy, connection churn, destination-port class, plus per-source history (EMA of rate and failures, distinct ports ever seen, activity over the last 20 ticks, age), the **current rule** on that source, and how many peers hit the same port this tick |
| **Actions** | `ALLOW` (removes any rule), `RATE_LIMIT` (50 pps hashlimit), `BLOCK` (DROP) |
| **Reward** | Blocking an attack: +1 × severity. Rate-limiting it: +0.4 × severity. Allowing it: −1 × severity. Allowing benign traffic: +0.1. Rate-limiting it: −0.6. Blocking it: **−1.5** (false positives cost availability). Changing a rule: −0.05 (discourages flapping). |
| **Agent** | Double DQN, target network, Huber loss, gradient clipping, 100k replay buffer, ε-greedy only during offline training |

### Design decisions

1. **One shared policy per source IP.** Consecutive Gym steps belong to *different* IPs, so a naive
   `(s, a, r, s')` would link unrelated hosts. `TransitionStitcher` links each decision to the *same* IP's next
   observation, so the agent learns real consequences. For example, a block it placed shows up as
   `current_action` in that IP's next state.
2. **Safe online learning through counterfactual replay.** Random exploration on production traffic means
   randomly blocking customers. That is what happened in an earlier version: ε = 0.03 online produced a 2% FPR
   and touched 55 of 122 benign hosts. Instead, once feedback says whether a source was malicious, the reward
   of *every* action is known. The agent stores transitions for the actions it didn't take as well, so it
   learns with **zero random actions** on live traffic.
3. **Inference in NumPy, training in TensorFlow.** Keras is the source of truth for gradients. Weights are
   mirrored into NumPy every 25 updates, so a decision is two small matrix multiplications (~15 µs) with no
   TF dispatch overhead on the packet path.
4. **Self-healing rules.** Every rule has a TTL. RL rules are refreshed while a source keeps misbehaving, lifted
   when the policy changes its mind (`REMOVE`), and expire when the source goes quiet. Static rules behave like
   fail2ban bans and stay for their full ban time.
5. **iptables safety.** All rules live in a dedicated `RLFW` chain jumped to from `INPUT`, so teardown is three
   commands and existing rules are never touched. Commands are argv lists executed without a shell. Every
   address goes through `ipaddress` validation, and the tests try injection payloads. Live mode refuses to run
   unless the system is Linux, the user is root, and the iptables binary is present.

### Traffic scenarios

| Benign | Known attacks (in training) | Novel attacks (evaluation only) |
|---|---|---|
| web users (HTTPS/HTTP) | port scan | low-and-slow scan (3–8 ports per second, persistent) |
| DNS clients | SYN flood | DNS exfiltration (large, high-entropy queries) |
| SSH admins | SSH brute force | |
| nightly backup (600+ pps of 1400-byte packets) | distributed HTTP flood (8–20 bots, each below per-IP thresholds) | |
| flash crowds (legitimate 2.5–5× surges) | | |

Attackers use RFC 5737 / RFC 6598 documentation address ranges, never real hosts.

---

## Quick start

```bash
git clone https://github.com/praveensakthi253/reinforced-firewall.git && cd reinforced-firewall
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rlfw train            # ~30 s on a laptop CPU -> models/dqn.keras
python -m rlfw evaluate         # static vs RL frozen vs RL online -> results/eval.json
python -m rlfw report           # charts -> docs/*.png
python scripts/multi_seed.py    # mean ± std over 5 seeds

streamlit run streamlit_app.py  # dashboard + embedded engine -> http://localhost:8501
python -m rlfw serve            # or run the engine standalone (sim, shadow mode); dashboard attaches to it

python scripts/make_demo_pcap.py data/demo.pcap
python -m rlfw pcap data/demo.pcap   # replay real packets; prints rules + iptables commands

pytest                          # 31 tests
```

Example pcap replay output: a scanner and a SYN flood are blocked, and benign HTTPS and DNS clients are left alone.

```
tick 5   ADD 192.0.2.66  BLOCK  Q=5.06 | iptables -A RLFW -s 192.0.2.66 -m comment --comment rlfw:1 -j DROP
tick 10  ADD 203.0.113.9 BLOCK  Q=9.07 | iptables -A RLFW -s 203.0.113.9 -m comment --comment rlfw:2 -j DROP
```

### Enforcing real iptables rules (Linux)

```bash
docker build -t rl-firewall .
docker run --rm --cap-add NET_ADMIN -p 8501:8501 rl-firewall live-iptables
```

This executes rules inside the container's own network namespace. On a host, run
`sudo python -m rlfw serve --enforce`. The chain is created on start and removed on exit.

## Security console

A multi-page dashboard backed by a long-running engine service. The dashboard reads telemetry from SQLite and
sends commands back to the engine through the same database.

| Page | What it shows |
|---|---|
| **Overview** | Threats blocked, attack traffic stopped vs static rules, collateral damage, throughput, threat activity, the active incident, top talkers, an engine uptime card with pause and learning controls, and CSV export of incidents |
| **Threats & Response** | Every active rule with **why it was written** (top features vs normal traffic) and an attack-pattern tag, analyst actions (unblock as a false positive, block, release, allowlist an IP or CIDR), top talkers with Q-values, and a rule event log with the exact iptables command |
| **Attack Lab** | Launch any of 6 attacks or a legitimate flash crowd on demand, control speed and pause, and an **incident scoreboard** comparing RL vs static on every campaign (caught? how fast? any legitimate users blocked?) |
| **Model & Learning** | Online gradient steps, replay buffer, TD loss, reward, rolling F1 vs static, detection of never-seen attacks, rule-table size, and decision latency |
| **Benchmark** | The reproducible offline results below |

![Attack Lab](docs/attack_lab.jpg)

### Explainable decisions
Every rule the policy writes carries an explanation computed by **occlusion attribution**. Each of the 23 features
is replaced in turn by its value in *normal* traffic (a running mean of what the policy allows), and the drop in
`Q(action) − Q(ALLOW)` measures that feature's contribution. All 23 variants go through the network in one batch,
and explanations are computed only when a rule changes. Example from the pcap replay:

```
192.0.2.66  BLOCK  reconnaissance | SYN ratio 100% (normal 5%); sustained size variation 0.00 (normal 0.38); ...
```

### Human-in-the-loop and guardrails
- **Analyst verdicts** pin an IP, so the policy cannot silently undo a human decision, and they become training
  feedback: an unblocked false positive teaches the policy that the traffic was benign.
- **Allowlist** (IPs and CIDRs) that can never be blocked. In live mode this host's own address is added automatically.
- **Rate cap** on new rules per tick (default 50), which limits the blast radius of a misbehaving model.
- **Shadow mode** is the default: decisions are logged and rendered as iptables commands but not enforced until `--enforce`.

### Live traffic
```bash
sudo python -m rlfw serve --source live --iface en0 --honeypot-ports 23,2323,3389   # shadow mode
RLFW_EMBED=0 streamlit run streamlit_app.py                                         # second terminal
```
Packets are captured with Scapy, bucketed per source per second, and turned into the same features the simulator
produces. With no ground truth on a real network, the online learner only learns from **analyst verdicts** and
**honeypot hits**, and sources nobody has labelled teach it nothing. Capture needs root (BPF/raw sockets). The
capture logic is unit-tested with injected packets, but I have not run the live `sudo` path on a real interface
in this repo's test suite.

### Deploy a public demo (Streamlit Community Cloud)
1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app pointing at `streamlit_app.py` with Python 3.11.
3. The app starts its own engine on simulated traffic, so no other service is needed. The sidebar's "View source"
   link points to this repository; set `RLFW_REPO_URL` to point it at a fork.

TensorFlow makes the image large. If the free tier runs short on memory, the dashboard still works with an engine
running elsewhere (`RLFW_EMBED=0`).

## Project layout

```
rlfw/
  traffic.py     traffic simulator: benign profiles, known and novel attacks, on-demand campaigns
  features.py    per-source feature extraction with history
  env.py         Gymnasium environment
  rewards.py     reward function
  agent.py       Double DQN (Keras), replay buffer, transition stitching, counterfactual replay
  explain.py     occlusion attribution and attack-pattern tags
  rules.py       rule engine (TTL, self-heal, allowlist, rate cap, analyst pins) + iptables backend
  policies.py    StaticFirewall baseline, RLFirewall
  engine.py      real-time engine service: tick loop, command channel, campaign tracking
  pcap.py        packet aggregation for .pcap replay and live capture
  harness.py / metrics.py / evaluate.py / train.py / report.py / telemetry.py
streamlit_app.py dashboard entry point (embeds an engine when none is running)
dashboard/       pages, design system and SVG components
scripts/         multi-seed evaluation, demo pcap generator
tests/           31 tests: env checker, engine commands, analyst pins, guardrails, explanations,
                 live-capture path, rule engine, injection, pcap parsing, DQN sanity
```

## Limitations

- **Synthetic traffic.** The headline numbers come from a simulator I designed, so the attacks are cleaner and
  more separable than real traffic. Treat the results as evidence that the *approach* works, not as a
  production detection rate. The next step is replaying labelled public datasets such as CIC-IDS2017 or
  UNSW-NB15 through the pcap path.
- **Feedback is simulated** as ground-truth labels with 5% noise. In a real deployment the reward would come
  from delayed and partial signals: IDS alerts, honeypot hits, analyst triage, and service health. Delay is not
  modeled yet.
- **Adversarial adaptation is not modeled.** Attackers don't react to being blocked by rotating IPs, mimicking
  benign size distributions, and so on. An adversarial attacker agent would be a natural extension.
- **Per-IP granularity.** Spoofed-source floods and CIDR-level aggregation are out of scope.
- The static baseline is a reasonable hand configuration, not a tuned commercial IPS.

## Roadmap

- Replay labelled real datasets (CIC-IDS2017 / UNSW-NB15) and report per-class results
- Suricata EVE alerts as an additional, delayed feedback source
- nftables backend and eBPF/XDP fast path for BLOCK decisions
- Adversarial self-play: an attacker agent that learns to evade the firewall agent
- Rule compaction: collapse many /32 blocks into CIDR rules
