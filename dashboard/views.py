"""Dashboard pages."""
from __future__ import annotations

import ipaddress
import json
import os

import pandas as pd
import streamlit as st

from rlfw.telemetry import read_meta

from .common import (C, DB, LABELS, PATTERN_COLORS, PATTERN_ICONS, ROOT, T, action_tag, bars, card, chart,
                     cmd, donut, esc, feed, gauge, header, kpis, list_row, load_ticks, pct, pill_bars, q,
                     rolling_scores, rows_html, stats, topbar)


def _settings():
    s = st.session_state
    return s.get("refresh", 2), s.get("window", 30), s.get("history", 400)


def _fmt_pct(v, digits=1):
    return "—" if v != v else f"{v:.{digits}f}%"


# =================================================================== overview
def _page(name):
    return st.session_state.get("_pages", {}).get(name)


def _export_csv() -> bytes:
    df = q("SELECT tick AS t, kind AS event, src, action, category AS pattern, explanation AS why, "
           "ROUND(confidence,3) AS confidence, commands AS iptables FROM rule_events "
           "WHERE policy='rl' ORDER BY id DESC LIMIT 2000")
    return df.to_csv(index=False).encode()


def _uptime(meta) -> str:
    secs = max(0, int(meta.get("heartbeat", 0) - meta.get("started", meta.get("heartbeat", 0))))
    return f"{secs // 3600:02d}:{secs % 3600 // 60:02d}:{secs % 60:02d}"


def overview():
    refresh, window, history = _settings()

    @st.fragment(run_every=refresh)
    def body():
        meta = read_meta(DB)

        def actions():
            a, b = st.columns(2)
            lab = _page("lab")
            if lab is not None:
                a.page_link(lab, label="＋ Launch attack", use_container_width=True)
            b.download_button("Export incidents", _export_csv(), "rlfw-incidents.csv", "text/csv",
                               use_container_width=True, key="export")

        header("Security Overview", "Detect, explain and stop threats with a self-learning firewall.",
               meta, actions)
        rl, st_ = load_ticks(history)
        if rl is None or rl.empty:
            st.info("Waiting for the engine to produce data…")
            return
        sim = meta.get("source") != "live"
        last, last_s = rl.tail(window), st_.tail(window)
        tick = int(meta.get("tick", 0))

        new_blocks = q("SELECT COUNT(*) n FROM rule_events WHERE policy='rl' AND kind='ADD' AND tick > ?",
                       (tick - window,))
        nb = int(new_blocks.n.iloc[0]) if not new_blocks.empty else 0
        stopped, stopped_s = pct(last.mal_dropped, last.mal_pkts), pct(last_s.mal_dropped, last_s.mal_pkts)
        coll, coll_s = pct(last.benign_dropped, last.benign_pkts), pct(last_s.benign_dropped, last_s.benign_pkts)
        items = [("Threats blocked", f"{int(rl.rules.iloc[-1])}", "active",
                  f'<span class="chip">{nb}</span> new in the last {window} s', None)]
        if sim:
            items += [
                ("Attack traffic stopped", "—" if stopped != stopped else f"{stopped:.0f}", None if stopped != stopped else "%",
                 "no attack traffic right now" if stopped != stopped else
                 f'<span class="chip">{"▲" if stopped >= stopped_s else "▼"}</span> static rules: {stopped_s:.0f}%',
                 None if stopped != stopped else ("good" if stopped >= stopped_s else "bad")),
                ("Legit traffic dropped", f"{coll:.2f}", "%",
                 f'<span class="chip">{"▼" if coll <= coll_s else "▲"}</span> static rules: {coll_s:.1f}%',
                 "good" if coll <= coll_s else "bad"),
            ]
        else:
            d = pct(last.benign_dropped, last.benign_pkts)
            items += [("Would drop (shadow)", f"{d:.2f}", "%", "nothing is enforced in shadow mode", None),
                      ("Rules suppressed", f"{sum(meta.get('suppressed', {}).values())}", None,
                       "by allowlist, rate cap and analyst pins", None)]
        items.append(("Traffic", f"{(last.benign_pkts + last.mal_pkts).mean():,.0f}", "pkt/s",
                      f'<span class="chip">{int(last.sources.iloc[-1])}</span> active sources', None))
        stats(items)

        c1, c2, c3 = st.columns([2.05, 1, 1.05], gap="medium")
        with c1, card("r1-activity"):
            st.markdown("### Threat activity")
            bucket = max(10, window // 2)
            ev = q("SELECT tick FROM rule_events WHERE policy='rl' AND kind IN ('ADD','UPDATE') AND tick > ?",
                   (tick - 7 * bucket,))
            vals, labs = [], []
            for k in range(6, -1, -1):
                lo, hi = tick - (k + 1) * bucket, tick - k * bucket
                vals.append(float(((ev.tick > lo) & (ev.tick <= hi)).sum()) if not ev.empty else 0.0)
                labs.append("now" if k == 0 else f"−{(k * bucket) // 60}m{(k * bucket) % 60:02d}s"
                            if k * bucket >= 60 else f"−{k * bucket}s")
            hi_idx = max(range(len(vals)), key=lambda i: vals[i]) if any(vals) else None
            st.markdown(f'<div class="section-note">New rules every {bucket} s · hatched = quiet</div>',
                        unsafe_allow_html=True)
            pill_bars(vals, labs, hi_idx, value_fmt="{:,.0f} rules")
        with c2, card("r1-incident"):
            st.markdown("### Active incident")
            act = q("SELECT category, COUNT(*) n, MIN(created) since, SUM(hits) hits FROM active_rules "
                    "WHERE policy='rl' AND category != '' GROUP BY category ORDER BY n DESC LIMIT 1")
            if act.empty:
                st.markdown('<div class="big-green">All clear</div><div class="muted">No active threats. '
                            'The policy is watching every source, every second.</div>', unsafe_allow_html=True)
            else:
                r = act.iloc[0]
                st.markdown(f'<div class="big-green">{esc(str(r.category).capitalize())}</div>'
                            f'<div class="muted">{int(r.n)} source{"s" if r.n != 1 else ""} blocked · since t = '
                            f'{int(r.since)} s<br>{int(r.hits or 0):,} packets dropped so far</div>',
                            unsafe_allow_html=True)
            st.write("")
            thr = _page("threats")
            if thr is not None:
                st.page_link(thr, label="Respond", use_container_width=True)
        with c3, card("r1-threats"):
            st.markdown("### Active threats")
            ar = q("SELECT src, action, category, created, hits FROM active_rules WHERE policy='rl' "
                   "ORDER BY created DESC LIMIT 5")
            rows_html([list_row(PATTERN_ICONS.get(r.category, "❔"), PATTERN_COLORS.get(r.category, "#6b7280"),
                                esc(r.src), f"{esc(r.category or 'unclassified')} · since t = {int(r.created)} s",
                                mono=True) for _, r in ar.iterrows()])

        d1, d2, d3 = st.columns([1.25, 1.05, 0.95], gap="medium")
        with d1, card("r2-talkers"):
            st.markdown("### Top talkers")
            srcs = q("SELECT src, pkts, dport, rl_action FROM sources ORDER BY pkts DESC LIMIT 5")
            icon = {"BLOCK": ("⛔", "#dc2626"), "RATE_LIMIT": ("⏳", "#d97706"), "ALLOW": ("✓", "#15803d")}
            rows_html([list_row(icon.get(r.rl_action, ("•", "#6b7280"))[0], icon.get(r.rl_action, ("", "#6b7280"))[1],
                                esc(r.src), f"Sending to port <b>{int(r.dport)}</b> · {int(r.pkts):,} pkt/s",
                                action_tag(r.rl_action), mono=True) for _, r in srcs.iterrows()])
        with d2, card("r2-gauge"):
            if sim:
                st.markdown("### Attack traffic stopped")
                frac = pct(rl.mal_dropped, rl.mal_pkts) / 100
                gauge(frac, f"of attack packets · last {len(rl)} s",
                      [("Stopped", T["g700"]), ("Leaked", "#b9c0b8")])
            else:
                st.markdown("### Traffic allowed")
                frac = 1 - pct(rl.benign_dropped, rl.benign_pkts) / 100
                gauge(frac, f"of packets · last {len(rl)} s", [("Allowed", T["g700"]), ("Would drop", "#b9c0b8")])
        with d3, card("dark-engine"):
            st.markdown("### Engine uptime")
            st.markdown(f'<div class="timer">{_uptime(meta)}</div>', unsafe_allow_html=True)
            paused, online = meta.get("paused", False), meta.get("online", True)
            b1, b2 = st.columns(2)
            if b1.button("▶ Resume" if paused else "⏸ Pause", key="eng-pause", use_container_width=True):
                cmd("resume" if paused else "pause", "engine resumed" if paused else "engine paused")
            if b2.button("⏹ Freeze" if online else "🧠 Learn", key="eng-learn", type="primary",
                         use_container_width=True, help="Toggle online learning"):
                cmd("learning", "learning off" if online else "learning on", on=not online)
            st.markdown(f'<div class="muted" style="text-align:center;margin-top:8px">'
                        f'{int(rl.grad_steps.iloc[-1] or 0):,} online updates · tick {meta.get("tick_seconds", 0)} s'
                        f'</div>', unsafe_allow_html=True)

    body()


# ========================================================== threats & response
def threats():
    refresh, window, history = _settings()
    meta = read_meta(DB)
    topbar("Threats & Response", "Every rule the policy wrote, why it wrote it, and analyst controls", meta)

    with card("actions"):
        st.markdown("**Analyst actions**. Verdicts override the policy and become training feedback.")
        # Streamlit resets a selectbox whose options change, and live IPs change every tick,
        # so the picker works from a snapshot that only refreshes on demand.
        if "ip_options" not in st.session_state or st.session_state.pop("_refresh_ips", False):
            srcs = q("SELECT src FROM active_rules WHERE policy='rl' UNION SELECT src FROM sources")
            st.session_state["ip_options"] = sorted(srcs.src) if not srcs.empty else []
        c0, c1, c2, c3, c4, c5 = st.columns([0.35, 2.65, 1.3, 1.3, 1.3, 1.3])
        if c0.button("↻", help="Refresh the IP list from live traffic"):
            st.session_state["_refresh_ips"] = True
            st.rerun()
        ip = c1.selectbox("Source IP", st.session_state["ip_options"], index=None, key="ip_pick",
                          accept_new_options=True, placeholder="Pick or type an IP…",
                          label_visibility="collapsed")

        def valid():
            try:
                ipaddress.ip_address(ip or "")
                return True
            except ValueError:
                st.toast("Pick or type a valid IP address first", icon="⚠️")
                return False

        if c2.button("✅ Unblock (FP)", use_container_width=True,
                     help="False positive: lift the rule, pin the IP as benign, teach the policy") and valid():
            cmd("unblock", f"{ip} unblocked and marked benign", src=ip)
        if c3.button("⛔ Block", use_container_width=True, help="Pin a block and label the IP malicious") \
                and valid():
            cmd("block", f"{ip} blocked and marked malicious", src=ip)
        if c4.button("↩ Release", use_container_width=True, help="Remove the analyst pin") and valid():
            cmd("release", f"{ip} handed back to the policy", src=ip)
        if c5.button("➕ Allowlist", use_container_width=True, help="Never block this IP") and valid():
            cmd("allow", f"{ip} allowlisted", entry=ip, note="analyst")
        a1, a2, a3 = st.columns([3, 1.3, 3.9])
        cidr = a1.text_input("Allowlist a CIDR", placeholder="e.g. 10.0.0.0/8", label_visibility="collapsed")
        if a2.button("Add to allowlist", use_container_width=True):
            try:
                net = str(ipaddress.ip_network(cidr.strip(), strict=False))
                cmd("allow", f"{net} allowlisted", entry=net, note="analyst")
            except ValueError:
                st.toast("Enter a valid IP or CIDR, e.g. 10.0.0.0/8", icon="⚠️")

    @st.fragment(run_every=refresh)
    def body():
        rules = q("SELECT src, action, category AS pattern, explanation AS why, ROUND(confidence,3) AS confidence, "
                  "hits, created, expires FROM active_rules WHERE policy='rl' ORDER BY created DESC")
        tick = read_meta(DB).get("tick", 0)
        with card("rules"):
            st.subheader(f"Active rules ({len(rules)})")
            if rules.empty:
                st.markdown('<div class="empty">No active rules.</div>', unsafe_allow_html=True)
            else:
                rules["expires in"] = (rules.expires - tick).clip(lower=0).astype(str) + " s"
                st.dataframe(
                    rules.drop(columns=["created", "expires"]), hide_index=True, use_container_width=True,
                    column_config={
                        "why": st.column_config.TextColumn("why (top factors vs normal traffic)", width="large"),
                        "confidence": st.column_config.ProgressColumn("Q-margin", min_value=0, max_value=5,
                                                                      format="%.2f"),
                        "hits": st.column_config.NumberColumn("packets dropped", format="%d"),
                    })

        left, right = st.columns([3, 2], gap="medium")
        with left, card("talkers"):
            st.subheader("Top talkers right now")
            src = q("SELECT src, pkts, dport, ports, q_allow, q_rate, q_block, rl_action, static_action, label "
                    "FROM sources ORDER BY pkts DESC LIMIT 25")
            if not src.empty:
                if src.label.isna().all():
                    src = src.drop(columns=["label"])
                st.dataframe(src, hide_index=True, use_container_width=True, column_config={
                    "pkts": st.column_config.NumberColumn("pkt/s", format="%d"),
                    "ports": st.column_config.NumberColumn("dst ports"),
                    "q_allow": st.column_config.NumberColumn("Q allow", format="%.2f"),
                    "q_rate": st.column_config.NumberColumn("Q limit", format="%.2f"),
                    "q_block": st.column_config.NumberColumn("Q block", format="%.2f"),
                    "rl_action": "RL", "static_action": "static",
                    "label": st.column_config.TextColumn("ground truth (sim)"),
                })
        with right, card("allow"):
            st.subheader("Allowlist & guardrails")
            al = q("SELECT entry, note FROM allowlist")
            if al.empty:
                st.markdown('<div class="empty">Allowlist is empty.</div>', unsafe_allow_html=True)
            else:
                for _, r in al.iterrows():
                    x1, x2 = st.columns([4, 1])
                    x1.markdown(f"`{r.entry}` · {r.note}")
                    if x2.button("remove", key=f"rm-{r.entry}"):
                        cmd("disallow", f"{r.entry} removed", entry=r.entry)
            sup = read_meta(DB).get("suppressed", {})
            st.caption(f"Blocked by guardrails: allowlist {sup.get('allowlist', 0)} · "
                       f"rate cap {sup.get('rate_cap', 0)} · analyst pins {sup.get('analyst_pin', 0)}")
            st.subheader("Recent actions")
            cm = q("SELECT kind, status, result FROM commands ORDER BY id DESC LIMIT 6")
            if cm.empty:
                st.markdown('<div class="empty">No commands yet.</div>', unsafe_allow_html=True)
            else:
                st.dataframe(cm, hide_index=True, use_container_width=True)

        with card("log"):
            st.subheader("Rule event log")
            ev = q("SELECT tick AS t, kind AS event, src, action, category AS pattern, ROUND(confidence,3) AS confidence, "
                   "explanation AS why, commands AS iptables FROM rule_events WHERE policy='rl' "
                   "ORDER BY id DESC LIMIT 300")
            st.dataframe(ev, hide_index=True, use_container_width=True, height=320,
                         column_config={"iptables": st.column_config.TextColumn("iptables command", width="large"),
                                        "why": st.column_config.TextColumn(width="medium")})

    body()


# ================================================================ attack lab
SCENARIOS = [
    ("port_scan", "🔭", "Port scan", "100–250 SYNs/s across hundreds of ports", "known"),
    ("syn_flood", "🌊", "SYN flood", "1.5–5k half-open connections per second", "known"),
    ("ssh_bruteforce", "🔑", "SSH brute force", "Rapid logins, ~90% auth failures", "known"),
    ("http_flood", "🤖", "Botnet HTTP flood", "8–20 bots, each under per-IP limits", "known"),
    ("low_and_slow_scan", "🐢", "Low-and-slow scan", "3–8 ports/s, persistent, stealthy", "novel"),
    ("dns_exfiltration", "📤", "DNS exfiltration", "Large high-entropy DNS queries", "novel"),
    ("flash_crowd", "🎉", "Flash crowd (legit)", "Real users surge 2.5–5×: should NOT be blocked", "benign"),
]


def attack_lab():
    refresh, window, history = _settings()
    meta = read_meta(DB)
    topbar("Attack Lab", "Launch attacks on demand and watch the policy respond", meta)
    if meta.get("source") == "live":
        st.warning("The engine is running on live traffic. Attack injection is only available in simulation mode.")
        return

    st.markdown('<div class="section-note">Known = seen during training. <b>Novel</b> = never seen; '
                'the online learner has to adapt. Flash crowd is legitimate traffic and checks for false positives.</div>',
                unsafe_allow_html=True)
    cols = st.columns(4)
    for i, (kind, icon, name, desc, tag) in enumerate(SCENARIOS):
        with cols[i % 4], card(f"scn-{kind}"):
            color = {"known": T["g700"], "novel": "#6d5bd0", "benign": T["g500"]}[tag]
            st.markdown(f"**{icon} {name}** &nbsp;<span class='badge' style='--c:{color}'>{tag}</span>",
                        unsafe_allow_html=True)
            st.caption(desc)
            if st.button("Launch", key=f"go-{kind}", use_container_width=True, type="primary"):
                cmd("inject", f"{name} launched", kind=kind)

    with card("controls"):
        e1, e2, e3, e4 = st.columns([1, 1, 2, 2])
        paused = meta.get("paused", False)
        if e1.button("▶ Resume" if paused else "⏸ Pause", use_container_width=True):
            cmd("resume" if paused else "pause", "resumed" if paused else "paused")
        online = meta.get("online", True)
        if e2.button("🧠 Learning: ON" if online else "🧠 Learning: OFF", use_container_width=True,
                     help="Toggle online learning"):
            cmd("learning", f"online learning {'off' if online else 'on'}", on=not online)
        speed = e3.select_slider("Simulation speed", options=[2.0, 1.0, 0.5, 0.25, 0.1],
                                 value=meta.get("tick_seconds", 0.5) if meta.get("tick_seconds") in
                                 [2.0, 1.0, 0.5, 0.25, 0.1] else 0.5,
                                 format_func=lambda v: f"{1 / v:g}× ticks/s")
        if speed != meta.get("tick_seconds"):
            cmd("speed", f"speed set to {1 / speed:g} ticks/s", seconds=speed)
        e4.caption("Each tick is one simulated second of traffic. Auto-generated background attacks also "
                   "appear at random, just like a real network.")

    @st.fragment(run_every=refresh)
    def scoreboard():
        with card("scoreboard"):
            st.subheader("Incident scoreboard")
            st.markdown('<div class="section-note">Ground truth from the simulator: which firewall caught each '
                        'campaign and how fast.</div>', unsafe_allow_html=True)
            cp = q("SELECT * FROM campaigns ORDER BY id DESC LIMIT 30")
            if cp.empty:
                st.markdown('<div class="empty">No campaigns yet. Launch one above.</div>', unsafe_allow_html=True)
                return
            tick = read_meta(DB).get("tick", 0)

            def verdict(blocked, n, first, seen, benign):
                if benign:
                    return "✅ no legit users blocked" if blocked == 0 else f"⚠️ {blocked}/{n} legit users blocked"
                if not blocked:
                    return "❌ missed"
                ttm = (first - seen) if seen is not None and first is not None else None
                return f"✅ {blocked}/{n} blocked" + (f" in {int(ttm)} s" if ttm is not None else "")

            rows = []
            for _, c in cp.iterrows():
                benign = c.kind == "flash_crowd"
                seen = None if pd.isna(c.first_seen) else c.first_seen
                rows.append({
                    "#": int(c.id),
                    "scenario": LABELS.get(c.kind, c.kind),
                    "origin": "you" if c.injected else "background",
                    "status": "active" if c.end > tick else "ended",
                    "sources": int(c.n),
                    "RL firewall": verdict(int(c.rl_blocked), int(c.n),
                                           None if pd.isna(c.rl_first_block) else c.rl_first_block, seen, benign),
                    "Static rules": verdict(int(c.static_blocked), int(c.n),
                                            None if pd.isna(c.static_first_block) else c.static_first_block, seen, benign),
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    scoreboard()


# ============================================================ model & learning
def model_page():
    refresh, window, history = _settings()

    @st.fragment(run_every=refresh)
    def body():
        meta = read_meta(DB)
        topbar("Model & Learning", "Double DQN policy · counterfactual online learning", meta)
        rl, st_ = load_ticks(history)
        if rl is None or rl.empty:
            st.info("Waiting for data…")
            return
        sim = meta.get("source") != "live"
        loss = rl.loss.dropna()
        items = [
            ("Gradient steps (online)", f"{int(rl.grad_steps.iloc[-1] or 0):,}", None, None),
            ("Replay buffer", f"{int(rl.buffer.iloc[-1] or 0):,}", "transitions", None),
            ("TD loss", f"{loss.iloc[-1]:.4f}" if not loss.empty else "—", None, None),
            ("Mean reward", f"{rl.reward.tail(window).mean():.3f}", f"last {window} s", None),
            ("Analyst labels", f"{meta.get('analyst_labels', 0)}", "human feedback", None),
        ]
        if sim:
            rs, ss = rolling_scores(rl, window), rolling_scores(st_, window)
            items.insert(0, ("Rolling F1", f"{rs.f1.iloc[-1]:.3f}", f"static: {ss.f1.iloc[-1]:.3f}",
                             "good" if rs.f1.iloc[-1] >= ss.f1.iloc[-1] else "bad"))
        kpis(items)
        if sim:
            a, b = st.columns(2, gap="large")
            with a, card("m1"):
                st.subheader("Detection quality (rolling F1)")
                chart(pd.DataFrame({"tick": rl.tick, "RL firewall": rs.f1, "Static rules": ss.f1}).set_index("tick"),
                      {"RL firewall": C["rl"], "Static rules": C["static"]}, y_title="F1")
            with b, card("m2"):
                st.subheader("Never-seen attacks detected")
                chart(pd.DataFrame({"tick": rl.tick, "RL firewall": rs.novel_detection,
                                    "Static rules": ss.novel_detection}).set_index("tick"),
                      {"RL firewall": C["rl"], "Static rules": C["static"]}, y_title="share flagged",
                      y_format=".0%")
        a, b = st.columns(2, gap="large")
        with a, card("m3"):
            st.subheader("Reward per decision")
            chart(pd.DataFrame({"tick": rl.tick, "reward": rl.reward.rolling(window, min_periods=1).mean()})
                  .set_index("tick"), {"reward": C["warn"]}, y_title="mean reward")
        with b, card("m4"):
            st.subheader("TD loss")
            chart(pd.DataFrame({"tick": rl.tick, "loss": rl.loss.rolling(window, min_periods=1).mean()})
                  .set_index("tick"), {"loss": C["accent"]}, y_title="Huber loss", y_format=".4f")
        a, b = st.columns(2, gap="large")
        with a, card("m5"):
            st.subheader("Rule table size")
            chart(pd.DataFrame({"tick": rl.tick, "RL firewall": rl.rules, "Static rules": st_.rules})
                  .set_index("tick"), {"RL firewall": C["rl"], "Static rules": C["static"]},
                  y_title="active rules", y_format=",.0f")
        with b, card("m6"):
            st.subheader("Decision latency")
            chart(pd.DataFrame({"tick": rl.tick, "RL firewall": rl.latency_us, "Static rules": st_.latency_us})
                  .set_index("tick"), {"RL firewall": C["rl"], "Static rules": C["static"]},
                  y_title="µs per source", y_format=".1f")
        with st.expander("How the model works"):
            st.markdown("""
- **State (23 features per source IP, per second):** rates, SYN/handshake/failure ratios, port & host fan-out,
  packet-size variation, payload entropy, plus history: sustained rate, distinct ports ever probed,
  persistence, the current rule on that IP, and how many peers hit the same port.
- **Actions:** `ALLOW`, `RATE_LIMIT` (50 pkt/s hashlimit), `BLOCK` (DROP). Every rule carries a TTL.
- **Reward:** +1 × severity for blocking attacks, −1.5 for blocking legitimate users, −0.05 for changing a
  rule (anti-flapping).
- **Network:** Double DQN, MLP 128→64, target network, Huber loss. Inference is mirrored into NumPy (~15 µs).
- **Online learning without exploration:** once feedback arrives (simulator labels, honeypot hits or analyst
  verdicts), the reward of *every* action is known, so counterfactual transitions are replayed and no random
  actions are ever taken on live traffic.
- **Explanations:** occlusion attribution against a running baseline of normal traffic.
""")

    body()


# ================================================================= benchmark
def benchmark():
    meta = read_meta(DB)
    topbar("Offline Benchmark", "Static rules vs RL on identical traffic, reproducible from the CLI", meta)
    ms = os.path.join(ROOT, "results", "multi_seed.json")
    ev_path = os.path.join(ROOT, "results", "eval.json")
    if os.path.exists(ms):
        m = json.load(open(ms))["mean_std"]
        f = {p: m[p]["f1"][0] for p in m}
        kpis([
            ("F1 · RL online", f"{f['rl_online']:.3f}", "keeps learning in deployment", None),
            ("F1 · static rules", f"{f['static']:.3f}", "hand-tuned thresholds", "bad"),
            ("F1 · RL frozen", f"{f['rl_frozen']:.3f}", "no learning after training", None),
            ("DNS exfil caught", f"{m['rl_online']['dns_exfiltration'][0]:.0%}",
             f"never seen in training · static {m['static']['dns_exfiltration'][0]:.0%}", "good"),
            ("Legit traffic dropped", f"{m['rl_online']['benign_pkts_dropped_pct'][0]:.1f}%",
             f"static rules: {m['static']['benign_pkts_dropped_pct'][0]:.1f}%", "good"),
        ])
        st.caption("Mean over 5 unseen traffic seeds · `python scripts/multi_seed.py`")
    if os.path.exists(ev_path):
        ev = json.load(open(ev_path))
        summ = pd.DataFrame(ev["summary"]).set_index("policy")
        with card("bench-bars"):
            st.subheader("Detection rate by traffic type")
            by = pd.DataFrame({p: s["detection_rate_by_label"] for p, s in zip(summ.index, ev["summary"])})
            by.index = [LABELS.get(i, i.replace("_", " ")) for i in by.index]
            bars(by, {"static": C["static"], "rl_frozen": C["accent"], "rl_online": C["rl"]}, y_title="flagged")
        with card("bench-table"):
            st.subheader("Full results (seed 1000, 2,000 s of traffic)")
            st.dataframe(summ.drop(columns=["detection_rate_by_label"]).T.astype(str), use_container_width=True)
    else:
        st.info("Run `python -m rlfw evaluate` to produce benchmark results.")
    hist = os.path.join(ROOT, "results", "train_history.json")
    if os.path.exists(hist):
        with card("bench-train"):
            st.subheader("Training curve")
            h = pd.DataFrame(json.load(open(hist))).set_index("episode")
            chart(h[["f1", "fpr", "epsilon"]], {"f1": C["rl"], "fpr": C["bad"], "epsilon": C["muted"]},
                  x="episode", y_title="")
