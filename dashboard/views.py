"""Dashboard pages."""
from __future__ import annotations

import ipaddress
import json
import os

import pandas as pd
import streamlit as st

from rlfw.telemetry import read_meta

from .common import (C, DB, LABELS, PATTERN_COLORS, PATTERN_ICON, ROOT, T, action_tag, bars, card, card_title,
                     chart, cmd, esc, gauge, header, html_list, icon, list_item, load_ticks, meter, pattern, pct,
                     pill_bars, q, rolling_scores, stats, table)


def _settings():
    s = st.session_state
    return s.get("refresh", 2), s.get("window", 30), s.get("history", 400)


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


def _export_button(key: str):
    st.download_button("Export CSV", _export_csv(), "rlfw-incidents.csv", "text/csv",
                       icon=":material/download:", use_container_width=True, key=key)


# =================================================================== overview
def overview():
    refresh, window, history = _settings()

    @st.fragment(run_every=refresh)
    def body():
        meta = read_meta(DB)

        def actions():
            a, b = st.columns(2)
            lab = _page("lab")
            if lab is not None:
                a.page_link(lab, label="Launch attack", icon=":material/bolt:", use_container_width=True)
            with b:
                _export_button("export-overview")

        header("Security overview", "Detect, explain and stop threats with a self-learning firewall.", meta, actions)
        rl, st_ = load_ticks(history)
        if rl is None or rl.empty:
            st.info("Waiting for the engine to produce data…")
            return
        sim = meta.get("source") != "live"
        last, last_s = rl.tail(window), st_.tail(window)
        tick = int(meta.get("tick", 0))

        nb = q("SELECT COUNT(*) n FROM rule_events WHERE policy='rl' AND kind='ADD' AND tick > ?", (tick - window,))
        nb = int(nb.n.iloc[0]) if not nb.empty else 0
        stopped, stopped_s = pct(last.mal_dropped, last.mal_pkts), pct(last_s.mal_dropped, last_s.mal_pkts)
        coll, coll_s = pct(last.benign_dropped, last.benign_pkts), pct(last_s.benign_dropped, last_s.benign_pkts)
        items = [("Threats blocked", f"{int(rl.rules.iloc[-1])}", "active", f"{nb} new in the last {window} s", None)]
        if sim:
            if stopped != stopped:
                items.append(("Attack traffic stopped", "—", None, "No attack traffic in this window", None))
            else:
                items.append(("Attack traffic stopped", f"{stopped:.0f}", "%", f"Static rules: {stopped_s:.0f}%",
                              "good" if stopped >= stopped_s else "bad"))
            items.append(("Legitimate traffic dropped", f"{coll:.2f}", "%", f"Static rules: {coll_s:.1f}%",
                          "good" if coll <= coll_s else "bad"))
        else:
            items.append(("Would drop (shadow)", f"{pct(last.benign_dropped, last.benign_pkts):.2f}", "%",
                          "Nothing is enforced in shadow mode", None))
            items.append(("Suppressed by guardrails", f"{sum(meta.get('suppressed', {}).values())}", None,
                          "Allowlist, rate cap, analyst pins", None))
        items.append(("Throughput", f"{(last.benign_pkts + last.mal_pkts).mean():,.0f}", "pkt/s",
                      f"{int(last.sources.iloc[-1])} active sources", None))
        stats(items)

        c1, c2, c3 = st.columns([2.05, 1, 1.05], gap="medium")
        with c1, card("r1-activity"):
            bucket = max(10, window // 2)
            card_title("Threat activity", f"New rules per {bucket} s")
            ev = q("SELECT tick FROM rule_events WHERE policy='rl' AND kind IN ('ADD','UPDATE') AND tick > ?",
                   (tick - 7 * bucket,))
            vals, labs = [], []
            for k in range(6, -1, -1):
                lo, hi = tick - (k + 1) * bucket, tick - k * bucket
                vals.append(float(((ev.tick > lo) & (ev.tick <= hi)).sum()) if not ev.empty else 0.0)
                s = k * bucket
                labs.append("Now" if k == 0 else (f"−{s // 60}m {s % 60:02d}s" if s >= 60 else f"−{s}s"))
            hi_idx = max(range(len(vals)), key=lambda i: vals[i]) if any(vals) else None
            pill_bars(vals, labs, hi_idx, value_fmt="{:,.0f} rules")
        with c2, card("r1-incident"):
            card_title("Active incident")
            act = q("SELECT category, COUNT(*) n, MIN(created) since, SUM(hits) hits FROM active_rules "
                    "WHERE policy='rl' AND category != '' GROUP BY category ORDER BY n DESC LIMIT 1")
            if act.empty:
                st.markdown('<div class="big">All clear</div><div class="muted">No active threats. Every source is '
                            're-evaluated each second.</div>', unsafe_allow_html=True)
            else:
                r = act.iloc[0]
                name = str(r.category)
                st.markdown(f'<div class="big">{esc(name[:1].upper() + name[1:])}</div>'
                            f'<div class="muted">{int(r.n)} source{"s" if r.n != 1 else ""} blocked since '
                            f't = {int(r.since)} s<br>{int(r.hits or 0):,} packets dropped</div>',
                            unsafe_allow_html=True)
            st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)
            thr = _page("threats")
            if thr is not None:
                st.page_link(thr, label="Respond", icon=":material/arrow_forward:", use_container_width=True)
        with c3, card("r1-threats"):
            card_title("Active threats", "Newest first")
            ar = q("SELECT src, category, created, hits FROM active_rules WHERE policy='rl' "
                   "ORDER BY created DESC LIMIT 5")
            html_list([list_item(PATTERN_ICON.get(r.category, "unknown"), PATTERN_COLORS.get(r.category, "#64748b"),
                                 esc(r.src), f"{esc((r.category or 'unclassified').capitalize())} · "
                                 f"since t = {int(r.created)} s", mono=True)
                       for _, r in ar.iterrows()], empty="No active threats")

        d1, d2, d3 = st.columns([1.25, 1.05, 0.95], gap="medium")
        with d1, card("r2-talkers"):
            card_title("Top talkers", "By packets per second")
            srcs = q("SELECT src, pkts, dport, rl_action FROM sources ORDER BY pkts DESC LIMIT 4")
            ic = {"BLOCK": ("block", T["red"]), "RATE_LIMIT": ("clock", T["amber"]), "ALLOW": ("check", T["g600"])}
            html_list([list_item(*ic.get(r.rl_action, ("unknown", "#64748b")), esc(r.src),
                                 f"Port <b>{int(r.dport)}</b> · {int(r.pkts):,} pkt/s", action_tag(r.rl_action),
                                 mono=True) for _, r in srcs.iterrows()], empty="No traffic yet")
        with d2, card("r2-gauge"):
            if sim:
                card_title("Attack traffic stopped", f"Last {len(rl)} s")
                gauge(pct(rl.mal_dropped, rl.mal_pkts) / 100, "of attack packets dropped",
                      [("Stopped", T["g700"]), ("Leaked", "#c9d0c8")])
            else:
                card_title("Traffic allowed", f"Last {len(rl)} s")
                gauge(1 - pct(rl.benign_dropped, rl.benign_pkts) / 100, "of packets allowed",
                      [("Allowed", T["g700"]), ("Would drop", "#c9d0c8")])
        with d3, card("dark-engine"):
            card_title("Engine uptime", f"Tick {meta.get('tick_seconds', 0)} s")
            st.markdown(f'<div class="timer">{_uptime(meta)}</div>', unsafe_allow_html=True)
            paused, online = meta.get("paused", False), meta.get("online", True)
            b1, b2 = st.columns(2)
            if b1.button("Resume" if paused else "Pause", key="eng-pause", use_container_width=True,
                         icon=":material/play_arrow:" if paused else ":material/pause:"):
                cmd("resume" if paused else "pause", "Engine resumed" if paused else "Engine paused")
            if b2.button("Freeze" if online else "Learn", key="eng-learn", type="primary", use_container_width=True,
                         icon=":material/ac_unit:" if online else ":material/school:",
                         help="Toggle online learning"):
                cmd("learning", "Online learning off" if online else "Online learning on", on=not online)
            st.markdown(f'<div class="dark-foot">{int(rl.grad_steps.iloc[-1] or 0):,} online model updates</div>',
                        unsafe_allow_html=True)

    body()


# ========================================================== threats & response
def threats():
    refresh, window, history = _settings()
    meta = read_meta(DB)

    def actions():
        _export_button("export-threats")

    header("Threats & response", "Every rule the policy wrote, why it wrote it, and analyst controls.", meta, actions)

    with card("actions"):
        card_title("Analyst actions", "Verdicts override the policy and become training feedback")
        # Streamlit resets a selectbox whose options change, and live IPs change every tick,
        # so the picker works from a snapshot that only refreshes on demand.
        if "ip_options" not in st.session_state or st.session_state.pop("_refresh_ips", False):
            srcs = q("SELECT src FROM active_rules WHERE policy='rl' UNION SELECT src FROM sources")
            st.session_state["ip_options"] = sorted(srcs.src) if not srcs.empty else []
        c0, c1, c2, c3, c4, c5 = st.columns([0.42, 2.6, 1.3, 1.1, 1.15, 1.2], vertical_alignment="center")
        if c0.button("", icon=":material/refresh:", help="Refresh the IP list from live traffic", key="ip-refresh"):
            st.session_state["_refresh_ips"] = True
            st.rerun()
        ip = c1.selectbox("Source IP", st.session_state["ip_options"], index=None, key="ip_pick",
                          accept_new_options=True, placeholder="Select or type an IP address",
                          label_visibility="collapsed")

        def valid():
            try:
                ipaddress.ip_address(ip or "")
                return True
            except ValueError:
                st.toast("Select or type a valid IP address first", icon=":material/warning:")
                return False

        if c2.button("Unblock", icon=":material/lock_open:", use_container_width=True,
                     help="False positive: lift the rule, pin the IP as benign, teach the policy") and valid():
            cmd("unblock", f"{ip} unblocked and marked benign", src=ip)
        if c3.button("Block", icon=":material/block:", use_container_width=True,
                     help="Pin a block and label the IP malicious") and valid():
            cmd("block", f"{ip} blocked and marked malicious", src=ip)
        if c4.button("Release", icon=":material/undo:", use_container_width=True,
                     help="Remove the analyst pin and hand the IP back to the policy") and valid():
            cmd("release", f"{ip} handed back to the policy", src=ip)
        if c5.button("Allowlist", icon=":material/verified_user:", use_container_width=True,
                     help="Never block this IP") and valid():
            cmd("allow", f"{ip} allowlisted", entry=ip, note="analyst")
        a1, a2, _ = st.columns([3.02, 1.3, 3.45], vertical_alignment="center")
        cidr = a1.text_input("Allowlist a network", placeholder="Allowlist a network, e.g. 10.0.0.0/8",
                             label_visibility="collapsed")
        if a2.button("Add network", icon=":material/add:", use_container_width=True):
            try:
                net = str(ipaddress.ip_network(cidr.strip(), strict=False))
                cmd("allow", f"{net} allowlisted", entry=net, note="analyst")
            except ValueError:
                st.toast("Enter a valid IP or CIDR, e.g. 10.0.0.0/8", icon=":material/warning:")

    @st.fragment(run_every=refresh)
    def body():
        tick = read_meta(DB).get("tick", 0)
        rules = q("SELECT src, action, category, explanation, confidence, hits, expires FROM active_rules "
                  "WHERE policy='rl' ORDER BY created DESC LIMIT 60")
        with card("rules"):
            card_title(f"Active rules · {len(rules)}", "Why = top features compared with normal traffic")
            table([{
                "src": esc(r.src), "action": action_tag(r.action), "pattern": pattern(r.category),
                "why": esc(r.explanation or r.get("reason", "") or "—"),
                "conf": meter(float(r.confidence or 0), 5.0),
                "hits": f"{int(r.hits or 0):,}", "exp": f"{max(0, int(r.expires - tick))} s",
            } for _, r in rules.iterrows()], [
                ("src", "Source", "mono"), ("action", "Action", ""), ("pattern", "Pattern", ""),
                ("why", "Why", "why"), ("conf", "Q-margin", ""), ("hits", "Dropped", "num"),
                ("exp", "Expires", "num muted"),
            ], max_height=440, empty="No active rules")

        left, right = st.columns([1.75, 1], gap="medium")
        with left, card("talkers"):
            card_title("Top talkers", "Q-values per action from the policy network")
            src = q("SELECT src, pkts, dport, ports, q_allow, q_rate, q_block, rl_action, static_action, label "
                    "FROM sources ORDER BY pkts DESC LIMIT 15")
            sim = not src.empty and src.label.notna().any()
            cols = [("src", "Source", "mono"), ("pkts", "pkt/s", "num"), ("dport", "Port", "num"),
                    ("q", "Q allow / limit / block", "num mono"), ("rl", "RL", ""), ("st", "Static", "")]
            if sim:
                cols.append(("truth", "Ground truth", "muted"))
            table([{
                "src": esc(r.src), "pkts": f"{int(r.pkts):,}", "dport": int(r.dport),
                "q": f"{r.q_allow:.2f} / {r.q_rate:.2f} / {r.q_block:.2f}",
                "rl": action_tag(r.rl_action), "st": action_tag(r.static_action),
                "truth": esc(LABELS.get(r.label, (r.label or "").replace("_", " "))),
            } for _, r in src.iterrows()], cols, max_height=420, empty="No traffic yet")
        with right, card("allow"):
            card_title("Allowlist & guardrails")
            al = q("SELECT entry, note FROM allowlist")
            if al.empty:
                st.markdown('<div class="empty">The allowlist is empty.</div>', unsafe_allow_html=True)
            for _, r in al.iterrows():
                x1, x2 = st.columns([4, 1.3], vertical_alignment="center")
                x1.markdown(f'<span class="mono" style="font-size:13px">{esc(r.entry)}</span> '
                            f'<span class="muted">· {esc(r.note)}</span>', unsafe_allow_html=True)
                if x2.button("Remove", key=f"rm-{r.entry}", use_container_width=True):
                    cmd("disallow", f"{r.entry} removed", entry=r.entry)
            sup = read_meta(DB).get("suppressed", {})
            st.markdown(f'<div class="note">Decisions stopped by guardrails: allowlist <b>{sup.get("allowlist", 0)}</b>'
                        f' · rate cap <b>{sup.get("rate_cap", 0)}</b> · analyst pins <b>{sup.get("analyst_pin", 0)}</b>'
                        f'</div>', unsafe_allow_html=True)
            card_title("Recent actions")
            cm = q("SELECT kind, status, result FROM commands ORDER BY id DESC LIMIT 6")
            html_list([list_item("check" if r.status == "done" else "unknown",
                                 T["g600"] if r.status == "done" else T["red"],
                                 esc(r.kind.capitalize()), esc(r.result or r.status)) for _, r in cm.iterrows()],
                      empty="No actions yet")

        with card("log"):
            card_title("Rule event log", "Exact iptables command for every change")
            ev = q("SELECT tick, kind, src, action, category, commands FROM rule_events WHERE policy='rl' "
                   "ORDER BY id DESC LIMIT 200")
            table([{
                "t": f"{int(r.tick):,}", "kind": esc(r.kind.capitalize()), "src": esc(r.src),
                "action": action_tag(r.action), "pattern": pattern(r.category) if r.category else "",
                "cmd": esc((r.commands or "").replace("\n", "  ⏎  ")),
            } for _, r in ev.iterrows()], [
                ("t", "t (s)", "num muted"), ("kind", "Event", "nowrap"), ("src", "Source", "mono"),
                ("action", "Action", ""), ("pattern", "Pattern", ""), ("cmd", "iptables", "mono cmd"),
            ], max_height=380, empty="No rule changes yet")

    body()


# ================================================================ attack lab
SCENARIOS = [
    ("port_scan", "recon", "Port scan", "100–250 SYNs per second across hundreds of ports.", "Known"),
    ("syn_flood", "flood", "SYN flood", "1,500–5,000 half-open connections per second.", "Known"),
    ("ssh_bruteforce", "key", "SSH brute force", "Rapid login attempts, ~90% authentication failures.", "Known"),
    ("http_flood", "bot", "Botnet HTTP flood", "8–20 bots, each staying under per-IP thresholds.", "Known"),
    ("low_and_slow_scan", "slow", "Low-and-slow scan", "3–8 ports per second, persistent and quiet.", "Novel"),
    ("dns_exfiltration", "exfil", "DNS exfiltration", "Large, high-entropy DNS queries leaving the network.", "Novel"),
    ("flash_crowd", "users", "Flash crowd", "Legitimate 2.5–5× traffic surge. Should not be blocked.", "Benign"),
]
TAG_CLS = {"Known": "muted", "Novel": "violet", "Benign": "allow"}
TAG_COLOR = {"Known": T["g700"], "Novel": "#6d28d9", "Benign": T["g600"]}


def attack_lab():
    refresh, window, history = _settings()
    meta = read_meta(DB)
    header("Attack lab", "Launch attacks on demand and compare how each firewall responds.", meta)
    if meta.get("source") == "live":
        st.warning("The engine is running on live traffic. Attack injection is only available in simulation mode.")
        return
    st.markdown('<div class="note" style="margin:18px 0 12px"><b>Known</b> attacks were in the training data. '
                '<b>Novel</b> attacks were not, so the online learner has to adapt. The flash crowd is legitimate '
                'traffic and tests for false positives.</div>', unsafe_allow_html=True)
    cols = st.columns(4, gap="medium")
    for i, (kind, ic, name, desc, tag) in enumerate(SCENARIOS):
        with cols[i % 4], card(f"scn-{kind}"):
            st.markdown(f'<div class="scn"><div class="ic" style="--c:{TAG_COLOR[tag]}">{icon(ic, 18)}</div>'
                        f'<div><div class="n">{esc(name)}</div><span class="tag {TAG_CLS[tag]}">{tag}</span></div></div>'
                        f'<div class="scn-d">{esc(desc)}</div>', unsafe_allow_html=True)
            if st.button("Launch", key=f"go-{kind}", use_container_width=True, type="primary",
                         icon=":material/play_arrow:"):
                cmd("inject", f"{name} launched", kind=kind)
    with cols[3], card("scn-controls"):
        card_title("Simulation")
        paused, online = meta.get("paused", False), meta.get("online", True)
        if st.button("Resume simulation" if paused else "Pause simulation", use_container_width=True, key="lab-pause",
                     icon=":material/play_arrow:" if paused else ":material/pause:"):
            cmd("resume" if paused else "pause", "Resumed" if paused else "Paused")
        if st.button("Freeze learning" if online else "Resume learning", use_container_width=True, key="lab-learn",
                     icon=":material/ac_unit:" if online else ":material/school:",
                     help="Toggle online learning"):
            cmd("learning", f"Online learning {'off' if online else 'on'}", on=not online)
        opts = [2.0, 1.0, 0.5, 0.25, 0.1]
        cur = meta.get("tick_seconds", 0.5)
        speed = st.select_slider("Speed", options=opts, value=cur if cur in opts else 0.5,
                                 format_func=lambda v: f"{1 / v:g} ticks/s", key="lab-speed")
        if speed != cur:
            cmd("speed", f"Speed set to {1 / speed:g} ticks/s", seconds=speed)

    @st.fragment(run_every=refresh)
    def scoreboard():
        with card("scoreboard"):
            card_title("Incident scoreboard", "Ground truth from the simulator: who caught each campaign, and how fast")
            cp = q("SELECT * FROM campaigns ORDER BY id DESC LIMIT 30")
            tick = read_meta(DB).get("tick", 0)

            def verdict(blocked, n, first, seen, benign):
                if benign:
                    if blocked == 0:
                        return f'<span class="verdict ok">{icon("check", 15)}No legitimate users blocked</span>'
                    return (f'<span class="verdict warn">{icon("unknown", 15)}{blocked} of {n} legitimate users '
                            f'blocked</span>')
                if not blocked:
                    return f'<span class="verdict miss">{icon("block", 15)}Missed</span>'
                ttm = "" if seen is None or first is None else f" <small>in {int(first - seen)} s</small>"
                return f'<span class="verdict ok">{icon("check", 15)}{blocked} of {n} blocked{ttm}</span>'

            def nn(v):
                return None if pd.isna(v) else v

            table([{
                "id": int(c.id), "scn": esc(LABELS.get(c.kind, c.kind)),
                "origin": '<span class="tag violet">You</span>' if c.injected else '<span class="tag muted">Background</span>',
                "status": '<span class="tag allow"><span class="d"></span>Active</span>' if c.end > tick
                          else '<span class="tag muted">Ended</span>',
                "n": int(c.n),
                "rl": verdict(int(c.rl_blocked), int(c.n), nn(c.rl_first_block), nn(c.first_seen), c.kind == "flash_crowd"),
                "st": verdict(int(c.static_blocked), int(c.n), nn(c.static_first_block), nn(c.first_seen),
                              c.kind == "flash_crowd"),
            } for _, c in cp.iterrows()], [
                ("id", "#", "num muted"), ("scn", "Scenario", "nowrap"), ("origin", "Origin", ""),
                ("status", "Status", ""), ("n", "Sources", "num"), ("rl", "RL firewall", ""),
                ("st", "Static rules", ""),
            ], max_height=460, empty="No campaigns yet. Launch one above.")

    scoreboard()


# ============================================================ model & learning
def model_page():
    refresh, window, history = _settings()

    @st.fragment(run_every=refresh)
    def body():
        meta = read_meta(DB)
        header("Model & learning", "Double DQN policy with counterfactual online learning.", meta)
        rl, st_ = load_ticks(history)
        if rl is None or rl.empty:
            st.info("Waiting for data…")
            return
        sim = meta.get("source") != "live"
        loss = rl.loss.dropna()
        items = []
        if sim:
            rs, ss = rolling_scores(rl, window), rolling_scores(st_, window)
            items.append(("Rolling F1", f"{rs.f1.iloc[-1]:.3f}", None, f"Static rules: {ss.f1.iloc[-1]:.3f}", None))
        items += [
            ("Online updates", f"{int(rl.grad_steps.iloc[-1] or 0):,}", None, "Gradient steps since start", None),
            ("Replay buffer", f"{int(rl.buffer.iloc[-1] or 0):,}", None, "Stored transitions", None),
            ("TD loss", f"{loss.iloc[-1]:.4f}" if not loss.empty else "—", None, "Huber loss", None),
        ]
        stats(items)
        if sim:
            a, b = st.columns(2, gap="medium")
            with a, card("m-f1"):
                card_title("Detection quality", f"Rolling F1 over {window} s")
                chart(pd.DataFrame({"tick": rl.tick, "RL firewall": rs.f1, "Static rules": ss.f1}).set_index("tick"),
                      {"RL firewall": C["rl"], "Static rules": C["static"]}, y_title="F1")
            with b, card("m-novel"):
                card_title("Never-seen attacks detected", "Share of novel-attack decisions flagged")
                chart(pd.DataFrame({"tick": rl.tick, "RL firewall": rs.novel_detection,
                                    "Static rules": ss.novel_detection}).set_index("tick"),
                      {"RL firewall": C["rl"], "Static rules": C["static"]}, y_format=".0%")
        a, b = st.columns(2, gap="medium")
        with a, card("m-reward"):
            card_title("Reward per decision", f"Rolling mean over {window} s")
            chart(pd.DataFrame({"tick": rl.tick, "Reward": rl.reward.rolling(window, min_periods=1).mean()})
                  .set_index("tick"), {"Reward": T["g600"]})
        with b, card("m-loss"):
            card_title("Training loss", "Temporal-difference error")
            chart(pd.DataFrame({"tick": rl.tick, "TD loss": rl.loss.rolling(window, min_periods=1).mean()})
                  .set_index("tick"), {"TD loss": "#6d28d9"}, y_format=".4f")
        a, b = st.columns(2, gap="medium")
        with a, card("m-rules"):
            card_title("Rule table size", "Active rules per firewall")
            chart(pd.DataFrame({"tick": rl.tick, "RL firewall": rl.rules, "Static rules": st_.rules})
                  .set_index("tick"), {"RL firewall": C["rl"], "Static rules": C["static"]}, y_format=",.0f")
        with b, card("m-latency"):
            card_title("Decision latency", "Microseconds per source, per tick")
            chart(pd.DataFrame({"tick": rl.tick, "RL firewall": rl.latency_us, "Static rules": st_.latency_us})
                  .set_index("tick"), {"RL firewall": C["rl"], "Static rules": C["static"]}, y_format=".1f")
        with card("m-how"):
            card_title("How the model works")
            st.markdown("""
- **State.** 23 features per source IP per second: rates, SYN, handshake and failure ratios, port and host fan-out,
  packet-size variation, payload entropy, plus history such as sustained rate, distinct ports probed, persistence,
  the current rule on that IP, and how many peers hit the same port.
- **Actions.** `ALLOW`, `RATE_LIMIT` (50 pkt/s hashlimit) and `BLOCK` (DROP). Every rule carries a TTL.
- **Reward.** +1 × severity for blocking attacks, −1.5 for blocking legitimate users, −0.05 for changing a rule.
- **Network.** Double DQN, MLP 128 → 64, target network, Huber loss. Inference is mirrored into NumPy (~15 µs).
- **Safe online learning.** Once feedback arrives (simulator labels, honeypot hits or analyst verdicts) the reward of
  every action is known, so counterfactual transitions are replayed and no random actions touch live traffic.
- **Explanations.** Occlusion attribution against a running baseline of normal traffic.
""")

    body()


# ================================================================= benchmark
def benchmark():
    meta = read_meta(DB)
    header("Benchmark", "Static rules vs reinforcement learning on identical traffic. Reproducible from the CLI.", meta)
    ms = os.path.join(ROOT, "results", "multi_seed.json")
    ev_path = os.path.join(ROOT, "results", "eval.json")
    if os.path.exists(ms):
        m = json.load(open(ms))["mean_std"]
        f = {p: m[p]["f1"][0] for p in m}
        stats([
            ("F1 · RL online", f"{f['rl_online']:.3f}", None,
             f"Frozen RL {f['rl_frozen']:.3f} · mean of 5 unseen seeds", None),
            ("F1 · static rules", f"{f['static']:.3f}", None, "Hand-tuned thresholds", "bad"),
            ("DNS exfiltration caught", f"{100 * m['rl_online']['dns_exfiltration'][0]:.0f}", "%",
             f"Never seen in training · static {100 * m['static']['dns_exfiltration'][0]:.0f}%", "good"),
            ("Legitimate traffic dropped", f"{m['rl_online']['benign_pkts_dropped_pct'][0]:.1f}", "%",
             f"Static rules: {m['static']['benign_pkts_dropped_pct'][0]:.1f}%", "good"),
        ])
    if os.path.exists(ev_path):
        ev = json.load(open(ev_path))
        summ = pd.DataFrame(ev["summary"]).set_index("policy")
        with card("bench-bars"):
            card_title("Detection rate by traffic type", "Share of decisions that flagged the source")
            by = pd.DataFrame({p: s["detection_rate_by_label"] for p, s in zip(summ.index, ev["summary"])})
            by.index = [LABELS.get(i, i.replace("_", " ").capitalize()) for i in by.index]
            by = by.rename(columns={"static": "Static rules", "rl_frozen": "RL frozen", "rl_online": "RL online"})
            bars(by, {"Static rules": C["static"], "RL frozen": C["accent"], "RL online": C["rl"]})
        with card("bench-table"):
            card_title("Full results", f"Seed {ev['config']['seed']} · {ev['config']['ticks']:,} s of traffic")
            from rlfw.evaluate import ROWS
            names = {"static": "Static rules", "rl_frozen": "RL frozen", "rl_online": "RL online"}
            table([{"metric": esc(label), **{p: esc(summ.loc[p, key]) for p in summ.index}} for key, label in ROWS],
                  [("metric", "Metric", "")] + [(p, names.get(p, p), "num") for p in summ.index])
    else:
        st.info("Run `python -m rlfw evaluate` to produce benchmark results.")
    hist = os.path.join(ROOT, "results", "train_history.json")
    if os.path.exists(hist):
        with card("bench-train"):
            card_title("Training curve", "Offline training on known attacks only")
            h = pd.DataFrame(json.load(open(hist))).set_index("episode")
            h = h[["f1", "fpr", "epsilon"]].rename(columns={"f1": "F1", "fpr": "False-positive rate",
                                                            "epsilon": "Exploration ε"})
            chart(h, {"F1": C["rl"], "False-positive rate": C["bad"], "Exploration ε": C["muted"]}, x="episode")
