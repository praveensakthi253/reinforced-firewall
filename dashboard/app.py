"""Streamlit dashboard: live traffic, policy updates, RL vs static, offline results.

Run:  python -m rlfw dashboard     (while `python -m rlfw live` is running)
"""
import json
import os
import sqlite3

import altair as alt
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
st.set_page_config(page_title="RL Firewall", page_icon="🛡️", layout="wide")

with st.sidebar:
    st.header("Settings")
    db_path = st.text_input("Telemetry DB", os.path.join(ROOT, "runs", "live.db"))
    refresh = st.slider("Refresh every (s)", 1, 10, 2)
    window = st.slider("Rolling window (ticks)", 10, 200, 50)
    history = st.slider("Ticks shown", 100, 3000, 600, step=100)

st.title("🛡️ Adaptive RL Firewall")
st.caption("A DQN policy that writes and retires firewall rules from live traffic, "
           "shown next to a conventional static rule set on the same traffic.")


def q(sql, params=()):
    if not os.path.exists(db_path):
        return pd.DataFrame()
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as c:
        return pd.read_sql_query(sql, c, params=params)


def chart(df, colors, kind="line", y_title="", height=260, stack=False, x="tick"):
    """Altair chart with an explicit series->color mapping (order-proof)."""
    long = df.reset_index().melt(x, var_name="series", value_name="value")
    enc = alt.Color("series:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                    legend=alt.Legend(orient="bottom", title=None))
    base = alt.Chart(long).encode(
        x=alt.X(f"{x}:Q", title=x),
        y=alt.Y("value:Q", title=y_title, stack="zero" if stack else None),
        color=enc,
        order=alt.Order("series_order:Q"),
        tooltip=[x, "series", alt.Tooltip("value:Q", format=",.3~f")],
    ).transform_calculate(series_order=f"indexof({list(colors)!r}, datum.series)")
    mark = base.mark_area(opacity=0.85) if kind == "area" else base.mark_line(strokeWidth=2)
    st.altair_chart(mark.properties(height=height), use_container_width=True)


def bars(df, colors, y_title=""):
    long = df.rename_axis("label").reset_index().melt("label", var_name="series", value_name="value")
    c = alt.Chart(long).mark_bar().encode(
        x=alt.X("label:N", title=None, axis=alt.Axis(labelAngle=-30)),
        xOffset=alt.XOffset("series:N", sort=list(colors)),
        y=alt.Y("value:Q", title=y_title, axis=alt.Axis(format="%")),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["label", "series", alt.Tooltip("value:Q", format=".1%")],
    )
    st.altair_chart(c.properties(height=320), use_container_width=True)


CMP = {"RL": "#3b82c4", "Static": "#8a8f98"}


def rolling_scores(df, w):
    r = df[["tp", "fp", "fn", "tn", "novel", "novel_flagged"]].rolling(w, min_periods=1).sum()
    p = r.tp / (r.tp + r.fp).clip(lower=1)
    rc = r.tp / (r.tp + r.fn).clip(lower=1)
    out = pd.DataFrame({"tick": df.tick})
    out["f1"] = (2 * p * rc / (p + rc).where(lambda s: s > 0)).fillna(0)
    out["fpr"] = r.fp / (r.fp + r.tn).clip(lower=1)
    out["novel_detection"] = (r.novel_flagged / r.novel).where(r.novel > 0)
    return out


tab_live, tab_policy, tab_cmp, tab_offline = st.tabs(
    ["Live traffic", "Policy updates", "RL vs static", "Offline evaluation"])


def load():
    ticks = q("SELECT * FROM ticks WHERE tick > (SELECT MAX(tick) FROM ticks) - ? ORDER BY tick", (history,))
    if ticks.empty:
        st.info("No telemetry yet. Start the firewall with `python -m rlfw live`.")
        return None
    rl = ticks[ticks.policy == "rl"].reset_index(drop=True)
    st_ = ticks[ticks.policy == "static"].reset_index(drop=True)
    n = min(len(rl), len(st_))
    rl, st_ = rl.head(n), st_.head(n)
    return rl, st_, rl.tail(window), st_.tail(window), rolling_scores(rl, window), rolling_scores(st_, window)


def pct(a, b):
    return 100 * a.sum() / max(b.sum(), 1)


@st.fragment(run_every=refresh)
def live_tab():
    d = load()
    if d is None:
        return
    rl, st_, last, last_s, rl_scores, st_scores = d
    c = st.columns(5)
    c[0].metric("Tick", int(rl.tick.iloc[-1]))
    c[1].metric("Packets / tick", f"{(last.benign_pkts + last.mal_pkts).mean():,.0f}")
    if last.mal_pkts.sum() == 0:
        c[2].metric("Malicious pkts dropped", "no attacks in window")
    else:
        c[2].metric("Malicious pkts dropped", f"{pct(last.mal_dropped, last.mal_pkts):.1f}%",
                    f"{pct(last.mal_dropped, last.mal_pkts) - pct(last_s.mal_dropped, last_s.mal_pkts):+.1f} pts vs static")
    c[3].metric("Benign pkts dropped", f"{pct(last.benign_dropped, last.benign_pkts):.2f}%",
                f"{pct(last.benign_dropped, last.benign_pkts) - pct(last_s.benign_dropped, last_s.benign_pkts):+.2f} pts vs static",
                delta_color="inverse")
    c[4].metric("Active RL rules", int(rl.rules.iloc[-1]))

    left, right = st.columns(2)
    with left:
        st.subheader("Benign traffic (RL firewall)")
        chart(pd.DataFrame({"tick": rl.tick, "passed": rl.benign_pkts - rl.benign_dropped,
                            "dropped (collateral)": rl.benign_dropped}).set_index("tick"),
              {"passed": "#4c9a6a", "dropped (collateral)": "#e0a33a"}, kind="area", stack=True,
              y_title="packets / tick")
    with right:
        st.subheader("Malicious traffic (RL firewall)")
        chart(pd.DataFrame({"tick": rl.tick, "dropped": rl.mal_dropped,
                            "got through": rl.mal_pkts - rl.mal_dropped}).set_index("tick"),
              {"dropped": "#6b7280", "got through": "#e5484d"}, kind="area", stack=True,
              y_title="packets / tick")

    st.subheader("Malicious packets that got through: RL vs static")
    leak = pd.DataFrame({"tick": rl.tick, "RL": rl.mal_pkts - rl.mal_dropped,
                         "Static": st_.mal_pkts - st_.mal_dropped}).set_index("tick")
    chart(leak, CMP, y_title="packets / tick")


@st.fragment(run_every=refresh)
def policy_tab():
    d = load()
    if d is None:
        return
    rl, st_, last, last_s, rl_scores, st_scores = d
    c = st.columns(4)
    lr = rl.dropna(subset=["loss"])
    c[0].metric("Gradient steps (online)", int(rl.grad_steps.iloc[-1] or 0))
    c[1].metric("TD loss", f"{lr.loss.iloc[-1]:.4f}" if not lr.empty else "n/a")
    c[2].metric("Mean reward (window)", f"{last.reward.mean():.3f}")
    c[3].metric("Rule changes (window)", int(last.events.sum()))

    left, right = st.columns(2)
    with left:
        st.subheader("Active rule count")
        chart(pd.DataFrame({"tick": rl.tick, "RL": rl.rules, "Static": st_.rules}).set_index("tick"),
              CMP, y_title="rules")
    with right:
        st.subheader("Reward per decision (rolling)")
        chart(pd.DataFrame({"tick": rl.tick,
                            "mean reward": rl.reward.rolling(window, min_periods=1).mean()}).set_index("tick"),
              {"mean reward": "#d9822b"}, y_title="reward")

    st.subheader("Active RL rules")
    rules = q("SELECT src, action, created, expires, reason, ROUND(confidence, 3) AS q_margin, hits "
              "FROM active_rules WHERE policy='rl' ORDER BY created DESC")
    st.dataframe(rules, use_container_width=True, hide_index=True)

    st.subheader("Policy updates (latest rule events)")
    ev = q("SELECT tick, kind, src, action, reason, ROUND(confidence,3) AS q_margin, commands "
           "FROM rule_events WHERE policy='rl' ORDER BY id DESC LIMIT 200")
    st.dataframe(ev, use_container_width=True, hide_index=True,
                 column_config={"commands": st.column_config.TextColumn("iptables", width="large")})


@st.fragment(run_every=refresh)
def cmp_tab():
    d = load()
    if d is None:
        return
    rl, st_, last, last_s, rl_scores, st_scores = d
    c = st.columns(3)
    c[0].metric("Rolling F1: RL", f"{rl_scores.f1.iloc[-1]:.3f}",
                f"{rl_scores.f1.iloc[-1] - st_scores.f1.iloc[-1]:+.3f} vs static")
    c[1].metric("Rolling FPR: RL", f"{rl_scores.fpr.iloc[-1]:.4f}",
                f"{rl_scores.fpr.iloc[-1] - st_scores.fpr.iloc[-1]:+.4f} vs static", delta_color="inverse")
    nd = rl_scores.novel_detection.dropna()
    c[2].metric("Novel-attack detection: RL", f"{nd.iloc[-1]:.0%}" if not nd.empty else "none seen yet")

    st.subheader("Rolling F1")
    chart(pd.DataFrame({"tick": rl.tick, "RL": rl_scores.f1, "Static": st_scores.f1}).set_index("tick"),
          CMP, y_title="F1")
    st.subheader("Detection of attacks never seen in training (rolling)")
    chart(pd.DataFrame({"tick": rl.tick, "RL": rl_scores.novel_detection,
                        "Static": st_scores.novel_detection}).set_index("tick"),
          CMP, y_title="share of novel-attack decisions flagged")


with tab_live:
    live_tab()
with tab_policy:
    policy_tab()
with tab_cmp:
    cmp_tab()

with tab_offline:
    ev_path = os.path.join(ROOT, "results", "eval.json")
    hist_path = os.path.join(ROOT, "results", "train_history.json")
    if os.path.exists(ev_path):
        ev = json.load(open(ev_path))
        st.subheader("Head-to-head on identical traffic")
        cfg = ev["config"]
        st.caption(f"{cfg['ticks']} ticks, seed {cfg['seed']}, feedback label noise {cfg['label_noise']:.0%}. "
                   "Includes low-and-slow scans and DNS exfiltration, which were never in training.")
        summ = pd.DataFrame(ev["summary"]).set_index("policy")
        st.dataframe(summ.drop(columns=["detection_rate_by_label"]).T.astype(str), use_container_width=True)
        st.subheader("Detection rate by traffic type")
        by = pd.DataFrame({p: s["detection_rate_by_label"] for p, s in zip(summ.index, ev["summary"])})
        bars(by, {"static": "#8a8f98", "rl_frozen": "#3b82c4", "rl_online": "#d9822b"}, y_title="flagged")
    else:
        st.info("Run `python -m rlfw evaluate` to populate this tab.")
    if os.path.exists(hist_path):
        st.subheader("Training curve")
        h = pd.DataFrame(json.load(open(hist_path))).set_index("episode")
        chart(h[["f1", "fpr", "epsilon"]], {"f1": "#3b82c4", "fpr": "#c43b3b", "epsilon": "#8a8f98"},
              y_title="", x="episode")
