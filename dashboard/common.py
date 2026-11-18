"""Shared dashboard plumbing: data access, engine bootstrap, design system, components."""
from __future__ import annotations

import html
import json
import math
import os
import sqlite3
import time
from typing import List, Optional, Sequence

import altair as alt
import pandas as pd
import streamlit as st

from rlfw.telemetry import read_meta, send_command

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "dashboard", "assets")
DB = os.environ.get("RLFW_DB", os.path.join(ROOT, "runs", "live.db"))
MODEL = os.environ.get("RLFW_MODEL", os.path.join(ROOT, "models", "dqn.keras"))
REPO_URL = os.environ.get("RLFW_REPO_URL", "https://github.com/Praveensakthi253/rl-firewall")

# ------------------------------------------------------------ design tokens
T = {
    "g900": "#0f3d24", "g800": "#14532d", "g700": "#166534", "g600": "#15803d",
    "g500": "#22a35a", "g300": "#7fd1a0", "g100": "#dcf3e4",
    "ink": "#111827", "ink2": "#4b5563", "ink3": "#9ca3af", "line": "#e7ebe5",
    "bg": "#f2f4f0", "card": "#ffffff", "red": "#dc2626", "amber": "#d97706",
}
C = {"rl": T["g700"], "static": "#a3aab4", "good": T["g600"], "bad": T["red"],
     "warn": T["amber"], "muted": T["ink3"], "accent": T["g300"]}
PATTERN_COLORS = {
    "reconnaissance": "#6d5bd0", "volumetric flood": "#dc2626", "credential attack": "#d97706",
    "data exfiltration": "#db2777", "bot / L7 flood": "#ea580c", "anomalous behaviour": "#6b7280",
    "analyst": T["g700"],
}
PATTERN_ICONS = {
    "reconnaissance": "🔭", "volumetric flood": "🌊", "credential attack": "🔑",
    "data exfiltration": "📤", "bot / L7 flood": "🤖", "anomalous behaviour": "❔", "analyst": "🧑‍💻",
}
LABELS = {
    "port_scan": "Port scan", "syn_flood": "SYN flood", "ssh_bruteforce": "SSH brute force",
    "http_flood": "Botnet HTTP flood", "low_and_slow_scan": "Low-and-slow scan",
    "dns_exfiltration": "DNS exfiltration", "flash_crowd": "Flash crowd (legit)",
}


# ------------------------------------------------------------------- engine
@st.cache_resource(show_spinner="Starting firewall engine…")
def _embedded_engine(db: str, model: str):
    from rlfw.engine import Engine

    os.makedirs(os.path.dirname(db), exist_ok=True)
    return Engine(model, db, source="sim", tick_seconds=0.5).start()


def ensure_engine() -> dict:
    """Use an external engine if one is running, otherwise start one in-process."""
    meta = read_meta(DB) if os.path.exists(DB) else {}
    alive = meta and time.time() - meta.get("heartbeat", 0) < 5
    if not alive and os.environ.get("RLFW_EMBED", "1") != "0":
        _embedded_engine(DB, MODEL)
        time.sleep(0.6)
        meta = read_meta(DB)
    return meta


def engine_status(meta: dict) -> str:
    if not meta or time.time() - meta.get("heartbeat", 0) > 5:
        return "offline"
    return "paused" if meta.get("paused") else "running"


def cmd(command: str, ok_msg: str, **arg) -> None:
    send_command(DB, command, **arg)
    st.toast(ok_msg, icon="✅")


# --------------------------------------------------------------------- data
def q(sql: str, params=()) -> pd.DataFrame:
    if not os.path.exists(DB):
        return pd.DataFrame()
    try:
        with sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=5) as c:
            return pd.read_sql_query(sql, c, params=params)
    except (sqlite3.Error, pd.errors.DatabaseError):
        return pd.DataFrame()


def load_ticks(history: int):
    df = q("SELECT * FROM ticks WHERE tick > (SELECT MAX(tick) FROM ticks) - ? ORDER BY tick", (history,))
    if df.empty:
        return None, None
    rl = df[df.policy == "rl"].set_index("tick")
    st_ = df[df.policy == "static"].set_index("tick")
    idx = rl.index.intersection(st_.index)
    return rl.loc[idx].reset_index(), st_.loc[idx].reset_index()


def rolling_scores(df: pd.DataFrame, w: int) -> pd.DataFrame:
    r = df[["tp", "fp", "fn", "tn", "novel", "novel_flagged"]].rolling(w, min_periods=1).sum()
    p = r.tp / (r.tp + r.fp).clip(lower=1)
    rc = r.tp / (r.tp + r.fn).clip(lower=1)
    out = pd.DataFrame({"tick": df.tick})
    out["f1"] = (2 * p * rc / (p + rc).where(lambda s: s > 0)).fillna(0)
    out["fpr"] = r.fp / (r.fp + r.tn).clip(lower=1)
    out["novel_detection"] = (r.novel_flagged / r.novel).where(r.novel > 0)
    return out


def pct(a, b) -> float:
    b = float(b.sum()) if hasattr(b, "sum") else float(b)
    a = float(a.sum()) if hasattr(a, "sum") else float(a)
    return 100.0 * a / b if b else float("nan")


def esc(x) -> str:
    return html.escape(str(x))


# ------------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root {
  --g900:#0f3d24; --g800:#14532d; --g700:#166534; --g600:#15803d; --g500:#22a35a; --g300:#7fd1a0; --g100:#dcf3e4;
  --ink:#111827; --ink2:#4b5563; --ink3:#9ca3af; --line:#e7ebe5; --bg:#f2f4f0; --card:#ffffff;
  --r-lg:24px; --r-md:16px; --r-pill:999px; --shadow:0 1px 2px rgba(16,24,16,.04), 0 6px 24px rgba(16,24,16,.04);
}
html, body, .stApp *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded):not(code):not(pre) {
  font-family: 'Plus Jakarta Sans', Inter, system-ui, -apple-system, sans-serif !important;
}
.stApp {background: var(--bg);}
.block-container {padding: 1.4rem 1.6rem 2.5rem; max-width: 1480px;}
h1, h2, h3, h4 {color: var(--ink); letter-spacing: -0.02em; font-weight: 700 !important;}
h3 {font-size: 1.12rem !important; margin: 0 0 .4rem !important; padding: 0 !important;}

/* sidebar */
[data-testid="stSidebar"] {background: var(--card); border-right: none;}
[data-testid="stSidebar"] > div:first-child {padding-top: .6rem;}
[data-testid="stSidebarNavSeparator"] {display:none;}
[data-testid="stNavSectionHeader"] {color: var(--ink3) !important; font-size:.72rem !important;
  letter-spacing:.08em; text-transform:uppercase; font-weight:600 !important; margin-top: .9rem;}
[data-testid="stSidebarNavLink"] {border-radius: 12px; padding: .45rem .7rem; position: relative;}
[data-testid="stSidebarNavLink"] span {color: var(--ink2); font-weight: 500; font-size: .95rem;}
[data-testid="stSidebarNavLink"][aria-current="page"] {background: transparent;}
[data-testid="stSidebarNavLink"][aria-current="page"] span {color: var(--ink); font-weight: 700;}
[data-testid="stSidebarNavLink"][aria-current="page"]::before {content:""; position:absolute; left:-14px; top:6px;
  bottom:6px; width:5px; border-radius: 0 6px 6px 0; background: var(--g700);}
[data-testid="stSidebarNavLink"]:hover {background: var(--bg);}

/* cards = keyed containers */
[class*="st-key-card"] {background: var(--card); border-radius: var(--r-lg); padding: 20px 22px;
  box-shadow: var(--shadow); border: 1px solid #edf0ea;}
[class*="st-key-card-dark"] {background: radial-gradient(120% 140% at 100% 0%, #1f7a45 0%, #14532d 45%, #0d3320 100%);
  border: none; color: #fff;}
[class*="st-key-card-dark"] h3, [class*="st-key-card-dark"] p, [class*="st-key-card-dark"] span {color:#fff !important;}
[class*="st-key-card-head"] {padding: 22px 26px;}

/* buttons */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-pills"], [data-testid="stDownloadButton"] button,
[data-testid="stPageLink"] a {border-radius: var(--r-pill) !important; font-weight: 600 !important;}
[data-testid="stBaseButton-primary"] {background: var(--g700) !important; border-color: var(--g700) !important;
  box-shadow: 0 6px 16px rgba(22,101,52,.25);}
[data-testid="stBaseButton-primary"]:hover {background: var(--g800) !important;}
[data-testid="stBaseButton-secondary"] {border: 1.5px solid var(--g700) !important; color: var(--g800) !important;
  background: #fff !important;}
[data-testid="stBaseButton-secondary"]:hover {background: var(--g100) !important;}
button:focus-visible {outline: 3px solid var(--g300) !important; outline-offset: 2px;}
[class*="st-key-card-dark"] [data-testid="stBaseButton-secondary"] {background:#fff !important; border:none !important;
  color: var(--g800) !important; height: 52px; font-size: 1.05rem;}
[class*="st-key-card-dark"] [data-testid="stBaseButton-secondary"] p,
[class*="st-key-card-dark"] [data-testid="stBaseButton-secondary"] span {color: var(--g800) !important; font-weight: 700;}
[class*="st-key-card-dark"] [data-testid="stBaseButton-primary"] {background:#ef4444 !important; border:none !important;
  box-shadow:none; height: 52px; font-size: 1.05rem;}
[data-testid="stPageLink"] a {background: var(--g700); padding: .55rem 1.1rem !important; justify-content:center;}
[data-testid="stPageLink"] a span, [data-testid="stPageLink"] a p {color: #fff !important; font-weight: 600 !important;}
[data-testid="stPageLink"] a:hover {background: var(--g800);}

/* header */
.hd {display:flex; align-items:flex-end; justify-content:space-between; gap:18px; flex-wrap:wrap;}
.hd .title {font-size: 2.15rem; font-weight: 800; color: var(--ink); letter-spacing: -0.03em; line-height:1.1;}
.hd .sub {color: var(--ink2); font-size: .98rem; margin-top: 6px;}
.pills {display:flex; gap:8px; flex-wrap:wrap; margin-top: 14px;}
.pill {display:inline-flex; align-items:center; gap:7px; padding:5px 12px; border-radius:var(--r-pill);
  font-size:.78rem; font-weight:600; background: var(--bg); color: var(--ink2); border: 1px solid var(--line);}
.dot {width:8px; height:8px; border-radius:50%; display:inline-block;}
.pill.running {background: var(--g100); color: var(--g800); border-color: transparent;}
.pill.running .dot {background: var(--g600); animation: pulse 1.6s infinite;}
.pill.paused .dot {background: var(--amber, #d97706);} .pill.offline .dot {background:#dc2626;}
@keyframes pulse {0%{box-shadow:0 0 0 0 rgba(21,128,61,.45)} 70%{box-shadow:0 0 0 7px rgba(21,128,61,0)} 100%{box-shadow:0 0 0 0 rgba(21,128,61,0)}}

/* stat cards */
.stats {display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 16px; margin: 16px 0;}
@media (max-width: 1100px) {.stats {grid-template-columns: repeat(2, minmax(0,1fr));}}
@media (max-width: 640px) {.stats {grid-template-columns: 1fr;}}
.stat {background: var(--card); border-radius: var(--r-lg); padding: 20px 22px; position: relative;
  box-shadow: var(--shadow); border: 1px solid #edf0ea; min-height: 150px;}
.stat.hero {background: radial-gradient(130% 160% at 0% 0%, #1f8a4c 0%, #166534 45%, #0f3d24 100%); color:#fff; border:none;}
.stat .lab {font-size: 1.02rem; font-weight: 600; color: var(--ink); padding-right: 42px; line-height: 1.3;}
.stat.hero .lab, .stat.hero .val, .stat.hero .foot {color: #fff;}
.stat .val {font-size: 2.6rem; font-weight: 800; color: var(--ink); letter-spacing: -0.04em; margin: 10px 0 6px;
  font-variant-numeric: tabular-nums; line-height: 1;}
.stat .val small {font-size: 1.05rem; font-weight: 600; letter-spacing: 0; margin-left: 4px; color: var(--ink2);}
.stat.hero .val small {color: #d1fae5;}
.stat .foot {font-size: .8rem; color: var(--ink2); display:flex; align-items:center; gap:6px;}
.stat .foot.good {color: var(--g600);} .stat .foot.bad {color: #dc2626;}
.stat.hero .foot {color: #bbf7d0;}
.chip {display:inline-flex; align-items:center; justify-content:center; min-width:22px; height:18px; padding:0 5px;
  border-radius:6px; border:1px solid currentColor; font-size:.68rem; font-weight:700;}
.arrow {position:absolute; top:18px; right:18px; width:34px; height:34px; border-radius:50%;
  border:1.5px solid var(--ink); display:flex; align-items:center; justify-content:center; font-size:1rem; color: var(--ink);}
.stat.hero .arrow {background:#fff; border-color:#fff; color: var(--g800);}

/* lists */
.row {display:flex; align-items:center; gap:12px; padding: 9px 0; border-bottom: 1px dashed var(--line);}
.row:last-child {border-bottom: none;}
.ico {width:38px; height:38px; border-radius:50%; display:flex; align-items:center; justify-content:center; flex: 0 0 38px;
  font-size: 1.05rem; background: color-mix(in srgb, var(--c) 14%, white); color: var(--c);}
.row .main {flex: 1; min-width: 0;}
.row .t1 {font-weight: 600; color: var(--ink); font-size: .93rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.row .t1.mono {font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important; font-size:.88rem;}
.row .t2 {color: var(--ink3); font-size: .76rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.row .t2 b {color: var(--ink2); font-weight: 600;}
.tag {display:inline-block; padding: 2px 9px; border-radius: 7px; font-size:.7rem; font-weight:700; white-space:nowrap;
  border: 1px solid color-mix(in srgb, var(--c) 45%, white); color: var(--c); background: color-mix(in srgb, var(--c) 8%, white);}
.badge {display:inline-block; padding:2px 9px; border-radius:7px; font-size:.68rem; font-weight:700; letter-spacing:.03em;
  text-transform: uppercase; background: color-mix(in srgb, var(--c) 12%, white); color: var(--c);}
.big-green {font-size: 1.7rem; font-weight: 700; color: var(--g700); line-height: 1.15; letter-spacing: -0.02em; margin: 6px 0 6px;}
.muted {color: var(--ink2); font-size: .88rem;}
.timer {font-size: 2.9rem; font-weight: 700; color: #fff; text-align:center; letter-spacing: .02em;
  font-variant-numeric: tabular-nums; margin: 6px 0 14px;}
.legend {display:flex; gap:16px; justify-content:center; flex-wrap:wrap; font-size:.82rem; color: var(--ink2); margin-top: 4px;}
.legend i {display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:6px; vertical-align:-1px;}
.empty {color: var(--ink3); font-size:.88rem; padding: 22px; text-align:center; border: 1.5px dashed var(--line);
  border-radius: var(--r-md);}
.feed-item {border-radius: 14px; padding: 11px 13px; margin-bottom: 8px; background: var(--bg);}
.feed-item .r1 {display:flex; justify-content:space-between; align-items:center; gap:8px;}
.feed-item .ip {font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important; font-weight:600; color: var(--ink);}
.feed-item .why {color: var(--ink2); font-size: .8rem; margin-top: 4px;}
.section-note {color: var(--ink2); font-size:.86rem; margin: -2px 0 10px;}
.promo {background: radial-gradient(130% 120% at 100% 0%, #1f7a45 0%, #14532d 50%, #0d3320 100%);
  border-radius: 20px; padding: 18px; color: #fff; margin-top: 10px;}
.promo .h {font-weight: 700; font-size: 1.1rem; line-height: 1.25;}
.promo .s {font-size: .78rem; color: #bbf7d0; margin: 4px 0 10px;}
.promo code {background: rgba(255,255,255,.12); color: #fff; padding: 3px 7px; border-radius: 6px; font-size:.75rem;}
.promo a {display:block; text-align:center; margin-top: 12px; background: #22a35a; color:#fff !important;
  text-decoration:none; border-radius: 999px; padding: 8px 0; font-weight: 600; font-size: .85rem;}
[data-testid="stDataFrame"] {border-radius: var(--r-md); overflow: hidden;}
[class*="st-key-card-r1-"] {min-height: 340px;}
[class*="st-key-card-scn-"] {min-height: 200px;}
[class*="st-key-card-r2-"], [class*="st-key-card-dark-engine"] {min-height: 350px;}
[class*="st-key-card-dark"] .muted {color: #bbf7d0 !important;}
[class*="st-key-card-dark-engine"] h3 {font-weight: 600 !important;}
[data-testid="stLogo"] {height: 2.6rem; max-width: 100%;}
</style>
"""


def style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def card(key: str, height: Optional[int] = None):
    """A rounded white card (or dark green when key starts with 'dark')."""
    kw = {"height": height} if height else {}
    return st.container(key=f"card-{key}", border=False, **kw)


def header(title: str, subtitle: str, meta: dict, actions=None) -> None:
    """Page header card with live status pills and optional right-aligned actions."""
    status = engine_status(meta)
    src = "Live capture" if meta.get("source") == "live" else "Simulated traffic"
    mode = "Enforcing iptables" if meta.get("iptables") == "enforcing" else "Shadow mode · dry-run"
    learn = "Learning on" if meta.get("online") else "Learning off"
    pills = (f'<span class="pill {status}"><span class="dot"></span>{status.capitalize()}</span>'
             f'<span class="pill">📡 {src}</span><span class="pill">🛡️ {mode}</span>'
             f'<span class="pill">🧠 {learn}</span><span class="pill">⏱ t = {meta.get("tick", 0):,} s</span>')
    with card("head"):
        left, right = st.columns([3, 2], vertical_alignment="center")
        left.markdown(f'<div class="hd"><div><div class="title">{esc(title)}</div>'
                      f'<div class="sub">{esc(subtitle)}</div><div class="pills">{pills}</div></div></div>',
                      unsafe_allow_html=True)
        if actions:
            with right:
                actions()


topbar = header  # backwards-compatible name


def stats(items: Sequence[tuple]) -> None:
    """items: (label, value, unit, foot_html, tone). The first one is the green hero card."""
    cells = []
    for i, (label, value, unit, foot, tone) in enumerate(items):
        cls = "stat hero" if i == 0 else "stat"
        u = f"<small>{esc(unit)}</small>" if unit else ""
        f = f'<div class="foot {tone or ""}">{foot}</div>' if foot else ""
        cells.append(f'<div class="{cls}"><div class="arrow">↗</div><div class="lab">{esc(label)}</div>'
                     f'<div class="val">{esc(value)}{u}</div>{f}</div>')
    n = len(items)
    per_row = {5: 5, 6: 3}.get(n, 4)
    cols = "" if n == 4 else f' style="grid-template-columns:repeat({per_row},minmax(0,1fr))"'
    st.markdown(f'<div class="stats"{cols}>{"".join(cells)}</div>', unsafe_allow_html=True)


def kpis(items) -> None:
    """(label, value, delta_text, tone) rows as stat cards."""
    stats([(l, v, None, esc(d) if d else None, t) for l, v, d, t in items])


def badge(text: Optional[str]) -> str:
    c = PATTERN_COLORS.get(text or "", "#6b7280")
    return f'<span class="badge" style="--c:{c}">{esc(text or "unclassified")}</span>'


def action_tag(action: str) -> str:
    c = {"BLOCK": "#dc2626", "RATE_LIMIT": "#d97706", "ALLOW": "#15803d"}.get(action, "#6b7280")
    label = {"BLOCK": "Blocked", "RATE_LIMIT": "Limited", "ALLOW": "Allowed"}.get(action, action)
    return f'<span class="tag" style="--c:{c}">{label}</span>'


def rows_html(rows: List[str]) -> None:
    st.markdown("".join(rows) if rows else '<div class="empty">Nothing here yet.</div>', unsafe_allow_html=True)


def list_row(icon: str, color: str, title: str, sub: str, right: str = "", mono: bool = False) -> str:
    return (f'<div class="row"><div class="ico" style="--c:{color}">{icon}</div><div class="main">'
            f'<div class="t1 {"mono" if mono else ""}">{title}</div><div class="t2">{sub}</div></div>{right}</div>')


def feed(events: pd.DataFrame, limit: int = 8) -> None:
    if events.empty:
        st.markdown('<div class="empty">No threats yet. Launch one from the Attack Lab.</div>',
                    unsafe_allow_html=True)
        return
    out = []
    for _, e in events.head(limit).iterrows():
        out.append(f'<div class="feed-item"><div class="r1"><div>{badge(e.category)} &nbsp;'
                   f'<span class="ip">{esc(e.src)}</span></div>{action_tag(e.action)}</div>'
                   f'<div class="why">{esc(e.explanation or e.reason or "")}</div></div>')
    st.markdown("".join(out), unsafe_allow_html=True)


# ---------------------------------------------------------------- SVG charts
_HATCH = ('<defs><pattern id="hatch" width="9" height="9" patternUnits="userSpaceOnUse" '
          'patternTransform="rotate(45)"><rect width="9" height="9" fill="#fff"/>'
          '<line x1="0" y1="0" x2="0" y2="9" stroke="#9aa39a" stroke-width="3.2"/></pattern></defs>')


def pill_bars(values: Sequence[float], labels: Sequence[str], highlight: Optional[int] = None,
              height: int = 250, value_fmt: str = "{:,.0f}") -> None:
    """Rounded pill bars; empty buckets are hatched, the highlighted bar gets a value bubble."""
    n = len(values)
    if n == 0:
        st.markdown('<div class="empty">Waiting for data…</div>', unsafe_allow_html=True)
        return
    W, top, bottom = 700, 30, 26
    slot = W / n
    bw = min(84, slot * 0.8)
    vmax = max(max(values), 1e-9)
    shades = [T["g500"], T["g700"], T["g300"], T["g800"]]
    parts = [f'<svg viewBox="0 0 {W} {height}" width="100%" role="img" aria-label="bar chart">', _HATCH]
    for i, (v, lab) in enumerate(zip(values, labels)):
        x = i * slot + (slot - bw) / 2
        h_avail = height - top - bottom
        h = max(bw, h_avail * (0.45 + 0.55 * v / vmax)) if v > 0 else h_avail * 0.82
        y = top + h_avail - h
        fill = "url(#hatch)" if v <= 0 else (T["g800"] if i == highlight else shades[i % len(shades)])
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="{bw / 2:.1f}" fill="{fill}">'
                     f'<title>{esc(lab)}: {value_fmt.format(v)}</title></rect>')
        if i == highlight and v > 0:
            txt = value_fmt.format(v)
            bwid = 12 + 8 * len(txt)
            parts.append(f'<rect x="{x + bw / 2 - bwid / 2:.1f}" y="{y - 26:.1f}" width="{bwid}" height="20" rx="6" '
                         f'fill="#fff" stroke="{T["g600"]}"/><text x="{x + bw / 2:.1f}" y="{y - 12:.1f}" '
                         f'text-anchor="middle" font-size="12" font-weight="700" fill="{T["g800"]}">{esc(txt)}</text>'
                         f'<circle cx="{x + bw / 2:.1f}" cy="{y + 2:.1f}" r="4" fill="#fff" stroke="{T["g600"]}" stroke-width="2"/>')
        parts.append(f'<text x="{x + bw / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="13" '
                     f'fill="{T["ink2"]}">{esc(lab)}</text>')
    parts.append("</svg>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def gauge(fraction: float, caption: str, legend: Sequence[tuple], height: int = 210) -> None:
    """Half-donut gauge: solid green value arc over a hatched track."""
    f = 0.0 if fraction != fraction else max(0.0, min(1.0, fraction))
    cx, cy, r, sw = 160, 160, 118, 46

    def pt(frac):
        a = math.pi * (1 - frac)
        return cx + r * math.cos(a), cy - r * math.sin(a)

    x0, y0 = pt(0)
    x1, y1 = pt(1)
    track = f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}" stroke="url(#hatch)" stroke-width="{sw}" fill="none"/>'
    arcs = ""
    if f > 0.001:
        xm, ym = pt(min(f, 0.999))
        arcs = (f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {xm:.1f},{ym:.1f}" stroke="{T["g700"]}" '
                f'stroke-width="{sw}" fill="none" stroke-linecap="round"/>')
        if f > 0.12:  # darker inner accent like a second segment
            xa, ya = pt(f * 0.45)
            arcs += (f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {xa:.1f},{ya:.1f}" stroke="{T["g800"]}" '
                     f'stroke-width="{sw}" fill="none" stroke-linecap="round"/>')
    pct_txt = "—" if fraction != fraction else f"{100 * f:.0f}%"
    svg = (f'<svg viewBox="0 0 320 {height}" width="100%" style="max-width:420px;display:block;margin:auto" '
           f'role="img" aria-label="{esc(caption)} {pct_txt}">{_HATCH}{track}{arcs}'
           f'<text x="{cx}" y="{cy - 6}" text-anchor="middle" font-size="50" font-weight="800" fill="{T["ink"]}" '
           f'letter-spacing="-2">{pct_txt}</text><text x="{cx}" y="{cy + 22}" text-anchor="middle" font-size="14" '
           f'fill="{T["ink2"]}">{esc(caption)}</text></svg>')
    leg = "".join(f'<span><i style="background:{c}"></i>{esc(t)}</span>' for t, c in legend)
    st.markdown(svg + f'<div class="legend">{leg}</div>', unsafe_allow_html=True)


# -------------------------------------------------------------- Altair charts
def _theme(c):
    return c.configure_view(strokeWidth=0).configure_axis(
        labelColor=T["ink2"], titleColor=T["ink2"], gridColor="#eef1ec", domainColor=T["line"],
        labelFont="Plus Jakarta Sans", titleFont="Plus Jakarta Sans", titleFontWeight=500,
    ).configure_legend(labelColor=T["ink2"], labelFont="Plus Jakarta Sans", symbolType="circle")


def chart(df: pd.DataFrame, colors: dict, kind: str = "line", y_title: str = "", height: int = 240,
          stack: bool = False, x: str = "tick", y_format: str = ",.3~f") -> None:
    if df.empty:
        st.markdown('<div class="empty">Waiting for data…</div>', unsafe_allow_html=True)
        return
    long = df.reset_index().melt(x, var_name="series", value_name="value")
    order = list(colors)
    base = alt.Chart(long).transform_calculate(
        series_order=f"indexof({json.dumps(order)}, datum.series)"
    ).encode(
        x=alt.X(f"{x}:Q", title="t (s)" if x == "tick" else x,
                axis=alt.Axis(grid=False, format="d", tickMinStep=1)),
        y=alt.Y("value:Q", title=y_title, stack="zero" if stack else None, axis=alt.Axis(format=y_format)),
        color=alt.Color("series:N", scale=alt.Scale(domain=order, range=list(colors.values())),
                        legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("series_order:Q"),
        tooltip=[alt.Tooltip(f"{x}:Q", title="t"), "series:N", alt.Tooltip("value:Q", format=y_format)],
    )
    mark = base.mark_area(opacity=0.9, interpolate="linear") if kind == "area" \
        else base.mark_line(strokeWidth=2.5, interpolate="monotone")
    st.altair_chart(_theme(mark.properties(height=height)), use_container_width=True)


def donut(counts: pd.Series, colors: dict, height: int = 220) -> None:
    if counts.empty:
        st.markdown('<div class="empty">No blocks in this window.</div>', unsafe_allow_html=True)
        return
    df = counts.rename_axis("pattern").reset_index(name="n")
    dom = list(df.pattern)
    c = alt.Chart(df).mark_arc(innerRadius=62, cornerRadius=6, padAngle=0.03).encode(
        theta="n:Q",
        color=alt.Color("pattern:N", scale=alt.Scale(domain=dom, range=[colors.get(p, "#6b7280") for p in dom]),
                        legend=alt.Legend(orient="right", title=None)),
        tooltip=["pattern", "n"],
    )
    st.altair_chart(_theme(c.properties(height=height)), use_container_width=True)


def bars(df: pd.DataFrame, colors: dict, y_title: str = "", fmt: str = "%") -> None:
    long = df.rename_axis("label").reset_index().melt("label", var_name="series", value_name="value")
    c = alt.Chart(long).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("label:N", title=None, axis=alt.Axis(labelAngle=-20)),
        xOffset=alt.XOffset("series:N", sort=list(colors)),
        y=alt.Y("value:Q", title=y_title, axis=alt.Axis(format=fmt)),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["label", "series", alt.Tooltip("value:Q", format=".1%")],
    )
    st.altair_chart(_theme(c.properties(height=300)), use_container_width=True)
