"""Shared dashboard plumbing: data access, engine bootstrap and the design system.

Design system
- Type: Inter for UI (400/500/600 only), JetBrains Mono for IPs and commands.
  Scale: 26 page title · 15 card title · 14 body · 13 labels · 12 captions · 11 overlines.
  Numbers use tabular figures so columns and counters don't jitter.
- Color: one green ramp for brand/positive, red for blocks/misses, amber for limits.
- Shape: 16px cards, 10px controls, pill-shaped tags; 8px spacing grid.
- Icons: inline 24px line icons (1.75 stroke). No emoji.
"""
from __future__ import annotations

import html
import json
import math
import os
import sqlite3
import time
from typing import Callable, Dict, List, Optional, Sequence

import altair as alt
import pandas as pd
import streamlit as st

from rlfw.telemetry import read_meta, send_command

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "dashboard", "assets")
DB = os.environ.get("RLFW_DB", os.path.join(ROOT, "runs", "live.db"))
MODEL = os.environ.get("RLFW_MODEL", os.path.join(ROOT, "models", "dqn.keras"))
REPO_URL = os.environ.get("RLFW_REPO_URL", "https://github.com/praveensakthi253/reinforced-firewall")

# -------------------------------------------------------------------- tokens
T = {
    "g900": "#0c3a22", "g800": "#13502e", "g700": "#166534", "g600": "#15803d",
    "g500": "#22a35a", "g300": "#86d4a6", "g100": "#e3f4e9", "g50": "#f1f9f4",
    "ink": "#0f172a", "ink2": "#475569", "ink3": "#94a3b8", "line": "#e5e9e4",
    "bg": "#f4f6f3", "card": "#ffffff", "red": "#dc2626", "amber": "#b45309",
}
C = {"rl": T["g700"], "static": "#a8b0ba", "good": T["g600"], "bad": T["red"],
     "warn": T["amber"], "muted": T["ink3"], "accent": T["g300"]}
PATTERN_COLORS = {
    "reconnaissance": "#6d28d9", "volumetric flood": "#dc2626", "credential attack": "#b45309",
    "data exfiltration": "#be185d", "bot / L7 flood": "#c2410c", "anomalous behaviour": "#64748b",
    "analyst": T["g700"],
}
LABELS = {
    "port_scan": "Port scan", "syn_flood": "SYN flood", "ssh_bruteforce": "SSH brute force",
    "http_flood": "Botnet HTTP flood", "low_and_slow_scan": "Low-and-slow scan",
    "dns_exfiltration": "DNS exfiltration", "flash_crowd": "Flash crowd",
}

# 24x24 line icons (stroke-based, currentColor)
ICONS = {
    "recon": '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    "flood": '<path d="M2 7c2-2 4-2 6 0s4 2 6 0 4-2 6 0"/><path d="M2 12c2-2 4-2 6 0s4 2 6 0 4-2 6 0"/>'
             '<path d="M2 17c2-2 4-2 6 0s4 2 6 0 4-2 6 0"/>',
    "key": '<circle cx="7.5" cy="15.5" r="4.5"/><path d="m10.7 12.3 9.3-9.3"/><path d="m16 7 3 3"/>'
           '<path d="m19 4 2 2"/>',
    "exfil": '<path d="M12 15V3"/><path d="m7 8 5-5 5 5"/><path d="M5 21h14"/>',
    "bot": '<rect x="4" y="8" width="16" height="12" rx="3"/><path d="M12 4v4"/><path d="M9 14h.01"/>'
           '<path d="M15 14h.01"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>',
    "unknown": '<circle cx="12" cy="12" r="9"/><path d="M12 8v5"/><path d="M12 16h.01"/>',
    "block": '<circle cx="12" cy="12" r="9"/><path d="m5.6 5.6 12.8 12.8"/>',
    "check": '<path d="m5 12 5 5 9-10"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "users": '<circle cx="9" cy="8" r="4"/><path d="M2 21c0-4 3-6 7-6s7 2 7 6"/><path d="M16 4a4 4 0 0 1 0 8"/>'
             '<path d="M22 21c0-3-2-5-4-5.5"/>',
    "slow": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5"/><path d="M8 16h8"/>',
}
PATTERN_ICON = {
    "reconnaissance": "recon", "volumetric flood": "flood", "credential attack": "key",
    "data exfiltration": "exfil", "bot / L7 flood": "bot", "analyst": "user",
}


def icon(name: str, size: int = 18, color: str = "currentColor", stroke: float = 1.75) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{ICONS.get(name, ICONS["unknown"])}</svg>')


# -------------------------------------------------------------------- engine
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
    st.toast(ok_msg, icon=":material/check_circle:")


# ---------------------------------------------------------------------- data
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root {
  --g900:#0c3a22; --g800:#13502e; --g700:#166534; --g600:#15803d; --g500:#22a35a; --g300:#86d4a6;
  --g100:#e3f4e9; --g50:#f1f9f4; --ink:#0f172a; --ink2:#475569; --ink3:#94a3b8; --line:#e5e9e4;
  --bg:#f4f6f3; --card:#ffffff; --red:#dc2626; --amber:#b45309;
  --sans: 'Inter', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  --r-card: 16px; --r-ctl: 10px; --shadow: 0 1px 2px rgba(15,23,42,.04), 0 1px 3px rgba(15,23,42,.03);
}
html, body, .stApp *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded):not(code):not(pre):not(.mono):not(.mono *) {
  font-family: var(--sans) !important;
}
.stApp {background: var(--bg); color: var(--ink); -webkit-font-smoothing: antialiased;}
.block-container {padding: 1.75rem 2rem 3rem; max-width: 1440px;}
code, pre, .mono, .mono * {font-family: var(--mono) !important;}
.tnum {font-variant-numeric: tabular-nums;}
[data-testid="stHeader"] {background: transparent;}
/* Streamlit gives markdown blocks a negative bottom margin; custom HTML blocks must not overlap the next element */
[class*="st-key-card"] [data-testid="stMarkdownContainer"], .stMarkdown {margin-bottom: 0 !important;}

/* ---------- sidebar */
[data-testid="stSidebar"] {background: var(--card); border-right: 1px solid var(--line);}
[data-testid="stSidebarNavSeparator"] {display:none;}
[data-testid="stNavSectionHeader"] {color: var(--ink3) !important; font-size: 11px !important; font-weight: 600 !important;
  letter-spacing: .08em; text-transform: uppercase; margin: 18px 0 4px;}
[data-testid="stSidebarNavLink"] {border-radius: var(--r-ctl); padding: 7px 10px; margin: 1px 0; position: relative;}
[data-testid="stSidebarNavLink"] span {color: var(--ink2); font-weight: 500; font-size: 14px;}
[data-testid="stSidebarNavLink"]:hover {background: var(--bg);}
[data-testid="stSidebarNavLink"][aria-current="page"] {background: var(--g50);}
[data-testid="stSidebarNavLink"][aria-current="page"] span {color: var(--g800); font-weight: 600;}
[data-testid="stSidebarNavLink"][aria-current="page"]::before {content:""; position:absolute; left:-16px; top:8px; bottom:8px;
  width:4px; border-radius: 0 4px 4px 0; background: var(--g700);}
[data-testid="stLogo"] {height: 2.2rem; max-width: 100%;}

/* ---------- page header */
.ph h1 {font-size: 26px !important; font-weight: 600 !important; letter-spacing: -0.02em; line-height: 1.2;
  margin: 0 !important; padding: 0 !important; color: var(--ink);}
.ph .sub {font-size: 14px; color: var(--ink2); margin-top: 4px;}
.status {display:flex; align-items:center; flex-wrap:wrap; row-gap: 6px; margin-top: 12px; font-size: 13px; color: var(--ink2);}
.status > span {display:inline-flex; align-items:center; gap:6px; padding: 0 12px; border-left: 1px solid #d9dfd8;}
.status > span:first-child {padding-left: 0; border-left: none;}
.status b {font-weight: 600; color: var(--ink);}
.led {width:8px; height:8px; border-radius:50%; background: var(--ink3); display:inline-block;}
.led.running {background: var(--g500); box-shadow: 0 0 0 3px rgba(34,163,90,.18);}
.led.paused {background: #d97706;} .led.offline {background: var(--red);}

/* ---------- cards */
[class*="st-key-card"] {background: var(--card); border-radius: var(--r-card); padding: 20px; border: 1px solid var(--line);
  box-shadow: var(--shadow); gap: 12px;}
[class*="st-key-card-dark"] {background: linear-gradient(160deg, #1b7a44 0%, #13502e 55%, #0c3a22 100%); border: none;}
.ct {display:flex; justify-content:space-between; align-items:baseline; gap:12px;}
.ct .t {font-size: 15px; font-weight: 600; color: var(--ink); letter-spacing: -0.01em;}
.ct .s {font-size: 12px; color: var(--ink3);}
[class*="st-key-card-dark"] .ct .t {color: #fff;} [class*="st-key-card-dark"] .ct .s {color: #a7f3c4;}

/* ---------- stat cards */
.stats {display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 16px; margin: 22px 0 16px;}
@media (max-width: 1100px) {.stats {grid-template-columns: repeat(2, minmax(0,1fr)) !important;}}
@media (max-width: 640px) {.stats {grid-template-columns: 1fr !important;}}
.stat {background: var(--card); border: 1px solid var(--line); border-radius: var(--r-card); padding: 18px 20px;
  box-shadow: var(--shadow); display:flex; flex-direction:column; gap: 6px; min-height: 124px;}
.stat.hero {background: linear-gradient(160deg, #1b7a44 0%, #13502e 60%, #0c3a22 100%); border: none;}
.stat .lab {font-size: 13px; font-weight: 500; color: var(--ink2);}
.stat .val {font-size: 30px; font-weight: 600; letter-spacing: -0.02em; color: var(--ink); line-height: 1.15;
  font-variant-numeric: tabular-nums;}
.stat .val small {font-size: 14px; font-weight: 500; color: var(--ink3); margin-left: 4px; letter-spacing: 0;}
.stat .foot {font-size: 12px; color: var(--ink3); margin-top: auto;}
.stat .foot.good {color: var(--g600);} .stat .foot.bad {color: var(--red);}
.stat.hero .lab {color: #c6f0d6;} .stat.hero .val {color: #fff;} .stat.hero .val small {color: #a7f3c4;}
.stat.hero .foot {color: #c6f0d6;}

/* ---------- buttons */
.stButton button, .stDownloadButton button, [data-testid="stPageLink"] a {border-radius: var(--r-ctl) !important;
  font-weight: 500 !important; min-height: 38px;}
.stButton button p, .stDownloadButton button p, [data-testid="stPageLink"] a p {font-size: 14px !important; font-weight: 500 !important;}
[data-testid="stBaseButton-primary"] {background: var(--g700) !important; border: 1px solid var(--g700) !important;}
[data-testid="stBaseButton-primary"]:hover {background: var(--g800) !important; border-color: var(--g800) !important;}
[data-testid="stBaseButton-secondary"] {background: #fff !important; border: 1px solid #d5dbd4 !important; color: var(--ink) !important;}
[data-testid="stBaseButton-secondary"]:hover {border-color: var(--g600) !important; color: var(--g800) !important;}
[data-testid="stPageLink"] a {background: var(--g700); justify-content: center; padding: 6px 14px !important;}
[data-testid="stPageLink"] a:hover {background: var(--g800);}
[data-testid="stPageLink"] a * {color: #fff !important;}
button:focus-visible, a:focus-visible {outline: 2px solid var(--g500) !important; outline-offset: 2px;}
[class*="st-key-card-dark"] [data-testid="stBaseButton-secondary"] {background: rgba(255,255,255,.12) !important;
  border: 1px solid rgba(255,255,255,.28) !important;}
[class*="st-key-card-dark"] [data-testid="stBaseButton-secondary"] * {color: #fff !important;}
[class*="st-key-card-dark"] [data-testid="stBaseButton-primary"] {background: #fff !important; border-color: #fff !important;}
[class*="st-key-card-dark"] [data-testid="stBaseButton-primary"] * {color: var(--g800) !important;}

/* ---------- tags & patterns */
.tag {display:inline-flex; align-items:center; gap:6px; padding: 2px 9px; border-radius: 999px; font-size: 12px;
  font-weight: 500; white-space: nowrap; line-height: 18px;}
.tag.block {background: #fef2f2; color: #b91c1c;} .tag.limit {background: #fffbeb; color: #b45309;}
.tag.allow {background: var(--g100); color: var(--g800);} .tag.muted {background: #f1f5f9; color: var(--ink2);}
.tag.violet {background: #f5f3ff; color: #6d28d9;}
.tag .d {width:6px; height:6px; border-radius:50%; background: currentColor;}
.pat {display:inline-flex; align-items:center; gap:8px; font-size: 13px; color: var(--ink); white-space: nowrap;}
.pat .ic {width:24px; height:24px; border-radius: 7px; display:inline-flex; align-items:center; justify-content:center;
  background: color-mix(in srgb, var(--c) 10%, white); color: var(--c); flex: 0 0 24px;}

/* ---------- lists */
.li {display:flex; align-items:center; gap:12px; padding: 10px 0; border-top: 1px solid #eef1ed;}
.li:first-child {border-top: none; padding-top: 2px;}
.li .ic {width:34px; height:34px; border-radius: 10px; display:flex; align-items:center; justify-content:center;
  flex: 0 0 34px; background: color-mix(in srgb, var(--c) 10%, white); color: var(--c);}
.li .m {flex:1; min-width:0;}
.li .a {font-size: 13.5px; font-weight: 500; color: var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.li .a.mono {font-size: 13px;}
.li .b {font-size: 12px; color: var(--ink3); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; margin-top: 2px;}
.li .b b {color: var(--ink2); font-weight: 500;}

/* ---------- tables */
.tbl-wrap {overflow:auto; border: 1px solid var(--line); border-radius: 12px;}
table.tbl {width:100%; border-collapse: separate; border-spacing: 0; font-size: 13px; color: var(--ink);}
table.tbl th {position: sticky; top: 0; background: #f8faf7; text-align:left; font-size: 11px; font-weight: 600;
  letter-spacing: .06em; text-transform: uppercase; color: var(--ink3); padding: 9px 12px; border-bottom: 1px solid var(--line);
  white-space: nowrap; z-index: 1;}
table.tbl td {padding: 9px 12px; border-bottom: 1px solid #eef1ed; vertical-align: middle;}
table.tbl tr:last-child td {border-bottom: none;}
table.tbl tbody tr:hover td {background: #fafcf9;}
table.tbl td.num, table.tbl th.num {text-align: right; font-variant-numeric: tabular-nums;}
table.tbl td.why {color: var(--ink2); min-width: 300px; line-height: 1.45;}
table.tbl td.mono {font-size: 12.5px; white-space: nowrap;}
table.tbl td.cmd {font-size: 11.5px; color: var(--ink2); white-space: nowrap;}
table.tbl td.muted {color: var(--ink3); white-space: nowrap;}
table.tbl td.nowrap {white-space: nowrap;}
.meter {display:flex; align-items:center; gap:8px; min-width: 110px;}
.meter .bar {flex:1; height:6px; border-radius:3px; background:#eef1ed; overflow:hidden;}
.meter .bar i {display:block; height:100%; background: var(--g600); border-radius:3px;}
.meter span {font-size: 12px; color: var(--ink2); font-variant-numeric: tabular-nums; min-width: 32px; text-align: right;}
.verdict {display:inline-flex; align-items:center; gap:6px; font-size: 13px; white-space: nowrap; font-weight: 500;}
.verdict.ok {color: var(--g700);} .verdict.miss {color: var(--red);} .verdict.warn {color: #b45309;}
.verdict small {color: var(--ink3); font-size: 12px; font-weight: 400;}

/* ---------- misc */
.big {font-size: 22px; font-weight: 600; color: var(--g700); letter-spacing: -0.015em; line-height: 1.25; margin: 4px 0;}
.muted {color: var(--ink2); font-size: 13px; line-height: 1.55;}
.note {color: var(--ink2); font-size: 13px; line-height: 1.5;}
.timer {font-size: 40px; font-weight: 600; color: #fff; text-align:center; letter-spacing: .01em;
  font-variant-numeric: tabular-nums; margin: 18px 0 18px;}
.dark-foot {color: #a7f3c4; font-size: 12px; text-align: center;}
.legend {display:flex; gap:16px; justify-content:center; flex-wrap:wrap; font-size: 12px; color: var(--ink2);}
.legend i {display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align: -1px;}
.empty {color: var(--ink3); font-size: 13px; padding: 24px 16px; text-align:center; border: 1px dashed #d5dbd4;
  border-radius: 12px; background: #fbfcfa;}
.promo {background: linear-gradient(160deg, #1b7a44 0%, #13502e 60%, #0c3a22 100%); border-radius: 14px; padding: 16px;
  color: #fff; margin-top: 12px;}
.promo .h {font-weight: 600; font-size: 15px; line-height: 1.3;}
.promo .s {font-size: 12px; color: #c6f0d6; margin: 6px 0 10px; line-height: 1.45;}
.promo code {display:block; background: rgba(0,0,0,.22); color: #e3f4e9; padding: 8px 10px; border-radius: 8px;
  font-size: 11px; white-space: pre-wrap;}
.promo a {display:block; text-align:center; margin-top: 10px; background:#fff; color: var(--g800) !important;
  text-decoration:none; border-radius: 8px; padding: 7px 0; font-weight: 600; font-size: 13px;}
[class*="st-key-card-r1-"] {min-height: 330px;}
[class*="st-key-card-r2-"], [class*="st-key-card-dark-engine"] {min-height: 330px;}
[class*="st-key-card-scn-"] {min-height: 184px;}
.scn {display:flex; align-items:center; gap:10px;}
.scn .ic {width:36px; height:36px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  background: color-mix(in srgb, var(--c) 10%, white); color: var(--c); flex: 0 0 36px;}
.scn .n {font-size: 14.5px; font-weight: 600; color: var(--ink); line-height: 1.25;}
.scn-d {font-size: 13px; color: var(--ink2); line-height: 1.45; min-height: 38px;}
</style>
"""


def style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------- components
def card(key: str, height: Optional[int] = None):
    kw = {"height": height} if height else {}
    return st.container(key=f"card-{key}", border=False, **kw)


def card_title(title: str, subtitle: str = "") -> None:
    sub = f'<span class="s">{esc(subtitle)}</span>' if subtitle else ""
    st.markdown(f'<div class="ct"><span class="t">{esc(title)}</span>{sub}</div>', unsafe_allow_html=True)


def header(title: str, subtitle: str, meta: dict, actions: Optional[Callable] = None) -> None:
    status = engine_status(meta)
    src = "Live capture" if meta.get("source") == "live" else "Simulated traffic"
    mode = "Enforcing iptables" if meta.get("iptables") == "enforcing" else "Shadow mode · iptables dry-run"
    learn = "Online learning on" if meta.get("online") else "Online learning off"
    strip = (f'<div class="status"><span><i class="led {status}"></i><b>{status.capitalize()}</b></span>'
             f'<span>{src}</span><span>{mode}</span><span>{learn}</span>'
             f'<span class="tnum">t = {meta.get("tick", 0):,} s</span></div>')
    left, right = st.columns([3, 1.3], vertical_alignment="top")
    left.markdown(f'<div class="ph"><h1>{esc(title)}</h1><div class="sub">{esc(subtitle)}</div>{strip}</div>',
                  unsafe_allow_html=True)
    if actions:
        with right:
            actions()


def stats(items: Sequence[tuple]) -> None:
    """items: (label, value, unit, foot_html, tone). The first one is the hero card."""
    cells = []
    for i, (label, value, unit, foot, tone) in enumerate(items):
        u = f"<small>{esc(unit)}</small>" if unit else ""
        f = f'<div class="foot {tone or ""}">{foot}</div>' if foot else ""
        cells.append(f'<div class="stat{" hero" if i == 0 else ""}"><div class="lab">{esc(label)}</div>'
                     f'<div class="val">{esc(value)}{u}</div>{f}</div>')
    n = len(items)
    per_row = {5: 5, 6: 3}.get(n, min(n, 4))
    cols = "" if n == 4 else f' style="grid-template-columns:repeat({per_row},minmax(0,1fr))"'
    st.markdown(f'<div class="stats"{cols}>{"".join(cells)}</div>', unsafe_allow_html=True)


def action_tag(action: str) -> str:
    cls, label = {"BLOCK": ("block", "Blocked"), "RATE_LIMIT": ("limit", "Rate-limited"),
                  "ALLOW": ("allow", "Allowed")}.get(action, ("muted", str(action)))
    return f'<span class="tag {cls}"><span class="d"></span>{label}</span>'


def pattern(p: Optional[str]) -> str:
    p = p or ""
    c = PATTERN_COLORS.get(p, "#64748b")
    name = p[:1].upper() + p[1:] if p else "Unclassified"
    return (f'<span class="pat" style="--c:{c}"><span class="ic">{icon(PATTERN_ICON.get(p, "unknown"), 14)}</span>'
            f'{esc(name)}</span>')


def list_item(icon_name: str, color: str, title: str, sub: str, right: str = "", mono: bool = False) -> str:
    return (f'<div class="li"><div class="ic" style="--c:{color}">{icon(icon_name, 17)}</div><div class="m">'
            f'<div class="a{" mono" if mono else ""}">{title}</div><div class="b">{sub}</div></div>{right}</div>')


def html_list(items: List[str], empty: str = "Nothing here yet.") -> None:
    st.markdown("".join(items) if items else f'<div class="empty">{esc(empty)}</div>', unsafe_allow_html=True)


def meter(v: float, vmax: float, fmt: str = "{:.2f}") -> str:
    w = 0 if vmax <= 0 else max(0, min(100, 100 * v / vmax))
    return f'<div class="meter"><div class="bar"><i style="width:{w:.0f}%"></i></div><span>{fmt.format(v)}</span></div>'


def table(rows: List[Dict[str, str]], columns: List[tuple], max_height: Optional[int] = None,
          empty: str = "No rows.") -> None:
    """columns: (key, header, td_class). Cell values are trusted HTML; escape before passing."""
    if not rows:
        st.markdown(f'<div class="empty">{esc(empty)}</div>', unsafe_allow_html=True)
        return
    th = "".join(f'<th class="{cls}">{esc(h)}</th>' for _, h, cls in columns)
    body = "".join("<tr>" + "".join(f'<td class="{cls}">{r.get(k, "")}</td>' for k, _, cls in columns) + "</tr>"
                   for r in rows)
    style_ = f' style="max-height:{max_height}px"' if max_height else ""
    st.markdown(f'<div class="tbl-wrap"{style_}><table class="tbl"><thead><tr>{th}</tr></thead>'
                f'<tbody>{body}</tbody></table></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- SVG charts
_HATCH = ('<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" '
          'patternTransform="rotate(45)"><rect width="8" height="8" fill="#f8faf7"/>'
          '<line x1="0" y1="0" x2="0" y2="8" stroke="#c9d0c8" stroke-width="3"/></pattern></defs>')
_SVG_FONT = 'font-family="Inter, ui-sans-serif, system-ui, sans-serif"'


def pill_bars(values: Sequence[float], labels: Sequence[str], highlight: Optional[int] = None,
              height: int = 230, value_fmt: str = "{:,.0f}") -> None:
    n = len(values)
    if n == 0:
        st.markdown('<div class="empty">Waiting for data…</div>', unsafe_allow_html=True)
        return
    W, top, bottom = 700, 40, 26
    slot = W / n
    bw = min(72, slot * 0.7)
    vmax = max(max(values), 1e-9)
    shades = [T["g500"], T["g700"], T["g300"], T["g800"]]
    parts = [f'<svg viewBox="0 0 {W} {height}" width="100%" role="img" aria-label="Threat activity" {_SVG_FONT}>',
             _HATCH]
    for i, (v, lab) in enumerate(zip(values, labels)):
        x = i * slot + (slot - bw) / 2
        h_avail = height - top - bottom
        h = max(bw, h_avail * (0.42 + 0.58 * v / vmax)) if v > 0 else h_avail * 0.8
        y = top + h_avail - h
        fill = "url(#hatch)" if v <= 0 else (T["g800"] if i == highlight else shades[i % len(shades)])
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="{bw / 2:.1f}" fill="{fill}">'
                     f'<title>{esc(lab)}: {value_fmt.format(v)}</title></rect>')
        if i == highlight and v > 0:
            txt = value_fmt.format(v)
            bwid = 14 + 7 * len(txt)
            parts.append(f'<rect x="{x + bw / 2 - bwid / 2:.1f}" y="{y - 27:.1f}" width="{bwid}" height="20" rx="6" '
                         f'fill="#fff" stroke="{T["line"]}"/><text x="{x + bw / 2:.1f}" y="{y - 13:.1f}" '
                         f'text-anchor="middle" font-size="11.5" font-weight="600" fill="{T["g800"]}">{esc(txt)}</text>')
        parts.append(f'<text x="{x + bw / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="12" '
                     f'fill="{T["ink3"]}">{esc(lab)}</text>')
    parts.append("</svg>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def gauge(fraction: float, caption: str, legend: Sequence[tuple], height: int = 196) -> None:
    f = 0.0 if fraction != fraction else max(0.0, min(1.0, fraction))
    cx, cy, r, sw = 160, 160, 116, 40

    def pt(frac):
        a = math.pi * (1 - frac)
        return cx + r * math.cos(a), cy - r * math.sin(a)

    x0, y0 = pt(0)
    x1, y1 = pt(1)
    track = (f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}" stroke="url(#hatch)" '
             f'stroke-width="{sw}" fill="none"/>')
    arc = ""
    if f > 0.001:
        xm, ym = pt(min(f, 0.999))
        arc = (f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {xm:.1f},{ym:.1f}" stroke="{T["g700"]}" '
               f'stroke-width="{sw}" fill="none" stroke-linecap="round"/>')
    txt = "—" if fraction != fraction else f"{100 * f:.0f}%"
    svg = (f'<svg viewBox="0 0 320 {height}" width="100%" style="max-width:360px;display:block;margin:4px auto 0" '
           f'role="img" aria-label="{esc(caption)}: {txt}" {_SVG_FONT}>{_HATCH}{track}{arc}'
           f'<text x="{cx}" y="{cy - 8}" text-anchor="middle" font-size="40" font-weight="600" fill="{T["ink"]}" '
           f'letter-spacing="-1">{txt}</text><text x="{cx}" y="{cy + 16}" text-anchor="middle" font-size="12" '
           f'fill="{T["ink3"]}">{esc(caption)}</text></svg>')
    leg = "".join(f'<span><i style="background:{c}"></i>{esc(t)}</span>' for t, c in legend)
    st.markdown(svg + f'<div class="legend">{leg}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------- Altair charts
def _theme(c):
    return c.configure_view(strokeWidth=0).configure_axis(
        labelColor=T["ink3"], titleColor=T["ink2"], gridColor="#eef1ed", domainColor=T["line"], tickColor=T["line"],
        labelFont="Inter", titleFont="Inter", titleFontWeight=500, labelFontSize=11, titleFontSize=12,
    ).configure_legend(labelColor=T["ink2"], labelFont="Inter", labelFontSize=12, symbolType="circle", symbolSize=60)


def chart(df: pd.DataFrame, colors: dict, kind: str = "line", y_title: str = "", height: int = 220,
          stack: bool = False, x: str = "tick", y_format: str = ",.3~f") -> None:
    if df.empty:
        st.markdown('<div class="empty">Waiting for data…</div>', unsafe_allow_html=True)
        return
    long = df.reset_index().melt(x, var_name="series", value_name="value")
    order = list(colors)
    base = alt.Chart(long).transform_calculate(
        series_order=f"indexof({json.dumps(order)}, datum.series)"
    ).encode(
        x=alt.X(f"{x}:Q", title="t (s)" if x == "tick" else x, axis=alt.Axis(grid=False, format="d", tickMinStep=1)),
        y=alt.Y("value:Q", title=y_title, stack="zero" if stack else None, axis=alt.Axis(format=y_format, tickCount=4)),
        color=alt.Color("series:N", scale=alt.Scale(domain=order, range=list(colors.values())),
                        legend=alt.Legend(orient="top", title=None, direction="horizontal")),
        order=alt.Order("series_order:Q"),
        tooltip=[alt.Tooltip(f"{x}:Q", title="t"), "series:N", alt.Tooltip("value:Q", format=y_format)],
    )
    mark = base.mark_area(opacity=0.9, interpolate="linear") if kind == "area" \
        else base.mark_line(strokeWidth=2, interpolate="monotone")
    st.altair_chart(_theme(mark.properties(height=height)), use_container_width=True)


def bars(df: pd.DataFrame, colors: dict, y_title: str = "", fmt: str = "%") -> None:
    long = df.rename_axis("label").reset_index().melt("label", var_name="series", value_name="value")
    c = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("label:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=110)),
        xOffset=alt.XOffset("series:N", sort=list(colors)),
        y=alt.Y("value:Q", title=y_title, axis=alt.Axis(format=fmt, tickCount=5)),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                        legend=alt.Legend(orient="top", title=None, direction="horizontal")),
        tooltip=["label", "series", alt.Tooltip("value:Q", format=".1%")],
    )
    st.altair_chart(_theme(c.properties(height=280)), use_container_width=True)
