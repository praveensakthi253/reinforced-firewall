"""Adaptive RL Firewall: SOC dashboard.

    streamlit run streamlit_app.py

If no firewall engine is running (`python -m rlfw serve`), one is started
inside this process on simulated traffic, so this single command is a
complete, self-contained demo (and deployable to Streamlit Community Cloud).
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="RL Firewall · Security Console", page_icon=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard", "assets", "icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")

from dashboard import views  # noqa: E402
from dashboard.common import ASSETS, REPO_URL, engine_status, ensure_engine, style  # noqa: E402

style()
st.logo(os.path.join(ASSETS, "logo.svg"), icon_image=os.path.join(ASSETS, "icon.svg"), size="large")
meta = ensure_engine()

PAGES = {
    "overview": st.Page(views.overview, title="Overview", icon=":material/dashboard:", default=True),
    "threats": st.Page(views.threats, title="Threats & response", icon=":material/shield:", url_path="threats"),
    "lab": st.Page(views.attack_lab, title="Attack lab", icon=":material/science:", url_path="lab"),
    "model": st.Page(views.model_page, title="Model & learning", icon=":material/psychology:", url_path="model"),
    "benchmark": st.Page(views.benchmark, title="Benchmark", icon=":material/leaderboard:", url_path="benchmark"),
}
st.session_state["_pages"] = PAGES
nav = st.navigation({
    "Menu": [PAGES["overview"], PAGES["threats"], PAGES["lab"], PAGES["model"]],
    "General": [PAGES["benchmark"]],
})

with st.sidebar:
    with st.expander("Display settings"):
        st.slider("Refresh every (s)", 1, 10, 2, key="refresh")
        st.slider("Rolling window (s)", 10, 120, 30, key="window")
        st.slider("History shown (s)", 100, 2000, 400, step=100, key="history")
    status = engine_status(meta)
    link = (f'<a href="{REPO_URL}" target="_blank" rel="noopener">View source on GitHub</a>' if REPO_URL else "")
    st.markdown(
        f'<div class="promo"><div class="h">Run it on your own network</div>'
        f'<div class="s">Engine {status} · {meta.get("source", "sim")} traffic · iptables '
        f'{meta.get("iptables", "dry-run")}</div>'
        f'<code>sudo python -m rlfw serve \\\n  --source live</code>{link}</div>',
        unsafe_allow_html=True)

nav.run()
