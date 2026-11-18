#!/bin/sh
# demo           : dashboard with an embedded engine on simulated traffic (iptables dry-run)
# live-iptables  : engine on simulated traffic ENFORCING real iptables rules in this container
# sniff          : engine on this container's real traffic, shadow mode (needs --net host + NET_RAW/NET_ADMIN)
# anything else  : passed to `python -m rlfw`
set -e
[ -f models/dqn.keras ] || python -m rlfw train --episodes 40
DASH="python -m streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501"
case "$1" in
  demo)          exec $DASH ;;
  live-iptables) python -m rlfw serve --enforce & sleep 3; RLFW_EMBED=0 exec $DASH ;;
  sniff)         python -m rlfw serve --source live ${IFACE:+--iface $IFACE} & sleep 3; RLFW_EMBED=0 exec $DASH ;;
  *)             exec python -m rlfw "$@" ;;
esac
