#!/bin/sh
set -e
[ -f models/dqn.keras ] || python -m rlfw train --episodes 40
case "$1" in
  demo)          python -m rlfw live --delay 0.3 & ;;
  live-iptables) python -m rlfw live --delay 0.3 --apply-iptables & ;;
  *)             exec python -m rlfw "$@" ;;
esac
exec python -m streamlit run dashboard/app.py --server.headless true --server.address 0.0.0.0 --server.port 8501
