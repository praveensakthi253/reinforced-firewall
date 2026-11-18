"""Robustness check: evaluate the trained model on several unseen traffic seeds
and report mean ± std, so results are not a single lucky draw.

    python scripts/multi_seed.py --seeds 2000 2001 2002 2003 2004
"""
import argparse
import json
import tempfile
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from rlfw.evaluate import evaluate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/dqn.keras")
ap.add_argument("--seeds", type=int, nargs="+", default=[2000, 2001, 2002, 2003, 2004])
ap.add_argument("--ticks", type=int, default=1500)
ap.add_argument("--out", default="results/multi_seed.json")
a = ap.parse_args()

rows = {}
for s in a.seeds:
    r = evaluate(a.model, ticks=a.ticks, seed=s, out_path=os.path.join(tempfile.gettempdir(), f"rlfw_eval_{s}.json"), verbose=False)
    for summ in r["summary"]:
        d = rows.setdefault(summ["policy"], {k: [] for k in ("f1", "precision", "recall", "fpr",
                                                             "dns_exfiltration", "low_and_slow_scan",
                                                             "http_flood", "benign_pkts_dropped_pct")})
        for k in ("f1", "precision", "recall", "fpr", "benign_pkts_dropped_pct"):
            d[k].append(summ[k])
        for k in ("dns_exfiltration", "low_and_slow_scan", "http_flood"):
            v = summ["detection_rate_by_label"].get(k)
            if v is not None:
                d[k].append(v)
    print(f"seed {s} done", flush=True)

agg = {p: {k: (round(float(np.mean(v)), 4), round(float(np.std(v)), 4)) for k, v in d.items() if v}
       for p, d in rows.items()}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"seeds": a.seeds, "ticks": a.ticks, "mean_std": agg}, open(a.out, "w"), indent=2)

names = list(agg)
print("\n| Metric (mean ± std over %d seeds) | " % len(a.seeds) + " | ".join(names) + " |")
print("|---|" + "---|" * len(names))
for k in ("f1", "precision", "recall", "fpr", "benign_pkts_dropped_pct",
          "http_flood", "low_and_slow_scan", "dns_exfiltration"):
    cells = []
    for p in names:
        m = agg[p].get(k)
        cells.append(f"{m[0]:.3f} ± {m[1]:.3f}" if m else "n/a")
    print(f"| {k} | " + " | ".join(cells) + " |")
