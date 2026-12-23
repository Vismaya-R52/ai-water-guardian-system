"""Water-quality detector comparison on SYNTHETIC data (not real measurements).
Run from the project folder:  python ml\\compare_wq.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["ph", "turbidity_ntu", "tds_ppm"]
FLOOR = {"ph": 0.05, "turbidity_ntu": 0.08, "tds_ppm": 5.0}   # minimum spread per sensor
PERSIST = 10   # minutes

df = pd.read_csv(ROOT / "data" / "synthetic_water_v2.csv", parse_dates=["timestamp"])
cut = df.timestamp.min() + (df.timestamp.max() - df.timestamp.min()) * 0.7


def persist(flag):
    return flag.astype(int).rolling(PERSIST).min().fillna(0).astype(bool)


def detect(g):
    # A: fixed limits (IS 10500 acceptable values)
    a = (g.ph < 6.5) | (g.ph > 8.5) | (g.turbidity_ntu > 1) | (g.tds_ppm > 500)
    # B: deviation from each school's own normal, learned on training period only
    tr = g[g.timestamp < cut]
    z = {}
    for c in COLS:
        med = tr[c].median()
        spread = max(1.4826 * (tr[c] - med).abs().median(), FLOOR[c])
        z[c] = (g[c] - med).abs() / spread
    z = pd.DataFrame(z).max(axis=1)
    # tune k on training period
    def f1(p, y):
        return 2 * (p & y).sum() / max(p.sum() + y.sum(), 1)
    y = tr.wq_anomaly == 1
    k = max([3, 4, 5, 6, 8], key=lambda k: f1(persist(z > k)[tr.index], y))
    return {"A fixed limits": persist(a), "B school baseline": persist(z > k)}


res = {}
for _, g in df.groupby("school_id"):
    g = g.sort_values("timestamp").reset_index(drop=True)
    test = g.timestamp >= cut
    y = (g.wq_anomaly == 1)
    event = (g.wq_anomaly_type.fillna("") != g.wq_anomaly_type.fillna("").shift()).cumsum()
    for name, p in detect(g).items():
        r = res.setdefault(name, dict(tp=0, fp=0, fn=0, days=0, types={}))
        r["tp"] += int((p & y & test).sum())
        r["fp"] += int((p & ~y & test).sum())
        r["fn"] += int((~p & y & test).sum())
        r["days"] += g[test].timestamp.dt.date.nunique()
        for _, e in g[test & y].groupby(event):
            t = r["types"].setdefault(e.wq_anomaly_type.iloc[0], [0, 0])
            t[0] += int(p[e.index].any()); t[1] += 1

rows = []
for name, r in res.items():
    tp, fp, fn = r["tp"], r["fp"], r["fn"]
    rows.append(dict(detector=name,
                     precision=round(tp / max(tp + fp, 1), 3),
                     recall=round(tp / max(tp + fn, 1), 3),
                     f1=round(2 * tp / max(2 * tp + fp + fn, 1), 3),
                     false_alarm_min_per_day=round(fp / r["days"], 2),
                     events_found=" ".join(f"{k}:{a}/{b}" for k, (a, b) in r["types"].items())))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(ROOT / "ml" / "results_wq.csv", index=False)