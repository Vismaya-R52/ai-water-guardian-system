from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path.home() / "Leakage-Repairs-Dataset" / "data"
HORIZON = 30   # days after an alert in which a High-severity repair counts as a match

d = pd.read_csv(ROOT / "data" / "cyprus_daily_night_flow.csv", parse_dates=["date"])
rep = pd.read_csv(SRC / "processed_reports_data" / "leak_reports.csv", parse_dates=["timestamp"])
rep = rep[rep.severity == "High"]

rows, flags = [], []
for area, g in d.groupby("area"):
    g = g.sort_values("date").reset_index(drop=True)
    past = g.night_flow.shift(1).rolling(30, min_periods=15)
    base = past.median()
    spread = (past.quantile(0.75) - past.quantile(0.25)) / 1.349
    z = (g.night_flow - base) / np.maximum(spread, 0.05 * base)
    g["alert"] = (z > 3).astype(int).rolling(3).sum() == 3      # high for 3 days in a row
    starts = g.date[g.alert & ~g.alert.shift(1, fill_value=False)]
    days = rep[rep.area == area].timestamp.dt.normalize()
    match = lambda t: ((days >= t) & (days <= t + pd.Timedelta(days=HORIZON))).any()
    hit = sum(match(t) for t in starts)
    usable = g.date[(g.index >= 30) & (g.date <= g.date.max() - pd.Timedelta(days=HORIZON))]
    rows.append(dict(area=area, alerts=len(starts), matched=int(hit),
                     matched_frac=round(hit / len(starts), 2) if len(starts) else np.nan,
                     chance_frac=round(np.mean([match(t) for t in usable]), 2)))
    flags.append(g)

res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv(ROOT / "ml" / "results_cyprus.csv", index=False)
pd.concat(flags).to_csv(ROOT / "data" / "cyprus_alerts.csv", index=False)