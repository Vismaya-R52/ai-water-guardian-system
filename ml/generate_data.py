"""
SYNTHETIC data generator for AI Water Guardian System.
Output is simulated for software testing only. It is NOT real school data
and must not be presented as validation.
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

DAYS = 30
START = "2026-01-05 00:00"          # a Monday
HOLIDAYS = {14}                      # day index of a weekday holiday
CAPACITY_L = 1000.0                  # tank capacity in litres

idx = pd.date_range(START, periods=DAYS * 24 * 60, freq="min")
n = len(idx)
day = np.arange(n) // 1440
minute = np.arange(n) % 1440
dow = idx.dayofweek.values
school_day = (dow < 5) & ~np.isin(day, list(HOLIDAYS))

# --- normal usage pattern (litres per minute) ---
flow = np.full(n, 0.05)              # night / closed baseline
in_class = school_day & (minute >= 540) & (minute < 960)        # 09:00-16:00
flow[in_class] = 1.0
flow[school_day & (minute >= 630) & (minute < 645)] = 6.0       # 10:30 break
flow[school_day & (minute >= 750) & (minute < 795)] = 8.0       # 12:30 lunch
flow[school_day & (minute >= 900) & (minute < 910)] = 4.0       # 15:00 break
flow = flow * rng.normal(1.0, 0.15, n) + rng.normal(0, 0.03, n)
flow = np.clip(flow, 0, None)

# --- injected anomalies: (day, start_minute, duration_min, extra_flow, tank_loss, type) ---
events = [
    (3, 120, 180, 2.5, 0.0, "night_leak"),
    (6, 600, 240, 3.0, 0.0, "weekend_usage"),
    (11, 1200, 120, 2.0, 0.0, "evening_leak"),
    (18, 570, 90, 4.0, 0.0, "class_time_burst"),
    (21, 810, 120, 0.0, 4.0, "tank_leak"),
    (26, 840, 60, 5.0, 0.0, "weekend_burst"),
    (28, 1380, 120, 3.0, 0.0, "night_leak"),
]
is_anomaly = np.zeros(n, dtype=int)
anomaly_type = np.array([""] * n, dtype=object)
tank_loss = np.zeros(n)
for d, s, dur, extra, loss, kind in events:
    a = d * 1440 + s
    b = a + dur
    flow[a:b] += extra
    tank_loss[a:b] += loss
    is_anomaly[a:b] = 1
    anomaly_type[a:b] = kind

# --- tank level simulation (pump refills when low) ---
level = np.zeros(n)
current = 800.0
refilling = False
for i in range(n):
    if current < 300:
        refilling = True
    if current >= 900:
        refilling = False
    inflow = 15.0 if refilling else 0.0
    current = min(CAPACITY_L, max(0.0, current + inflow - flow[i] - tank_loss[i]))
    level[i] = current

df = pd.DataFrame({
    "timestamp": idx,
    "flow_lpm": flow.round(3),
    "level_pct": (level / CAPACITY_L * 100).round(2),
    "is_anomaly": is_anomaly,
    "anomaly_type": anomaly_type,
})

out = Path(__file__).resolve().parents[1] / "data" / "synthetic_water_data.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows to {out}")
print(f"Anomalous minutes: {int(df.is_anomaly.sum())}")