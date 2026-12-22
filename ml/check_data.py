"""
Quick data-quality check for a time-series CSV (works for synthetic and real data).
Usage:  python ml\\check_data.py data\\synthetic_v2_multischool.csv
Reports: missing values, duplicate timestamps, time order, gaps, and out-of-range values.
"""
import sys
import pandas as pd

RANGES = {"level_pct": (0, 100), "flow_in_lpm": (0, 5000), "flow_out_lpm": (0, 5000),
          "flow_lpm": (0, 5000), "pump_on": (0, 1)}

path = sys.argv[1]
df = pd.read_csv(path, parse_dates=["timestamp"])
group = "school_id" if "school_id" in df.columns else None
print(f"{path}: {len(df)} rows, {df.shape[1]} columns")
print("missing values per column:", {c: int(n) for c, n in df.isna().sum().items() if n} or "none")

for name, g in (df.groupby(group) if group else [("all", df)]):
    ts = g["timestamp"]
    step = ts.diff().dropna()
    print(f"[{name}] duplicates: {int(ts.duplicated().sum())} | sorted: {ts.is_monotonic_increasing} "
          f"| step: {step.mode().iloc[0]} | gaps larger than step: {int((step > step.mode().iloc[0]).sum())}")
bad = {c: int(((df[c] < lo) | (df[c] > hi)).sum()) for c, (lo, hi) in RANGES.items() if c in df.columns}
print("out-of-range values:", {k: v for k, v in bad.items() if v} or "none")