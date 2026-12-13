"""Baseline A: fixed-threshold detector on SYNTHETIC data."""
from utils import load_data, chrono_split, evaluate

df = load_data()
_, test = chrono_split(df)          # fixed threshold needs no training
n_days = len(test) / 1440

print(f"Test set: {len(test)} minutes, {int(test.is_anomaly.sum())} anomalous minutes")
print(f"{'threshold':>10} {'precision':>10} {'recall':>8} {'f1':>6} {'false_alarm_min/day':>20}")

for thr in [2, 3, 5, 7, 9]:
    pred = (test["flow_lpm"] > thr).astype(int)
    r = evaluate(test["is_anomaly"], pred, n_days)
    print(f"{thr:>10} {r['precision']:>10} {r['recall']:>8} {r['f1']:>6} {r['false_alarm_min_per_day']:>20}")