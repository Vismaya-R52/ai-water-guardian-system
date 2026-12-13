"""Compare detectors on SYNTHETIC data (chronological split)."""
import numpy as np
from sklearn.ensemble import IsolationForest
from utils import load_data, chrono_split, evaluate

df = load_data()

# schedule keys: 15-minute slot of the day, weekday/weekend
df["bucket"] = ((df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute) // 15).astype("int64")
df["weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype("int64")
df["flow_s"] = df["flow_lpm"].rolling(3, min_periods=1).mean()   # uses past values only

train, test = chrono_split(df)
n_days = len(test) / 1440
rows = {}

# B: Isolation Forest, flow + level, no schedule information
feats = ["flow_lpm", "level_pct"]
iso = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
iso.fit(train[feats])
pred_b = (iso.predict(test[feats]) == -1).astype(int)
rows["B: Isolation Forest"] = evaluate(test["is_anomaly"], pred_b, n_days)

# D: schedule-aware profile (median and spread per slot, learned from training data only)
mad = lambda x: np.median(np.abs(x - np.median(x)))
profile = (train.groupby(["weekend", "bucket"])["flow_s"]
                .agg(median="median", mad=mad).reset_index())
t = test.merge(profile, on=["weekend", "bucket"], how="left")
spread = np.maximum(t["mad"].fillna(0) * 1.4826, 0.3)
z = (t["flow_s"] - t["median"]) / spread
persistent = z.rolling(10).min().fillna(0)            # must stay high for 10 minutes

for k in [3, 5, 8]:
    pred_d = (persistent > k).astype(int).values
    rows[f"D: schedule-aware (k={k})"] = evaluate(t["is_anomaly"], pred_d, n_days)

print(f"{'model':<30}{'precision':>10}{'recall':>8}{'f1':>7}{'false_min/day':>15}")
for name, r in rows.items():
    print(f"{name:<30}{r['precision']:>10}{r['recall']:>8}{r['f1']:>7}{r['false_alarm_min_per_day']:>15}")