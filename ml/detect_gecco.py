from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(Path.home() / "gecco" / "1_gecco2018_water_quality.csv", parse_dates=["Time"])
d = d.sort_values("Time").reset_index(drop=True)
y = d.EVENT.astype(bool)
cut = int(len(d) * 0.7)
train, test = slice(0, cut), slice(cut, None)

# score: distance from the previous 24 hours' normal
scores = {}
for c, floor in {"pH": 0.05, "Trueb": 0.005, "Leit": 2.0}.items():
    past = d[c].shift(1).rolling(1440, min_periods=360)
    spread = (past.quantile(0.75) - past.quantile(0.25)) / 1.349
    scores[c] = (d[c] - past.median()).abs() / np.maximum(spread, floor)
z = pd.DataFrame(scores).max(axis=1)

def persist(f):
    return f.astype(int).rolling(10).sum() == 10

def metrics(p, part):
    p, t = p.iloc[part], y.iloc[part]
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    return dict(precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(tp + fn, 1), 3),
                f1=round(2 * tp / max(2 * tp + fp + fn, 1), 3))

fixed = persist((d.pH < 6.5) | (d.pH > 8.5) | (d.Trueb > 1))
k = max([3, 4, 5, 6, 8, 10], key=lambda k: metrics(persist(z > k), train)["f1"])
out = pd.DataFrame([dict(detector="fixed limits", **metrics(fixed, test)),
                    dict(detector=f"rolling baseline k={k}", **metrics(persist(z > k), test))])
print("event minutes: train", y.iloc[train].sum(), "test", y.iloc[test].sum())
print(out.to_string(index=False))
out.to_csv(ROOT / "ml" / "results_gecco.csv", index=False)