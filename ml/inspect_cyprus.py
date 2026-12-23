from pathlib import Path
import pandas as pd

ROOT = Path.home() / "Leakage-Repairs-Dataset" / "data"
rep = pd.read_csv(ROOT / "processed_reports_data" / "leak_reports.csv", parse_dates=["timestamp"])

for i in range(1, 7):
    f = pd.read_csv(ROOT / "raw_flow_data" / f"Area_{i}.csv")
    f["result_time"] = pd.to_datetime(f["result_time"], format="mixed")
    f = f.sort_values("result_time")
    night = f.set_index("result_time").between_time("03:00", "05:00")["Flow"]
    r = rep[rep.area == f"Area_{i}"]
    print(f"Area_{i}: {len(f)} rows | {f.result_time.min():%Y-%m-%d} to {f.result_time.max():%Y-%m-%d} "
          f"| missing {f.Flow.isna().sum()} | negative {(f.Flow < 0).sum()} | zero {(f.Flow == 0).sum()} "
          f"| night median {night.median():.1f} | repairs {len(r)}")
print(rep.severity.value_counts(dropna=False))