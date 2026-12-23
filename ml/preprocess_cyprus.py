from pathlib import Path
import numpy as np
import pandas as pd

SRC = Path.home() / "Leakage-Repairs-Dataset" / "data"
OUT = Path(__file__).resolve().parents[1] / "data" / "cyprus_daily_night_flow.csv"

rep = pd.read_csv(SRC / "processed_reports_data" / "leak_reports.csv", parse_dates=["timestamp"])
frames = []
for i in range(1, 7):
    area = f"Area_{i}"
    f = pd.read_csv(SRC / "raw_flow_data" / f"{area}.csv")
    f["result_time"] = pd.to_datetime(f["result_time"], format="mixed")
    f = f.sort_values("result_time").drop_duplicates("result_time").set_index("result_time")
    flow = f["Flow"].where(f["Flow"] > 0)          # zero/negative treated as sensor error
    night = flow.between_time("03:00", "05:00").resample("D")
    d = pd.DataFrame({"night_flow": night.median(), "readings": night.count()})
    d.loc[d.readings < 12, "night_flow"] = np.nan  # under half of the 2-hour window
    r = rep[rep.area == area]
    d["repairs"] = r.groupby(r.timestamp.dt.normalize()).size().reindex(d.index, fill_value=0)
    d.insert(0, "area", area)
    frames.append(d.rename_axis("date").reset_index())

out = pd.concat(frames, ignore_index=True)
out.to_csv(OUT, index=False)
print(out.groupby("area").agg(days=("date", "size"),
                              missing_days=("night_flow", lambda x: x.isna().sum()),
                              median_night_flow=("night_flow", "median"),
                              repairs=("repairs", "sum")))
print("saved:", OUT)