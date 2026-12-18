import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from utils import load_data, chrono_split

st.set_page_config(page_title="AI Water Guardian", layout="wide")
st.title("AI Water Guardian System")
st.warning("SIMULATED DATA. Readings below come from a synthetic dataset, "
           "not from real sensors or a real school.")


@st.cache_data
def prepare():
    df = load_data()
    df["bucket"] = ((df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute) // 15).astype("int64")
    df["weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype("int64")
    df["flow_s"] = df["flow_lpm"].rolling(3, min_periods=1).mean()
    train, _ = chrono_split(df)
    mad = lambda x: np.median(np.abs(x - np.median(x)))
    profile = (train.groupby(["weekend", "bucket"])["flow_s"]
                    .agg(median="median", mad=mad).reset_index())
    t = df.merge(profile, on=["weekend", "bucket"], how="left")
    spread = np.maximum(t["mad"].fillna(0) * 1.4826, 0.3)
    t["z"] = (t["flow_s"] - t["median"]) / spread
    t["persistent"] = t["z"].rolling(10).min().fillna(0)
    t["date"] = t["timestamp"].dt.date
    return t, len(train)


t, n_train = prepare()

st.sidebar.header("Settings")
k = st.sidebar.slider("Alert sensitivity (lower = more alerts)", 3, 8, 5)
t["detected"] = (t["persistent"] > k).astype(int)

dates = sorted(t["date"].unique())
with_alerts = t[t["detected"] == 1]["date"].unique()
default = dates.index(sorted(with_alerts)[0]) if len(with_alerts) else 0
day = st.sidebar.selectbox("Day to view", dates, index=default)
st.sidebar.caption(f"Learned pattern uses the first {n_train} minutes (first 70%). "
                   "Days inside that period are in-sample.")

d = t[t["date"] == day]
c1, c2, c3 = st.columns(3)
c1.metric("Minutes flagged today", int(d["detected"].sum()))
c2.metric("Injected fault minutes (ground truth)", int(d["is_anomaly"].sum()))
c3.metric("Peak flow (L/min)", round(float(d["flow_lpm"].max()), 2))

st.subheader("Flow rate")
fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(d["timestamp"], d["flow_lpm"], lw=0.8, label="flow")
ax.fill_between(d["timestamp"], 0, max(d["flow_lpm"].max(), 1),
                where=d["is_anomaly"] == 1, color="red", alpha=0.15,
                label="injected fault (ground truth)")
hit = d[d["detected"] == 1]
ax.scatter(hit["timestamp"], hit["flow_lpm"], color="red", s=6, label="flagged by model")
ax.set_ylabel("L/min")
ax.legend(loc="upper right")
st.pyplot(fig)

st.subheader("Tank level")
st.line_chart(d.set_index("timestamp")["level_pct"])

st.subheader("Latest alert")
if len(hit):
    r = hit.iloc[-1]
    st.error(
        f"Possible unusual water consumption at {r['timestamp']:%H:%M}.\n\n"
        f"Reason: flow is {r['flow_lpm']:.1f} L/min, while the learned pattern for "
        f"this time slot is about {r['median']:.1f} L/min.\n\n"
        "Suggested action: inspect the pipeline and tank. The cause is not confirmed."
    )
else:
    st.success("No unusual flow flagged for this day.")

st.subheader("School Water Health Index (SWHI)")
st.info("Not yet defined. Planned work.")

st.subheader("Model comparison (synthetic data)")
res = ROOT / "ml" / "results.md"
st.markdown(res.read_text(encoding="utf-8") if res.exists() else "results.md not found.")