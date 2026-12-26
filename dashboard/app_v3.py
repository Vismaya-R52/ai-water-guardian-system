from pathlib import Path
import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "data" / "synthetic_water_v2.csv"
FLOOR = {"ph": 0.05, "turbidity_ntu": 0.08, "tds_ppm": 5.0}

@st.cache_data
def load():
    return pd.read_csv(DATA, parse_dates=["timestamp"], low_memory=False)

st.set_page_config(page_title="AI Water Guardian", layout="wide")
st.title("AI Water Guardian")
st.caption("SYNTHETIC data replay, not live sensor readings")

df = load()
school = st.sidebar.selectbox("School", sorted(df.school_id.unique()))
g = df[df.school_id == school].sort_values("timestamp").reset_index(drop=True)
days = sorted(g.timestamp.dt.date.unique())
day = st.sidebar.select_slider("Day", days, value=days[-1])

# normal values learned from days before the selected one (first day uses itself)
past = g[g.timestamp.dt.date < day]
if past.empty:
    past = g[g.timestamp.dt.date == day]
today = g[g.timestamp.dt.date == day].set_index("timestamp")

reasons = []
for col, floor in FLOOR.items():
    med = past[col].median()
    spread = max(1.4826 * (past[col] - med).abs().median(), floor)
    flag = ((today[col] - med).abs() / spread > 5).astype(int).rolling(10).sum() == 10
    if flag.any():
        t = flag.idxmax()
        reasons.append(f"{col}: unusual by {t:%H:%M} (value {today[col][t]:.2f}, normal {med:.2f})")

last = today.iloc[-1]
boxes = st.columns(5)
items = [("Tank level %", "level_pct"), ("Flow L/min", "flow_lpm"), ("pH", "ph"),
         ("Turbidity NTU", "turbidity_ntu"), ("TDS ppm", "tds_ppm")]
for box, (name, col) in zip(boxes, items):
    box.metric(name, f"{last[col]:.2f}")

st.subheader("Water-quality alerts")
if reasons:
    for r in reasons:
        st.error(r)
else:
    st.success("No unusual water-quality readings on this day")

for name, col in items:
    st.subheader(name)
    st.line_chart(today[col])