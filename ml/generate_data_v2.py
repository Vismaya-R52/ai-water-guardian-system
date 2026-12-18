"""
SYNTHETIC v2 multi-school water data for the AI Water Guardian System.

Everything in the output is SIMULATED. It is not real sensor data and not
real school measurements. Survey facts and simulation assumptions are
separated below (OBSERVED vs ASSUMED comments).

Run from the project folder:  python ml\\generate_data_v2.py
Output: data/synthetic_v2_multischool.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

DAYS = 45
START = pd.Timestamp("2026-01-05 00:00")      # a Monday
TEST_START_DAY = int(DAYS * 0.7)              # chronological test period starts here
HOLIDAYS = {9, 29}                            # ASSUMED shared calendar
HALF_DAYS = {17, 38}                          # ASSUMED

# relative water-use levels (class hours = 1.0)   ASSUMED shape; OBSERVED: lunch is the peak
CLOSED, CLASS, BREAK, LUNCH, CLEAN = 0.03, 1.0, 2.0, 3.0, 1.6

EVENT_COUNTS = {"night_leak": 3, "continuous_flow": 2, "lunch_overuse": 3,
                "class_burst": 3, "tank_leak": 2, "pump_fault": 2}

# OBSERVED (survey): tank capacity range 3,000-30,000 L; manual pump switch-off and
# overflow reported by two schools; one school has insufficient supply; lunch about
# 12:30-13:00 in some schools; some schools fill 2-4 times daily.
# ASSUMED: everything else (fills/day where not reported, exact timetables, pump rates).
# Times are minutes after midnight.
SCHOOLS = [
    dict(id="A", cap=30000, fills=1.0, start=540, end=960, brk=630, lunch=750, lunch_len=30,
         pump="manual", cleaning=True),
    dict(id="B", cap=7000, fills=3.5, start=525, end=945, brk=630, lunch=750, lunch_len=30,
         pump="manual"),
    dict(id="C", cap=5000, fills=2.0, start=570, end=960, brk=660, lunch=765, lunch_len=45,
         pump="auto", change_day=36),            # lunch moves 30 min later from day 36
    dict(id="D", cap=4000, fills=2.0, start=540, end=930, brk=630, lunch=750, lunch_len=30,
         pump="auto"),
    dict(id="E", cap=3000, fills=1.5, start=555, end=945, brk=645, lunch=750, lunch_len=30,
         pump="auto", supply=[(330, 510), (990, 1080)]),   # limited supply windows
]

N = DAYS * 1440
PERIOD_NAMES = np.array(["closed", "class", "break", "lunch"])


def day_type(d):
    if d in HOLIDAYS:
        return "holiday"
    if (START.dayofweek + d) % 7 >= 5:
        return "weekend"
    if d in HALF_DAYS:
        return "half_day"
    return "school"


DTYPES = [day_type(d) for d in range(DAYS)]


def day_arrays(s, dtype, lunch_shift=0, jitter=0):
    shape = np.full(1440, CLOSED)
    per = np.zeros(1440, dtype=int)
    lunch_win = None
    if dtype in ("weekend", "holiday"):
        return shape, per, lunch_win
    end = 750 if dtype == "half_day" else s["end"]
    shape[s["start"]:end] = CLASS
    per[s["start"]:end] = 1
    b = s["brk"]
    shape[b:b + 10] = BREAK
    per[b:b + 10] = 2
    if s.get("cleaning"):
        for t0 in (690, 840, 930):
            if t0 + 20 <= end:
                shape[t0:t0 + 20] = np.maximum(shape[t0:t0 + 20], CLEAN)
    if dtype == "school":
        ls = s["lunch"] + lunch_shift + jitter
        le = ls + s["lunch_len"]
        shape[ls:le] = LUNCH
        per[ls:le] = 3
        lunch_win = (ls, le)
    return shape, per, lunch_win


def pick_day(rng, lo, hi, need_school):
    for _ in range(300):
        d = int(rng.integers(lo, hi))
        if not need_school or DTYPES[d] == "school":
            return d
    return lo


def make_events(rng):
    events = []
    for typ, n in EVENT_COUNTS.items():
        need = typ in ("continuous_flow", "lunch_overuse", "class_burst")
        days = [pick_day(rng, TEST_START_DAY, DAYS - 1, need)]      # at least one in test period
        days += [pick_day(rng, 2, DAYS - 1, need) for _ in range(n - 1)]
        events += [(typ, d) for d in days]
    return events


def simulate_school(s, seed):
    rng = np.random.default_rng(seed)
    cap = float(s["cap"])
    daily_target = s["fills"] * cap                       # litres/day (ASSUMED from fills/day)
    ref = day_arrays(s, "school")[0].sum()
    scale = daily_target / ref                            # litres/min per unit shape

    shape_full = np.zeros(N)
    per_full = np.zeros(N, dtype=int)
    dayf_full = np.zeros(N)
    lunch_win = {}
    for d in range(DAYS):
        shift = 30 if (s.get("change_day") and d >= s["change_day"]) else 0
        jit = int(rng.integers(-10, 11))
        shp, per, lw = day_arrays(s, DTYPES[d], shift, jit)
        a, b = d * 1440, (d + 1) * 1440
        shape_full[a:b] = shp
        per_full[a:b] = per
        dayf_full[a:b] = rng.lognormal(0, 0.08)
        lunch_win[d] = lw

    noise = np.clip(rng.normal(1.0, 0.15, N), 0, None)
    mult = np.ones(N)
    extra = np.zeros(N)
    loss = np.zeros(N)
    lab = np.array([""] * N, dtype=object)
    fault_starts = []

    def mark(a, dur, typ):
        seg = lab[a:a + dur]
        seg[seg == ""] = typ

    for typ, d in make_events(rng):
        base = d * 1440
        if typ == "night_leak":
            a = base + int(rng.integers(60, 240)); dur = int(rng.integers(120, 300))
            extra[a:a + dur] += rng.uniform(0.6, 1.2) * CLASS * scale
            mark(a, dur, typ)
        elif typ == "continuous_flow":
            a = base + s["start"] + int(rng.integers(30, 120)); dur = int(rng.integers(120, 240))
            extra[a:a + dur] += rng.uniform(0.6, 1.0) * CLASS * scale
            mark(a, dur, typ)
        elif typ == "class_burst":
            a = base + s["start"] + int(rng.integers(30, 120)); dur = int(rng.integers(10, 25))
            extra[a:a + dur] += rng.uniform(3.0, 4.0) * CLASS * scale
            mark(a, dur, typ)
        elif typ == "lunch_overuse":
            ls, le = lunch_win[d]
            a = base + ls; dur = le - ls
            mult[a:a + dur] = rng.uniform(1.35, 1.6)
            mark(a, dur, typ)
        elif typ == "tank_leak":
            a = base + int(rng.integers(0, 1200)); dur = int(rng.integers(90, 180))
            loss[a:a + dur] += rng.uniform(0.5, 1.0) * CLASS * scale
            mark(a, dur, typ)
        elif typ == "pump_fault":
            fault_starts.append(base)                     # next pump-on after this becomes faulty
    fault_starts.sort()

    demand = shape_full * scale * dayf_full * noise * mult + extra
    expected = shape_full * scale

    # pump and tank
    if s.get("supply"):
        pump_lpm = 1.2 * daily_target / sum(b - a for a, b in s["supply"])
    else:
        pump_lpm = cap * 0.7 / 30.0                       # ASSUMED: refills 70% in about 30 min
    on_th = float(rng.uniform(25, 35))
    off_th = 95.0
    manual = s["pump"] == "manual"

    level = 0.7 * cap
    pump, run = 0, 0
    on_wait, off_wait = -1, -1
    fptr, fault_left = 0, 0

    pump_arr = np.zeros(N, dtype=int)
    run_arr = np.zeros(N)
    in_arr = np.zeros(N)
    out_arr = np.zeros(N)
    lvl_arr = np.zeros(N)

    for t in range(N):
        m = t % 1440
        pct = level / cap * 100.0
        allowed = True
        if s.get("supply"):
            allowed = any(a <= m < b for a, b in s["supply"])

        if not manual:
            if pump == 0 and pct < on_th and allowed:
                pump = 1
            elif pump == 1 and (pct >= off_th or not allowed):
                pump = 0
        else:
            if pump == 0 and pct < on_th:
                if on_wait < 0:
                    on_wait = int(rng.integers(0, 9))     # staff delay to switch on
                if on_wait == 0:
                    pump = 1; on_wait = -1
                else:
                    on_wait -= 1
            elif pump == 1 and pct >= off_th:
                if off_wait < 0:                          # staff delay to switch off
                    off_wait = int(rng.integers(6, 40)) if rng.random() < 0.15 else int(rng.integers(0, 3))
                if off_wait == 0:
                    pump = 0; off_wait = -1
                else:
                    off_wait -= 1

        if pump == 1 and fault_left == 0 and fptr < len(fault_starts) and t >= fault_starts[fptr]:
            fault_left = 20; fptr += 1
        if pump == 1 and fault_left > 0:
            inflow = 0.02 * pump_lpm
            fault_left -= 1
            lab[t] = "pump_fault"                         # specific fault wins over other labels
        else:
            inflow = pump_lpm if pump == 1 else 0.0

        out = min(demand[t], level + inflow)              # cannot deliver more than available
        new = level + inflow - out - loss[t]
        spill = 0.0
        if new > cap:
            spill = new - cap; new = cap
        if new < 0:
            new = 0.0
        if spill > 0.5 and lab[t] == "":
            lab[t] = "overflow"
        level = new

        run = run + 1 if pump == 1 else 0
        pump_arr[t] = pump; run_arr[t] = run
        in_arr[t] = inflow; out_arr[t] = out; lvl_arr[t] = level

    # sensor readings (noise added after the physics)
    flow_out = np.clip(out_arr * (1 + rng.normal(0, 0.03, N)) + rng.normal(0, 0.02 * scale, N), 0, None)
    flow_in = np.clip(in_arr * (1 + rng.normal(0, 0.02, N)), 0, None)
    level_pct = np.clip(lvl_arr / cap * 100 + rng.normal(0, 0.15, N), 0, 100)
    status = np.select([level_pct < 20, level_pct >= 99, level_pct > 90],
                       ["low", "full", "high"], default="normal")

    return pd.DataFrame({
        "school_id": s["id"],
        "timestamp": START + pd.to_timedelta(np.arange(N), unit="min"),
        "day_type": np.repeat(DTYPES, 1440),
        "period": PERIOD_NAMES[per_full],
        "capacity_l": int(cap),
        "level_pct": level_pct,
        "tank_status": status,
        "pump_on": pump_arr,
        "pump_run_min": run_arr,
        "flow_in_lpm": flow_in,
        "flow_out_lpm": flow_out,
        "gt_expected_out_lpm": expected,       # ground truth only, never a model input
        "is_anomaly": (lab != "").astype(int),
        "anomaly_type": np.where(lab == "", "none", lab),
    })


if __name__ == "__main__":
    frames = [simulate_school(s, 100 + i) for i, s in enumerate(SCHOOLS)]
    df = pd.concat(frames, ignore_index=True)
    out = Path(__file__).resolve().parents[1] / "data" / "synthetic_v2_multischool.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False, float_format="%.2f")
    print(f"SYNTHETIC data saved: {len(df)} rows -> {out}")
    cut = START + pd.Timedelta(days=TEST_START_DAY)
    for sid, g in df.groupby("school_id"):
        a = g[g.is_anomaly == 1]
        t = a[a.timestamp >= cut]
        print(f"\nSchool {sid}: anomalous minutes {len(a)} (in test period {len(t)})")
        print("  by type (all / test):",
              {k: (int(v), int((t.anomaly_type == k).sum())) for k, v in a.anomaly_type.value_counts().items()})
        print("  pump starts:", int(((g.pump_on.diff() == 1)).sum()),
              "| min tank %:", round(g.level_pct.min(), 1),
              "| minutes 'low':", int((g.tank_status == "low").sum()))