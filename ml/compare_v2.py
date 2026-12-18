"""
Detector comparison on SYNTHETIC v2 data (5 simulated schools).
Results show how the methods behave on a simulator we built. They are NOT real-world validation.

Inputs the detectors may use: flow_out_lpm, flow_in_lpm, level_pct, pump_on, pump_run_min,
timestamp, and the school CALENDAR (open day vs closed day).
Never used as inputs: is_anomaly, anomaly_type, gt_expected_out_lpm, period.
Training/threshold learning uses only the first 70% of each school's timeline (days 0-30).

Run:  python ml\\compare_v2.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic_v2_multischool.csv"
PERSIST = 10          # minutes a deviation must last before alerting
K = 5.0               # schedule-aware / adaptive sensitivity (robust z-score)
FLOOR_FRAC = 0.03     # minimum spread = 3% of the school's 95th-percentile flow
HIST_DAYS = 14        # history window for the adaptive profile
SHIFT_DAY = 36        # School C lunch moves 30 min later from this day (simulation setting)

mad = lambda x: np.median(np.abs(x - np.median(x)))
persist_hi = lambda z, k=K: (z.rolling(PERSIST).min() > k).fillna(False).values


def prep(g):
    g = g.sort_values("timestamp").reset_index(drop=True)
    g["day"] = (g["timestamp"] - g["timestamp"].iloc[0]).dt.days
    g["slot"] = ((g["timestamp"].dt.hour * 60 + g["timestamp"].dt.minute) // 15).astype("int64")
    g["cls"] = np.where(g["day_type"].isin(["school", "half_day"]), "open", "closed")
    g["flow_s"] = g["flow_out_lpm"].rolling(3, min_periods=1).mean()
    return g


def make_profile(h):
    return h.groupby(["cls", "slot"])["flow_s"].agg(med="median", mad=mad)


def zscore(d, prof, floor):
    idx = pd.MultiIndex.from_arrays([d["cls"], d["slot"]])
    p = prof.reindex(idx)
    med = p["med"].fillna(0).values
    sp = np.maximum(p["mad"].fillna(0).values * 1.4826, floor)
    return pd.Series((d["flow_s"].values - med) / sp, index=d.index)


def f1_of(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def run_school(g, cut_day):
    tr = g[g.day < cut_day]
    floor = FLOOR_FRAC * tr["flow_s"].quantile(0.95)
    out = {}

    # A: fixed threshold (tuned on training days), must persist 10 minutes
    best = (-1, None)
    for q in [0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]:
        thr = tr["flow_s"].quantile(q)
        pr = (tr["flow_s"].rolling(PERSIST).min() > thr).fillna(False).values.astype(int)
        f = f1_of(tr["is_anomaly"].values, pr)
        if f > best[0]:
            best = (f, thr)
    out["A fixed threshold"] = (g["flow_s"].rolling(PERSIST).min() > best[1]).fillna(False).values

    # B: Isolation Forest, no schedule information
    feats = ["flow_s", "flow_in_lpm", "level_pct", "pump_on"]
    iso = IsolationForest(n_estimators=100, contamination=0.02, random_state=42).fit(tr[feats])
    out["B isolation forest"] = iso.predict(g[feats]) == -1

    ytr = tr["is_anomaly"].values
    K_GRID = [2, 3, 4, 5, 6, 8]

    # C: adaptive baseline, no schedule (recent 3 hours only); k tuned on training days
    med = g["flow_s"].rolling(180, min_periods=60).median().shift(1)
    md = g["flow_s"].rolling(180, min_periods=60).apply(mad, raw=True).shift(1)
    zc = ((g["flow_s"] - med) / np.maximum(md * 1.4826, floor)).fillna(0)
    kc = max(K_GRID, key=lambda k: f1_of(ytr, persist_hi(zc[g.day < cut_day], k).astype(int)))
    out["C adaptive, no schedule"] = persist_hi(zc, kc)

    # D: schedule-aware profile learned once from training days (static); k tuned on training days
    prof = make_profile(tr)
    zd = zscore(g, prof, floor)
    kd = max(K_GRID, key=lambda k: f1_of(ytr, persist_hi(zd[g.day < cut_day], k).astype(int)))
    flag_d = persist_hi(zd, kd)
    out["D schedule-aware (static)"] = flag_d
    print(f"  school {g['school_id'].iloc[0]}: tuned on training days -> fixed threshold q, C k={kc}, D/E k={kd}")

    # E: schedule-aware profile re-learned every day from the previous 14 days (adaptive)
    flags = flag_d.astype(int).copy()
    for d in range(cut_day, int(g.day.max()) + 1):
        h = g[(g.day >= d - HIST_DAYS) & (g.day < d) & (flags == 0)]
        rows = g[g.day == d]
        z = zscore(rows, make_profile(h), floor)
        flags[rows.index] = persist_hi(z, kd).astype(int)
    flag_e = flags.astype(bool)
    flag_e[: g.index[g.day >= cut_day][0]] = flag_d[: g.index[g.day >= cut_day][0]]
    out["E schedule-aware (adaptive)"] = flag_e

    # R: sensor rules only (level/pump), thresholds learned from training days
    cap = float(g["capacity_l"].iloc[0])
    W = 15
    dlevel = g["level_pct"].diff(W) / 100 * cap
    net = (g["flow_in_lpm"] - g["flow_out_lpm"]).rolling(W).sum()
    resid = (dlevel - net)
    rt = resid[g.day < cut_day].dropna()
    thr_res = rt.median() - 6 * max(1.4826 * mad(rt.values), 1e-6)
    bal = (resid < thr_res).rolling(5).min().fillna(0).astype(bool).values
    over = ((g["pump_on"] == 1) & (g["level_pct"] >= 99.5)).rolling(2).min().fillna(0).astype(bool).values
    run_pump = tr.loc[(tr.pump_on == 1) & (tr.pump_run_min >= 5), "flow_in_lpm"].median()
    pf = ((g["pump_on"] == 1) & (g["pump_run_min"] >= 5) & (g["flow_in_lpm"] < 0.3 * run_pump)).values
    rules = bal | over | pf
    out["R sensor rules only"] = rules
    out["F = E + sensor rules"] = flag_e | rules
    return out


def event_stats(te, pred):
    seg = (te["anomaly_type"] != te["anomaly_type"].shift()).cumsum()
    det, delays, n = 0, [], 0
    for _, s in te[te.is_anomaly == 1].groupby(seg):
        n += 1
        hit = np.flatnonzero(pred[s.index.values - te.index[0]])
        if len(hit):
            det += 1; delays.append(int(hit[0]))
    return n, det, delays


def main():
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    cut_day = int(df["timestamp"].dt.normalize().nunique() / 5 * 0.7)
    tot, rows_type, shift_rows = {}, {}, {}
    for sid, g0 in df.groupby("school_id"):
        g = prep(g0)
        preds = run_school(g, cut_day)
        te = g[g.day >= cut_day]
        ndays = te.day.nunique()
        y = te["is_anomaly"].values
        for name, p in preds.items():
            pt = np.asarray(p)[te.index.values]
            tp = int(((y == 1) & pt).sum()); fp = int(((y == 0) & pt).sum()); fn = int(((y == 1) & ~pt).sum())
            n, det, delays = event_stats(te.reset_index(drop=True), pt)
            t = tot.setdefault(name, dict(tp=0, fp=0, fn=0, days=0, ev=0, det=0, dl=[]))
            t["tp"] += tp; t["fp"] += fp; t["fn"] += fn; t["days"] += ndays
            t["ev"] += n; t["det"] += det; t["dl"] += delays
            for typ in te["anomaly_type"].unique():
                if typ == "none":
                    continue
                m = (te["anomaly_type"] == typ).values
                r = rows_type.setdefault((name, typ), [0, 0]); r[0] += int(pt[m].sum()); r[1] += int(m.sum())
            if sid == "C":
                late = (te["day"] >= SHIFT_DAY).values & (y == 0)
                shift_rows[name] = int((pt & late).sum()) / max(te[te.day >= SHIFT_DAY].day.nunique(), 1)

    print("POOLED over 5 schools, SYNTHETIC test period (last 30% of days)")
    print(f"{'detector':<30}{'prec':>7}{'recall':>8}{'F1':>7}{'FA min/day/school':>19}{'events found':>14}{'median delay':>14}")
    lines = []
    for name, t in tot.items():
        p = t["tp"] / max(t["tp"] + t["fp"], 1); r = t["tp"] / max(t["tp"] + t["fn"], 1)
        f = 2 * p * r / max(p + r, 1e-9)
        fa = t["fp"] / t["days"]
        md = np.median(t["dl"]) if t["dl"] else float("nan")
        print(f"{name:<30}{p:>7.3f}{r:>8.3f}{f:>7.3f}{fa:>19.1f}{t['det']:>8}/{t['ev']:<5}{md:>14.1f}")
        lines.append((name, p, r, f, fa, t["det"], t["ev"], md))
    types = sorted({k[1] for k in rows_type})
    print("\nMINUTE-LEVEL RECALL BY ANOMALY TYPE (pooled)")
    print(f"{'detector':<30}" + "".join(f"{t[:11]:>13}" for t in types))
    for name in tot:
        print(f"{name:<30}" + "".join(f"{rows_type[(name, t)][0] / max(rows_type[(name, t)][1], 1):>13.2f}" if (name, t) in rows_type else f"{'-':>13}" for t in types))
    print(f"\nSCHOOL C after its lunch time moved (day >= {SHIFT_DAY}): false-alarm minutes per day")
    for name, v in shift_rows.items():
        print(f"  {name:<30}{v:>8.1f}")
    pd.DataFrame(lines, columns=["detector", "precision", "recall", "f1", "false_alarm_min_per_day", "events_found", "events_total", "median_delay_min"]
                 ).round(3).to_csv(ROOT / "ml" / "results_v2.csv", index=False)
    print("\nSaved ml/results_v2.csv")


if __name__ == "__main__":
    main()