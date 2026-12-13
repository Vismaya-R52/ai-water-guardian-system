from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

DATA = Path(__file__).resolve().parents[1] / "data" / "synthetic_water_data.csv"


def load_data():
    return pd.read_csv(DATA, parse_dates=["timestamp"])


def chrono_split(df, train_frac=0.7):
    """Split by time, not randomly: train on the past, test on the future."""
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def evaluate(y_true, y_pred, n_days):
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    return {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 3),
        "false_alarm_min_per_day": round(fp / n_days, 1),
    }