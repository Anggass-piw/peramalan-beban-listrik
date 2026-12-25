"""Fitur kalender dan lag untuk peramalan beban listrik per jam."""
import numpy as np
import pandas as pd

LAGS = (24, 48, 168)
ROLLS = (24, 168)


def add_features(df, ts_col="timestamp"):
    out = df.copy().sort_values(ts_col).reset_index(drop=True)
    ts = pd.to_datetime(out[ts_col])
    out["hour"] = ts.dt.hour; out["dow"] = ts.dt.dayofweek; out["month"] = ts.dt.month
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24); out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7); out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7)
    out["is_holiday"] = out["holiday"] if "holiday" in out else 0
    for lag in LAGS:
        out[f"load_lag{lag}"] = out["load_mw"].shift(lag)
    for w in ROLLS:
        out[f"load_roll{w}"] = out["load_mw"].shift(24).rolling(w).mean()
    return out


def feature_columns():
    return ["hour", "dow", "month", "is_weekend", "is_holiday", "temperature_c", "hour_sin", "hour_cos", "dow_sin", "dow_cos"] + \
           [f"load_lag{l}" for l in LAGS] + [f"load_roll{w}" for w in ROLLS]


if __name__ == "__main__":
    from pathlib import Path
    df = pd.read_csv(Path(__file__).resolve().parents[1] / "data/hourly_load.csv")
    f = add_features(df).dropna()
    print("baris fitur:", len(f), "| kolom:", len(feature_columns()))
