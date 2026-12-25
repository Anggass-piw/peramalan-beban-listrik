"""Latih model LightGBM untuk peramalan beban listrik per jam."""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from calendar_features import add_features, feature_columns

ROOT = Path(__file__).resolve().parents[1]


def train(seed=42, n_estimators=400):
    raw = pd.read_csv(ROOT / "data/hourly_load.csv", parse_dates=["timestamp"])
    df = add_features(raw)
    feats = feature_columns()
    df = df.dropna(subset=feats + ["load_mw"]).reset_index(drop=True)
    cut = int(len(df) * 0.85)
    Xtr, ytr, Xte, yte = df[feats].iloc[:cut], df["load_mw"].iloc[:cut], df[feats].iloc[cut:], df["load_mw"].iloc[cut:]
    model = lgb.LGBMRegressor(n_estimators=n_estimators, learning_rate=0.05, num_leaves=31, subsample=0.9,
                              colsample_bytree=0.9, random_state=seed, verbose=-1)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {"mae_mw": round(float(mean_absolute_error(yte, pred)), 2),
               "rmse_mw": round(float(root_mean_squared_error(yte, pred)), 2),
               "mape_pct": round(float(np.mean(np.abs((yte - pred) / yte)) * 100), 2),
               "n_train": len(Xtr), "n_test": len(Xte)}
    (ROOT / "models").mkdir(exist_ok=True)
    model.booster_.save_model(str(ROOT / "models/load_model.txt"))
    (ROOT / "models/meta.json").write_text(json.dumps({"features": feats, "metrics": metrics, "n_estimators": n_estimators}, indent=2))
    return {"model": model, "metrics": metrics, "df": df, "pred": pd.Series(pred, index=yte.index), "yte": yte}


def load_model():
    meta = json.loads((ROOT / "models/meta.json").read_text())
    booster = lgb.Booster(model_file=str(ROOT / "models/load_model.txt"))
    return booster, meta


if __name__ == "__main__":
    print("metrik:", train()["metrics"])
