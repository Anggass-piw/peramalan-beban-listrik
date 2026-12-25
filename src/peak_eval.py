"""Evaluasi akurasi beban puncak: deteksi jam puncak, presisi/recall, dan grafik."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from train_forecast import train, load_model
from calendar_features import add_features

ROOT = Path(__file__).resolve().parents[1]


def evaluate_peaks(out=ROOT / "beban_listrik.png", quantile=0.9):
    res = train()
    df = res["df"]; yte = res["yte"]; pred = res["pred"]
    booster, meta = load_model()
    df["pred"] = booster.predict(df[meta["features"]])
    test = df.iloc[len(df) - len(yte):].copy(); test["actual"] = yte.values; test["pred"] = pred.values
    threshold = float(np.quantile(test["actual"], quantile))
    actual_peak = test["actual"] >= threshold
    pred_peak = test["pred"] >= threshold
    tp = int((actual_peak & pred_peak).sum()); fp = int((~actual_peak & pred_peak).sum()); fn = int((actual_peak & ~pred_peak).sum())
    peak_metrics = {"threshold_mw": round(threshold, 1), "precision": round(tp / max(tp + fp, 1), 3),
                    "recall": round(tp / max(tp + fn, 1), 3), "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 3),
                    "peak_hours_actual": int(actual_peak.sum())}
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    show = test.tail(24 * 10)
    axes[0].plot(show["timestamp"], show["actual"], color="#1565c0", lw=1.4, label="aktual")
    axes[0].plot(show["timestamp"], show["pred"], color="#ef6c00", lw=1.2, ls="--", label="prakiraan")
    axes[0].axhline(threshold, color="red", ls=":", lw=1, label=f"ambang puncak {threshold:.0f} MW")
    axes[0].set_ylabel("Beban (MW)"); axes[0].set_title("Beban Listrik Aktual vs Prakiraan (10 hari terakhir)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    hours = test.groupby("hour").apply(lambda g: np.abs(g["actual"] - g["pred"]).mean())
    axes[1].bar(hours.index, hours.values, color="#66bb6a")
    axes[1].set_xlabel("Jam"); axes[1].set_ylabel("MAE (MW)"); axes[1].set_title("Rata-rata Error Absolut per Jam"); axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
    return {"regular": res["metrics"], "peak": peak_metrics, "plot": str(out)}


if __name__ == "__main__":
    r = evaluate_peaks()
    print("metrik reguler:", r["regular"])
    print("metrik puncak:", r["peak"])
    print("grafik:", r["plot"])
