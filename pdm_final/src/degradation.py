"""
degradation.py
--------------
Delivers the "degradation trend and persistence" promised in Review 1.

Every cycle of an engine is scored (predicted RUL, risk probability, anomaly,
fused score). From the recent window of that timeline we derive:
  * trend        - slope of the (smoothed) risk score, in score-points per cycle
  * persistence  - share of the recent window in which the anomaly stayed high
"""

import numpy as np
import pandas as pd

from anomaly import anomaly_scores
from models import predict_rul
from risk_engine import (ALERT_NOW, compute_risk_score, recommend_action, maintenance_deadline)

WINDOW = 20             # cycles looked at for trend / persistence
SMOOTH = 5              # rolling-mean window applied before fitting the slope
PERSIST_LEVEL = 0.5     # anomaly above this counts as "abnormal"
TREND_FLAT = 0.3        # |slope| below this (points/cycle) is called "Stable"


def score_rows(df_norm, feature_cols, rul_model, risk_model, anomaly_model):
    """Per-row predictions + fused score for any normalized frame."""
    X = df_norm[feature_cols]
    rul = predict_rul(rul_model, X)
    risk = risk_model.predict_proba(X)[:, 1]
    anomaly = anomaly_scores(anomaly_model, X)
    score = compute_risk_score(rul, risk, anomaly)
    return pd.DataFrame({
        "unit_number": df_norm["unit_number"].values,
        "time_cycle": df_norm["time_cycle"].values,
        "rul": rul, "risk_prob": risk, "anomaly": anomaly, "score": score,
    })


def trend_and_persistence(tl, window=WINDOW):
    """tl: one engine's timeline (sorted by cycle). Returns (slope, label, persistence)."""
    tail = tl.tail(window)
    if len(tail) < 5:
        return 0.0, "Stable", float((tail["anomaly"] > PERSIST_LEVEL).mean()) if len(tail) else 0.0
    smooth = tail["score"].rolling(SMOOTH, min_periods=1).mean()
    slope = float(np.polyfit(tail["time_cycle"].values, smooth.values, 1)[0])
    label = "Worsening" if slope > TREND_FLAT else ("Improving" if slope < -TREND_FLAT else "Stable")
    # a flat line at the top of the scale is not "stable" in a good sense
    if label == "Stable" and float(smooth.mean()) >= ALERT_NOW:
        label = "Sustained high"
    return slope, label, float((tail["anomaly"] > PERSIST_LEVEL).mean())


def fleet_table(timelines):
    """One summary row per engine from a fleet-wide timeline frame."""
    rows = []
    for unit, tl in timelines.sort_values(["unit_number", "time_cycle"]).groupby("unit_number"):
        last = tl.iloc[-1]
        slope, label, persist = trend_and_persistence(tl)
        rows.append({
            "engine": int(unit),
            "cycles_observed": int(last["time_cycle"]),
            "predicted_RUL": round(float(last["rul"]), 1),
            "risk_probability": round(float(last["risk_prob"]), 3),
            "anomaly_score": round(float(last["anomaly"]), 3),
            "adaptive_risk_score": float(last["score"]),
            "recommendation": recommend_action(last["score"]),
            "service_within_cycles": maintenance_deadline(float(last["rul"])),
            "trend": label,
            "trend_points_per_cycle": round(slope, 3),
            "anomaly_persistence": round(persist, 2),
        })
    return pd.DataFrame(rows)
