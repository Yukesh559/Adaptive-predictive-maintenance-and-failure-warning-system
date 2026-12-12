"""
risk_engine.py
--------------
The "adaptive" layer: fuses three independent signals into one 0-100 score,
then turns the score into a maintenance recommendation and a time window.

  score = 0.40*(1 - RUL/125) + 0.35*risk_probability + 0.25*anomaly_score

The weights are a reasonable starting point, NOT tuned. evaluation.py reports a
threshold-free comparison (ROC-AUC) of each signal alone vs the fused score, so
you can show whether fusing actually helps.
"""

import numpy as np

WEIGHTS = {"rul": 0.40, "risk_prob": 0.35, "anomaly": 0.25}
RUL_CAP_FOR_SCORING = 125

ALERT_NOW = 70      # score >= 70  -> schedule maintenance now
ALERT_WATCH = 40    # score >= 40  -> monitor closely
SAFETY_MARGIN_MIN = 15  # cycles


def compute_risk_score(rul_pred, risk_prob, anomaly_score, rul_cap=RUL_CAP_FOR_SCORING, weights=None):
    w = weights or WEIGHTS
    rul_component = 1 - np.clip(rul_pred, 0, rul_cap) / rul_cap
    combined = (
        w["rul"] * rul_component
        + w["risk_prob"] * np.clip(risk_prob, 0, 1)
        + w["anomaly"] * np.clip(anomaly_score, 0, 1)
    )
    return np.round(combined * 100, 1)


def recommend_action(score):
    if score >= ALERT_NOW:
        return "Schedule Maintenance Now"
    elif score >= ALERT_WATCH:
        return "Monitor Closely"
    return "Normal Operation"


def maintenance_deadline(rul_pred):
    """Latest sensible point to service the machine: predicted RUL minus a safety
    margin (the larger of 15 cycles or 25% of the predicted RUL). A heuristic."""
    margin = max(SAFETY_MARGIN_MIN, 0.25 * rul_pred)
    return int(max(0, round(rul_pred - margin)))


def recommendation_text(score, rul_pred):
    action = recommend_action(score)
    deadline = maintenance_deadline(rul_pred)
    if action == "Schedule Maintenance Now":
        if deadline == 0:
            return f"{action} - service immediately"
        return f"{action} - service within about {deadline} cycles"
    if action == "Monitor Closely":
        if deadline == 0:
            return f"{action} - plan service as soon as possible"
        return f"{action} - plan service within about {deadline} cycles"
    return f"{action} - no action needed"
