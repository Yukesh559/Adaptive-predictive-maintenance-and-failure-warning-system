"""
evaluation.py
-------------
Everything that answers "is the system actually good?":

  * regression metrics, incl. error on near-failure engines and the NASA score
  * confusion matrix + precision/recall for the at-risk classifier
  * baseline comparison: fixed 3-sigma sensor alarm vs RUL-only vs classifier
    vs the adaptive fused score
  * signal comparison (ROC-AUC, threshold-free): does fusing beat each signal?
  * model comparison for RUL: mean baseline / linear / random forest / XGBoost
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, recall_score,
                             roc_auc_score)

from data_loader import SENSOR_COLS
from models import RISK_THRESHOLD, RUL_CAP, RUL_MODEL_NAME, predict_rul
from risk_engine import ALERT_NOW, ALERT_WATCH, compute_risk_score


def nasa_score(y_true, y_pred):
    """Asymmetric C-MAPSS score (lower is better): late predictions cost more."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    near = y_true < RISK_THRESHOLD
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "nasa_score": round(nasa_score(y_true, y_pred), 1),
        "mae_near_failure": round(float(mean_absolute_error(y_true[near], y_pred[near])), 2) if near.any() else None,
        "mae_healthy": round(float(mean_absolute_error(y_true[~near], y_pred[~near])), 2) if (~near).any() else None,
        "n_near_failure": int(near.sum()),
    }


def alert_metrics(y_true, y_alert):
    y_true, y_alert = np.asarray(y_true).astype(int), np.asarray(y_alert).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_alert, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(y_true, y_alert, zero_division=0)), 2),
        "recall": round(float(recall_score(y_true, y_alert, zero_division=0)), 2),
        "f1": round(float(f1_score(y_true, y_alert, zero_division=0)), 2),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def fixed_threshold_baseline(train_df, test_last_raw):
    """Classic fixed alarm: pick the raw sensor most correlated with RUL, alarm when
    it leaves healthy_mean +/- 3*std. Uses raw values (no regime handling) - that
    is exactly the weakness of fixed limits on multi-condition data."""
    corr = train_df[SENSOR_COLS + ["RUL"]].corr()["RUL"].drop("RUL").abs().fillna(0)
    sensor = corr.idxmax()
    sign = np.sign(train_df[[sensor, "RUL"]].corr().iloc[0, 1])  # + : rises with RUL
    healthy = train_df.loc[train_df["RUL"] >= 100, sensor]
    mu, sd = healthy.mean(), max(healthy.std(), 1e-9)
    values = test_last_raw[sensor].values
    # degradation moves the sensor opposite to RUL's direction
    alarm = values < mu - 3 * sd if sign > 0 else values > mu + 3 * sd
    return sensor, alarm.astype(int)


def baseline_comparison(y_true_rul, fleet, train_df, test_last_raw):
    y_risk = (np.asarray(y_true_rul) < RISK_THRESHOLD).astype(int)
    sensor, fixed_alarm = fixed_threshold_baseline(train_df, test_last_raw)
    rows = {
        f"Fixed 3-sigma alarm on {sensor}": fixed_alarm,
        f"RUL-only (predicted RUL < {RISK_THRESHOLD})": (fleet["predicted_RUL"].values < RISK_THRESHOLD).astype(int),
        "Risk classifier alone (p >= 0.5)": (fleet["risk_probability"].values >= 0.5).astype(int),
        f"Adaptive score >= {ALERT_WATCH} (Monitor or worse)": (fleet["adaptive_risk_score"].values >= ALERT_WATCH).astype(int),
        f"Adaptive score >= {ALERT_NOW} (Maintenance now)": (fleet["adaptive_risk_score"].values >= ALERT_NOW).astype(int),
    }
    table = []
    for name, alert in rows.items():
        m = alert_metrics(y_risk, alert)
        table.append({"method": name, **m})
    return table


def signal_comparison(y_true_rul, fleet):
    """Threshold-free ROC-AUC of each signal vs the fused score for 'is at risk'."""
    y_risk = (np.asarray(y_true_rul) < RISK_THRESHOLD).astype(int)
    if y_risk.min() == y_risk.max():
        return []
    rul_signal = 1 - np.clip(fleet["predicted_RUL"].values, 0, RUL_CAP) / RUL_CAP
    equal = compute_risk_score(fleet["predicted_RUL"].values, fleet["risk_probability"].values,
                               fleet["anomaly_score"].values,
                               weights={"rul": 1 / 3, "risk_prob": 1 / 3, "anomaly": 1 / 3})
    signals = {
        "RUL signal alone": rul_signal,
        "Risk probability alone": fleet["risk_probability"].values,
        "Anomaly score alone": fleet["anomaly_score"].values,
        "Fused score (0.40 / 0.35 / 0.25)": fleet["adaptive_risk_score"].values,
        "Fused score (equal weights)": equal,
    }
    return [{"signal": k, "roc_auc": round(float(roc_auc_score(y_risk, v)), 3)} for k, v in signals.items()]


def model_comparison(X_train, y_train, X_test, y_test, ours_pred):
    """RUL regressors on identical features. Our own model reuses its predictions."""
    candidates = {
        "Naive (always predict the mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    }
    rows = []
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        m = regression_metrics(y_test, np.clip(model.predict(X_test), 0, RUL_CAP))
        rows.append({"model": name, **{k: m[k] for k in ("mae", "rmse", "nasa_score")}})
    m = regression_metrics(y_test, ours_pred)
    rows.append({"model": f"{RUL_MODEL_NAME} (used in system)", **{k: m[k] for k in ("mae", "rmse", "nasa_score")}})
    return rows
