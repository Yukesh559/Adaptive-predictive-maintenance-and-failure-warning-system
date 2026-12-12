"""
models.py
---------
RUL regressor + failure-risk classifier (XGBoost; falls back to Random Forest
if XGBoost cannot be installed).
"""

import numpy as np

try:
    from xgboost import XGBRegressor, XGBClassifier
    RUL_MODEL_NAME = "XGBoost"
    _HAS_XGB = True
except Exception:  # pragma: no cover
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    RUL_MODEL_NAME = "Random Forest"
    _HAS_XGB = False

RISK_THRESHOLD = 30  # true/predicted RUL below this = "at risk"
RUL_CAP = 125


def train_rul_regressor(X_train, y_train):
    if _HAS_XGB:
        model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42)
    else:  # pragma: no cover
        model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    return model.fit(X_train, y_train)


def train_risk_classifier(X_train, y_train_rul, threshold=RISK_THRESHOLD):
    y = (y_train_rul < threshold).astype(int)
    if _HAS_XGB:
        model = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                              random_state=42, eval_metric="logloss")
    else:  # pragma: no cover
        model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42,
                                       class_weight="balanced", n_jobs=-1)
    return model.fit(X_train, y)


def predict_rul(model, X):
    """Predictions clipped to the physically meaningful range [0, RUL_CAP]."""
    return np.clip(model.predict(X), 0, RUL_CAP)
