"""
anomaly.py
----------
Isolation Forest anomaly detector, trained ONLY on healthy rows (RUL >= 100).

The score is calibrated against the TRAINING data, so it means the same thing
for one engine as for a whole fleet:
    0 = looks like a typical healthy reading
    1 = as unusual as the most extreme 1% of training readings
(An earlier version rescaled using the min/max of whatever batch it was given,
which collapsed to 0 for a single engine. This fixes that.)
"""

import numpy as np
from sklearn.ensemble import IsolationForest

HEALTHY_RUL_THRESHOLD = 100


class AnomalyDetector:
    def __init__(self, healthy_threshold=HEALTHY_RUL_THRESHOLD):
        self.healthy_threshold = healthy_threshold
        self.model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
        self.hi = None  # raw score of a typical healthy reading  -> anomaly 0
        self.lo = None  # raw score of the most extreme readings  -> anomaly 1

    def fit(self, train_df, feature_cols):
        healthy = train_df[train_df["RUL"] >= self.healthy_threshold][feature_cols]
        self.model.fit(healthy)
        raw_healthy = self.model.decision_function(healthy)
        raw_all = self.model.decision_function(train_df[feature_cols])
        self.hi = float(np.median(raw_healthy))
        self.lo = float(np.percentile(raw_all, 1))
        if self.hi - self.lo < 1e-9:  # degenerate safeguard
            self.lo = self.hi - 1e-3
        return self

    def score(self, X):
        raw = self.model.decision_function(X)
        return np.clip((self.hi - raw) / (self.hi - self.lo), 0.0, 1.0)


def train_anomaly_detector(train_df, feature_cols, healthy_threshold=HEALTHY_RUL_THRESHOLD):
    return AnomalyDetector(healthy_threshold).fit(train_df, feature_cols)


def anomaly_scores(detector, X):
    return detector.score(X)
