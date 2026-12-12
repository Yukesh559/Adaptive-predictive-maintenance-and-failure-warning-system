"""
explain.py
----------
SHAP helpers. Different SHAP versions return different shapes for a binary
classifier (list of two arrays / 3-D array / plain 2-D array); shap_matrix()
always gives back a 2-D (rows x features) array for the "at risk" class.
"""

import numpy as np
import shap


def shap_matrix(model, X):
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


def top_drivers(model, X_row, feature_cols, top_n=5):
    """Top contributing sensors for ONE row: list of (sensor, shap_value)."""
    vals = shap_matrix(model, X_row)[0]
    pairs = sorted(zip(feature_cols, vals), key=lambda p: abs(p[1]), reverse=True)
    return pairs[:top_n]
