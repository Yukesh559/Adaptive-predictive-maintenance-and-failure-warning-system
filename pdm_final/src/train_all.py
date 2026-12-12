"""
train_all.py - runs the COMPLETE pipeline for FD001-FD004.

    python src/train_all.py                  # all four subsets
    python src/train_all.py --subsets FD001  # just one (faster, for a quick test)

For every subset it: loads data -> regime-normalizes -> trains the RUL regressor,
risk classifier and anomaly detector -> scores every cycle of every test engine ->
builds the fleet table (risk score, recommendation, trend, persistence) ->
evaluates (metrics, confusion matrix, baselines, signal AUC, model comparison,
SHAP) -> saves models/ and outputs/ (everything the dashboard reads).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from anomaly import train_anomaly_detector
from data_loader import (N_REGIMES, SENSOR_COLS, SUBSETS, last_cycle, load_dataset)
from degradation import fleet_table, score_rows
from evaluation import (alert_metrics, baseline_comparison, model_comparison,
                        regression_metrics, signal_comparison)
from explain import shap_matrix
from models import (RISK_THRESHOLD, RUL_MODEL_NAME, predict_rul, train_risk_classifier,
                    train_rul_regressor)
from plots import bar_compare, confusion_plot, rul_scatter, shap_summary_png
from preprocessing import RegimeNormalizer, drop_flat_sensors

ROOT = Path(__file__).resolve().parent.parent


def run_subset(subset, data_dir, models_dir, outputs_dir):
    t0 = time.time()
    print(f"\n{'=' * 60}\nProcessing {subset}\n{'=' * 60}")
    train_df, test_df, true_rul = load_dataset(subset, data_dir)
    print(f"Train: {train_df.shape}, Test: {test_df.shape}, "
          f"Engines: {train_df['unit_number'].nunique()}")

    normalizer = RegimeNormalizer(N_REGIMES[subset])
    train_norm = normalizer.fit_transform(train_df)
    test_norm = normalizer.transform(test_df)

    feature_cols = drop_flat_sensors(train_norm, SENSOR_COLS)
    print(f"Using {len(feature_cols)}/{len(SENSOR_COLS)} sensors")

    X_train, y_train = train_norm[feature_cols], train_norm["RUL"]
    test_last_norm = last_cycle(test_norm)
    test_last_raw = last_cycle(test_df)
    X_test = test_last_norm[feature_cols]
    y_test = true_rul["RUL"].values
    if len(X_test) != len(y_test):
        raise ValueError(f"{subset}: {len(X_test)} test engines but {len(y_test)} RUL labels")

    print("Training RUL regressor, risk classifier, anomaly detector ...")
    rul_model = train_rul_regressor(X_train, y_train)
    risk_model = train_risk_classifier(X_train, y_train)
    anomaly_model = train_anomaly_detector(train_norm, feature_cols)

    # ---- score every cycle of every test engine, then summarise per engine -------
    timelines = score_rows(test_norm, feature_cols, rul_model, risk_model, anomaly_model)
    fleet = fleet_table(timelines)
    fleet.insert(1, "true_RUL", y_test)  # engines are sorted ascending, same as RUL file

    # ---- evaluation ----------------------------------------------------------------
    rul_pred = predict_rul(rul_model, X_test)
    reg = regression_metrics(y_test, rul_pred)
    y_risk = (y_test < RISK_THRESHOLD).astype(int)
    clf = alert_metrics(y_risk, (fleet["risk_probability"].values >= 0.5).astype(int))
    baselines = baseline_comparison(y_test, fleet, train_df, test_last_raw)
    signals = signal_comparison(y_test, fleet)
    print("Comparing RUL models ...")
    models_cmp = model_comparison(X_train, y_train, X_test, y_test, rul_pred)

    out = Path(outputs_dir) / subset
    out.mkdir(parents=True, exist_ok=True)
    rul_scatter(y_test, rul_pred, f"{subset}: predicted vs actual RUL (MAE {reg['mae']})", out / "rul_plot.png")
    confusion_plot(clf["tn"], clf["fp"], clf["fn"], clf["tp"],
                   f"{subset}: at-risk classifier", out / "confusion_matrix.png")
    bar_compare([r["method"] for r in baselines], [r["f1"] for r in baselines],
                f"{subset}: alert quality (F1) on engines truly within {RISK_THRESHOLD} cycles of failure",
                out / "baseline_comparison.png", "F1 score", highlight="Adaptive")
    bar_compare([r["model"] for r in models_cmp], [r["mae"] for r in models_cmp],
                f"{subset}: RUL error by model", out / "model_comparison.png",
                "MAE (cycles)", highlight="used in system", lower_is_better=True)
    try:
        sample = X_train.sample(min(400, len(X_train)), random_state=0)
        shap_summary_png(shap_matrix(risk_model, sample), sample, out / "shap_summary.png")
    except Exception as e:  # SHAP is a nice-to-have; never fail the run over a plot
        print(f"  (SHAP summary skipped: {e})")

    fleet.to_csv(out / "fleet.csv", index=False)

    result = {
        "subset": subset,
        "n_train_engines": int(train_df["unit_number"].nunique()),
        "n_test_engines": int(test_df["unit_number"].nunique()),
        "n_features": len(feature_cols),
        "rul_model": RUL_MODEL_NAME,
        "rul_mae": reg["mae"], "rul_rmse": reg["rmse"], "nasa_score": reg["nasa_score"],
        "mae_near_failure": reg["mae_near_failure"], "mae_healthy": reg["mae_healthy"],
        "n_near_failure": reg["n_near_failure"],
        "risk_precision": clf["precision"], "risk_recall": clf["recall"], "risk_f1": clf["f1"],
        "mean_adaptive_risk_score": round(float(fleet["adaptive_risk_score"].mean()), 1),
        "engines_maintenance_now": int((fleet["recommendation"] == "Schedule Maintenance Now").sum()),
        "engines_monitor": int((fleet["recommendation"] == "Monitor Closely").sum()),
        "engines_normal": int((fleet["recommendation"] == "Normal Operation").sum()),
    }
    details = {**result, "classifier": clf, "baselines": baselines,
               "signals": signals, "model_comparison": models_cmp}
    (out / "evaluation.json").write_text(json.dumps(details, indent=2))

    m = Path(models_dir) / subset
    m.mkdir(parents=True, exist_ok=True)
    joblib.dump(rul_model, m / "rul_model.joblib")
    joblib.dump(risk_model, m / "risk_model.joblib")
    joblib.dump(anomaly_model, m / "anomaly_model.joblib")
    joblib.dump(normalizer, m / "normalizer.joblib")
    joblib.dump(feature_cols, m / "feature_cols.joblib")

    print(json.dumps(result, indent=2))
    print(f"[{subset}] done in {time.time() - t0:.0f}s")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subsets", nargs="+", default=SUBSETS, choices=SUBSETS)
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--models-dir", default=str(ROOT / "models"))
    p.add_argument("--outputs-dir", default=str(ROOT / "outputs"))
    a = p.parse_args()

    results = []
    for subset in a.subsets:
        try:
            results.append(run_subset(subset, a.data_dir, a.models_dir, a.outputs_dir))
        except FileNotFoundError as e:
            print(f"\n[SKIPPED] {subset}: data file not found ({e}). Put it in {a.data_dir}")

    if results:
        out = Path(a.outputs_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "all_results_summary.json").write_text(json.dumps(results, indent=2))
        pd.DataFrame(results).to_csv(out / "all_results_summary.csv", index=False)
        print("\nAll done. Summary: outputs/all_results_summary.csv")
    else:
        print("\nNothing was trained - no data files found.")


if __name__ == "__main__":
    main()
