"""
app.py - Adaptive Predictive Maintenance dashboard (Streamlit)

Run (from this folder, AFTER `python src/train_all.py`):
    python -m streamlit run app.py

Tabs: Fleet Overview | Engine Detail | Custom Input | Evaluation
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data_loader import (OP_SETTING_COLS, SENSOR_COLS, SUBSETS, load_dataset, sensor_label)
from degradation import score_rows, trend_and_persistence
from explain import top_drivers
from models import predict_rul
from anomaly import anomaly_scores
from risk_engine import (ALERT_NOW, ALERT_WATCH, compute_risk_score, maintenance_deadline,
                         recommend_action, recommendation_text)

BLUE, GREY, RED, INK = "#2563EB", "#9CA3AF", "#DC2626", "#1F2937"
ICON = {"Schedule Maintenance Now": "🔴", "Monitor Closely": "🟡", "Normal Operation": "🟢"}
ROW_BG = {"Schedule Maintenance Now": "background-color:#FDE2E2",
          "Monitor Closely": "background-color:#FEF3C7",
          "Normal Operation": "background-color:#DCFCE7"}

st.set_page_config(page_title="Adaptive Predictive Maintenance", layout="wide")


# ----------------------------------------------------------------------------- loading
def trained_subsets():
    return [s for s in SUBSETS
            if (ROOT / "models" / s / "rul_model.joblib").exists()
            and (ROOT / "outputs" / s / "fleet.csv").exists()]


@st.cache_resource(show_spinner="Loading trained models ...")
def load_bundle(subset):
    m = ROOT / "models" / subset
    b = {k: joblib.load(m / f"{k}.joblib")
         for k in ("rul_model", "risk_model", "anomaly_model", "normalizer", "feature_cols")}
    train_df, test_df, true_rul = load_dataset(subset, ROOT / "data")
    b["train_df"], b["test_df"] = train_df, test_df
    b["test_norm"] = b["normalizer"].transform(test_df)
    b["train_regime"] = b["normalizer"].regimes_of(train_df)
    return b


@st.cache_data
def load_fleet(subset):
    return pd.read_csv(ROOT / "outputs" / subset / "fleet.csv")


@st.cache_data
def load_eval(subset):
    return json.loads((ROOT / "outputs" / subset / "evaluation.json").read_text())


@st.cache_data
def load_all_results():
    p = ROOT / "outputs" / "all_results_summary.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def engine_timeline(subset, engine):
    b = load_bundle(subset)
    rows = b["test_norm"][b["test_norm"]["unit_number"] == engine]
    return score_rows(rows, b["feature_cols"], b["rul_model"], b["risk_model"], b["anomaly_model"])


def predict_one(b, raw_row):
    """Full pipeline for one raw reading (dict of sensors + op settings)."""
    norm = b["normalizer"].transform(pd.DataFrame([raw_row]))
    X = norm[b["feature_cols"]]
    rul = float(predict_rul(b["rul_model"], X)[0])
    risk = float(b["risk_model"].predict_proba(X)[0, 1])
    anomaly = float(anomaly_scores(b["anomaly_model"], X)[0])
    score = float(compute_risk_score(np.array([rul]), np.array([risk]), np.array([anomaly]))[0])
    return X, rul, risk, anomaly, score


# ----------------------------------------------------------------------------- drawing
def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)


def driver_chart(b, X_row, top_n=6):
    pairs = top_drivers(b["risk_model"], X_row, b["feature_cols"], top_n)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * top_n + 1.0))
    vals = [v for _, v in pairs]
    ax.barh([sensor_label(s) for s, _ in pairs], vals,
            color=[RED if v > 0 else BLUE for v in vals], height=0.6)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("Effect on failure risk   (right = pushes risk up, left = pushes it down)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def show_result(b, rul, risk, anomaly, score):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estimated RUL", f"{rul:.0f} cycles")
    c2.metric("Failure risk", f"{risk * 100:.0f}%")
    c3.metric("Anomaly score", f"{anomaly * 100:.0f}%")
    c4.metric("Adaptive risk score", f"{score:.0f} / 100")
    action = recommend_action(score)
    st.subheader(f"{ICON[action]} {recommendation_text(score, rul)}")


# ----------------------------------------------------------------------------- app
subsets = trained_subsets()
st.title("🛠️ Adaptive Predictive Maintenance and Failure Warning System")

if not subsets:
    st.error("No trained models found. Put the dataset files in the `data/` folder and run "
             "`python src/train_all.py` first (then reopen this page).")
    st.stop()

with st.sidebar:
    st.header("Dataset")
    subset = st.selectbox("NASA C-MAPSS subset", subsets)
    st.caption({"FD001": "1 operating condition, 1 fault mode",
                "FD002": "6 operating conditions, 1 fault mode",
                "FD003": "1 operating condition, 2 fault modes",
                "FD004": "6 operating conditions, 2 fault modes"}[subset])
    with st.expander("How the score works"):
        st.markdown(
            "Three signals are fused into one 0-100 **adaptive risk score**:\n\n"
            "`0.40 x (1 - RUL/125) + 0.35 x failure probability + 0.25 x anomaly score`\n\n"
            f"- **{ALERT_NOW}+** : schedule maintenance now\n"
            f"- **{ALERT_WATCH}-{ALERT_NOW}** : monitor closely\n"
            f"- **below {ALERT_WATCH}** : normal operation\n\n"
            "The weights are a reasonable starting point, not tuned. The *Evaluation* tab "
            "compares the fused score with each signal on its own.")

try:
    b = load_bundle(subset)
except Exception as e:
    st.error(f"Could not load the trained models for {subset}: {e}\n\n"
             "Re-run `python src/train_all.py` with the same Python/library versions you use here.")
    st.stop()
fleet = load_fleet(subset)
feature_cols = b["feature_cols"]

tab_fleet, tab_engine, tab_custom, tab_eval = st.tabs(
    ["📋 Fleet Overview", "🔧 Engine Detail", "✍️ Custom Input", "📊 Evaluation"])

# ============================================================== TAB 1: fleet overview
with tab_fleet:
    counts = fleet["recommendation"].value_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Engines monitored", len(fleet))
    k2.metric("🔴 Maintenance now", int(counts.get("Schedule Maintenance Now", 0)))
    k3.metric("🟡 Monitor closely", int(counts.get("Monitor Closely", 0)))
    k4.metric("🟢 Normal", int(counts.get("Normal Operation", 0)))

    show = st.multiselect("Show recommendations", list(ICON), default=list(ICON), key=f"flt_{subset}")
    view = fleet[fleet["recommendation"].isin(show)].sort_values("adaptive_risk_score", ascending=False)
    cols = ["engine", "true_RUL", "predicted_RUL", "risk_probability", "anomaly_score",
            "adaptive_risk_score", "recommendation", "service_within_cycles", "trend",
            "anomaly_persistence"]
    styler = view[cols].style.format({
        "true_RUL": "{:.0f}", "predicted_RUL": "{:.1f}", "risk_probability": "{:.2f}",
        "anomaly_score": "{:.2f}", "adaptive_risk_score": "{:.1f}",
        "service_within_cycles": "{:.0f}", "anomaly_persistence": "{:.0%}"})
    styler =(getattr(styler, "map", None) or styler.applymap)(
        lambda v: ROW_BG.get(v, ""), subset=["recommendation"])
    st.dataframe(styler, hide_index=True, height=420)
    st.caption("Sorted by risk. `true_RUL` is NASA's answer key for these test engines - it is shown "
               "only so you can see how close the prediction is; the system never uses it. "
               "`service_within_cycles` = predicted RUL minus a safety margin.")
    st.download_button("Download fleet report (CSV)", view[cols].to_csv(index=False),
                       file_name=f"fleet_report_{subset}.csv", mime="text/csv")

# ============================================================== TAB 2: engine detail
with tab_engine:
    ranked = fleet.sort_values("adaptive_risk_score", ascending=False)
    engine = st.selectbox(
        "Engine (highest risk first)", ranked["engine"].tolist(), key=f"eng_{subset}",
        format_func=lambda e: f"Engine {e}  -  risk {ranked.loc[ranked.engine == e, 'adaptive_risk_score'].iloc[0]:.0f}")
    row = fleet[fleet["engine"] == engine].iloc[0]
    tl = engine_timeline(subset, int(engine))

    show_result(b, row["predicted_RUL"], row["risk_probability"], row["anomaly_score"],
                row["adaptive_risk_score"])
    st.caption(f"NASA's true remaining life for this engine: {row['true_RUL']:.0f} cycles "
               f"(prediction off by {abs(row['predicted_RUL'] - row['true_RUL']):.0f}).")

    t1, t2, t3 = st.columns(3)
    t1.metric("Degradation trend", row["trend"], f"{row['trend_points_per_cycle']:+.2f} score pts/cycle",
              delta_color="inverse" if row["trend"] != "Stable" else "off")
    t2.metric("Anomaly persistence", f"{row['anomaly_persistence'] * 100:.0f}%",
              help="Share of the last 20 cycles in which the readings looked abnormal.")
    t3.metric("Service within", f"{int(row['service_within_cycles'])} cycles")

    g1, g2 = st.columns(2)
    with g1:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.plot(tl["time_cycle"], tl["score"], color=BLUE, alpha=0.25, linewidth=1)
        ax.plot(tl["time_cycle"], tl["score"].rolling(5, min_periods=1).mean(), color=BLUE, linewidth=2)
        ax.axhline(ALERT_WATCH, color=GREY, linestyle="--", linewidth=1)
        ax.axhline(ALERT_NOW, color=RED, linestyle="--", linewidth=1)
        ax.text(tl["time_cycle"].min(), ALERT_NOW + 1.5, "maintenance now", color=RED, fontsize=8)
        ax.text(tl["time_cycle"].min(), ALERT_WATCH + 1.5, "monitor", color=INK, fontsize=8)
        ax.set_ylim(0, 100); ax.set_xlabel("Cycle"); ax.set_ylabel("Adaptive risk score")
        ax.set_title("Risk score over the engine's life", loc="left", fontsize=10, color=INK)
        style_axes(ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with g2:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.plot(tl["time_cycle"], tl["rul"], color=BLUE, alpha=0.25, linewidth=1)
        ax.plot(tl["time_cycle"], tl["rul"].rolling(5, min_periods=1).mean(), color=BLUE, linewidth=2)
        ax.set_xlabel("Cycle"); ax.set_ylabel("Predicted RUL (cycles)")
        ax.set_title("Predicted remaining life over the engine's life", loc="left", fontsize=10, color=INK)
        style_axes(ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    importances = pd.Series(getattr(b["risk_model"], "feature_importances_", np.zeros(len(feature_cols))),
                            index=feature_cols).sort_values(ascending=False)
    picked = st.multiselect("Sensors to plot (regime-normalized, so they share one scale)",
                            feature_cols, default=importances.index[:4].tolist(), key=f"sens_{subset}",
                            format_func=sensor_label)
    if picked:
        eng_rows = b["test_norm"][b["test_norm"]["unit_number"] == engine]
        fig, ax = plt.subplots(figsize=(10, 3.2))
        for s in picked:
            ax.plot(eng_rows["time_cycle"], eng_rows[s], linewidth=1.6, label=sensor_label(s))
        ax.axhline(0, color=INK, linewidth=0.6)
        ax.set_xlabel("Cycle"); ax.set_ylabel("z-score vs. healthy baseline")
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
        style_axes(ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    st.subheader("Why this risk? (top contributing sensors, latest cycle)")
    X_last = b["test_norm"][b["test_norm"]["unit_number"] == engine].sort_values("time_cycle").tail(1)[feature_cols]
    fig = driver_chart(b, X_last); st.pyplot(fig); plt.close(fig)

# ============================================================== TAB 3: custom input
with tab_custom:
    st.write("Type in sensor readings that are **not** from the dataset and get a live prediction from "
             "the trained models. Start from a ready-made profile, then move individual sliders.")
    nreg = b["normalizer"].n_regimes
    regime = 0
    if nreg > 1:
        regime = st.selectbox("Operating condition (regime)", list(range(nreg)), key=f"reg_{subset}",
                              help="FD002/FD004 engines switch between 6 flight conditions.")

    sub = b["train_df"][b["train_regime"] == regime]
    healthy = sub[sub["RUL"] >= 100]
    worn = sub[sub["RUL"] <= 10]
    if len(worn) < 5:
        worn = sub[sub["RUL"] <= 25]
    if len(healthy) < 5:
        healthy = sub
    if len(worn) < 5:
        worn = sub
    prof = {"healthy": healthy[SENSOR_COLS].mean(), "degraded": worn[SENSOR_COLS].mean()}
    mean, std = sub[SENSOR_COLS].mean(), sub[SENSOR_COLS].std().fillna(0).clip(lower=1e-3)
    rng = {s: (float(mean[s] - 4 * std[s]), float(mean[s] + 4 * std[s])) for s in feature_cols}
    key = lambda s: f"cs_{subset}_{regime}_{s}"

    def load_profile(kind):
        for s in feature_cols:
            lo, hi = rng[s]
            st.session_state[key(s)] = float(np.clip(prof[kind][s], lo, hi))

    for s in feature_cols:
        if key(s) not in st.session_state:
            lo, hi = rng[s]
            st.session_state[key(s)] = float(np.clip(prof["healthy"][s], lo, hi))

    b1, b2, _ = st.columns([2, 2, 3])
    b1.button("Load healthy engine profile", on_click=load_profile, args=("healthy",))
    b2.button("Load degraded engine profile", on_click=load_profile, args=("degraded",))

    cols3 = st.columns(3)
    values = {}
    for i, s in enumerate(feature_cols):
        lo, hi = rng[s]
        with cols3[i % 3]:
            values[s] = st.slider(sensor_label(s), min_value=lo, max_value=hi,
                                  step=(hi - lo) / 200, key=key(s))

    raw_row = {c: float(mean[c]) for c in SENSOR_COLS}
    raw_row.update(values)
    centre = b["normalizer"].kmeans.cluster_centers_[regime]
    for i, c in enumerate(OP_SETTING_COLS):
        raw_row[c] = float(centre[i])

    X_c, rul_c, risk_c, anom_c, score_c = predict_one(b, raw_row)
    st.divider()
    show_result(b, rul_c, risk_c, anom_c, score_c)
    st.progress(min(max(score_c / 100, 0.0), 1.0))
    fig = driver_chart(b, X_c); st.pyplot(fig); plt.close(fig)

# ============================================================== TAB 4: evaluation
with tab_eval:
    ev = load_eval(subset)
    out = ROOT / "outputs" / subset

    allr = load_all_results()
    if len(allr) > 1:
        st.subheader("All subsets at a glance")
        keep = ["subset", "n_train_engines", "n_test_engines", "rul_mae", "rul_rmse", "nasa_score",
                "mae_near_failure", "risk_precision", "risk_recall", "risk_f1"]
        st.dataframe(allr[[c for c in keep if c in allr.columns]], hide_index=True)
        st.caption("FD002/FD004 (6 operating conditions) are expected to show higher error than "
                   "FD001/FD003 - they are genuinely harder problems.")

    st.subheader(f"{subset}: accuracy")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("RUL error (MAE)", f"{ev['rul_mae']} cycles")
    e2.metric("Error on near-failure engines", f"{ev['mae_near_failure']} cycles",
              help=f"MAE only over the {ev['n_near_failure']} engines truly within 30 cycles of failure.")
    e3.metric("Error on healthy engines", f"{ev['mae_healthy']} cycles")
    e4.metric("NASA score", f"{ev['nasa_score']:.0f}", help="Lower is better; penalises late predictions more.")

    p1, p2 = st.columns(2)
    if (out / "rul_plot.png").exists():
        p1.image(str(out / "rul_plot.png"), caption="Each dot is one test engine; closer to the dashed line is better.")
    if (out / "confusion_matrix.png").exists():
        p2.image(str(out / "confusion_matrix.png"), width=420,
                 caption=f"At-risk classifier: precision {ev['classifier']['precision']}, "
                         f"recall {ev['classifier']['recall']}, F1 {ev['classifier']['f1']}. "
                         "A missed at-risk engine (bottom-left) is the costly mistake.")

    st.subheader("Adaptive score vs. simple alarms")
    st.dataframe(pd.DataFrame(ev["baselines"]).rename(columns={"method": "Method"}), hide_index=True)
    if (out / "baseline_comparison.png").exists():
        st.image(str(out / "baseline_comparison.png"), width=720)
    st.caption("Same engines, same ground truth ('truly within 30 cycles of failure'). The fixed alarm "
               "uses raw readings with a 3-sigma limit, the way a classic threshold alarm would.")

    if ev["signals"]:
        st.subheader("Does fusing the three signals help? (ROC-AUC, threshold-free)")
        st.dataframe(pd.DataFrame(ev["signals"]).rename(columns={"signal": "Signal", "roc_auc": "ROC-AUC"}),
                     hide_index=True)
        st.caption("1.0 = perfect ranking of at-risk engines above safe ones; 0.5 = coin flip. "
                   "Report whatever these numbers show - if fusion is not clearly higher, its value is "
                   "the combined explanation and the staged alert levels rather than raw accuracy.")

    st.subheader("RUL model comparison")
    st.dataframe(pd.DataFrame(ev["model_comparison"]).rename(
        columns={"model": "Model", "mae": "MAE", "rmse": "RMSE", "nasa_score": "NASA score"}), hide_index=True)
    if (out / "model_comparison.png").exists():
        st.image(str(out / "model_comparison.png"), width=720)

    if (out / "shap_summary.png").exists():
        st.subheader("Which sensors drive the risk predictions? (SHAP)")
        st.image(str(out / "shap_summary.png"), width=640,
                 caption="Each dot is one reading; pink = high sensor value, blue = low; right of the line "
                         "= pushes risk up.")
