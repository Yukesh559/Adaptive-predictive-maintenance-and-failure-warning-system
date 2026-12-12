"""
plots.py - the static figures saved for slides/reports (the dashboard draws its own).
Palette: one blue for "our system", grey for baselines, red only for the failure zone.
"""

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GREY, RED, INK = "#2563EB", "#9CA3AF", "#DC2626", "#1F2937"


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)


def rul_scatter(y_true, y_pred, title, path, risk_threshold=30, cap=125):
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.axvspan(0, risk_threshold, color=RED, alpha=0.07, lw=0)
    ax.scatter(y_true, y_pred, s=22, color=BLUE, alpha=0.65, edgecolor="white", linewidth=0.4)
    lim = max(cap, float(np.max(y_true)))
    ax.plot([0, lim], [0, lim], "--", color=INK, linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.text(risk_threshold / 2, cap * 0.96, "at risk", ha="center", va="top", fontsize=8, color=RED)
    ax.legend(frameon=False, loc="lower right")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion_plot(tn, fp, fn, tp, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    m = np.array([[tn, fp], [fn, tp]])
    ax.imshow(m, cmap="Blues", vmin=0)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=15,
                color="white" if v > m.max() * 0.55 else INK)
    ax.set_xticks([0, 1], ["Predicted safe", "Predicted at risk"])
    ax.set_yticks([0, 1], ["Actually safe", "Actually at risk"])
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def bar_compare(labels, values, title, path, xlabel, highlight=None, lower_is_better=False):
    """Horizontal bars; the highlighted label is blue, the rest grey. Values labelled."""
    fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(labels) + 1.9))
    colors = [BLUE if (highlight and highlight in l) else GREY for l in labels]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=0.6)
    for yi, v in zip(y, values):
        ax.text(v, yi, f"  {v:g}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel + ("  (lower is better)" if lower_is_better else "  (higher is better)"))
    ax.set_xlim(0, max(values) * 1.18 if max(values) > 0 else 1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    # title anchored to the figure's left edge (the y-labels are long) and wrapped
    fig.suptitle(textwrap.fill(title, 70), x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def shap_summary_png(shap_values, X, path):
    import shap
    fig = plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
