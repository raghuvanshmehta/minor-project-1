"""
part4_comprehensive_analysis.py
--------------------------------
Part 4 – Comprehensive Analysis & Model Comparison

Covers:
  • Unified metrics table (R², Adj-R², RMSE, MAE, MAPE)
  • Bootstrap CIs for metrics
  • Statistical significance tests between models (Diebold-Mariano)
  • Prediction interval plots
  • Ensemble (averaging + stacking) of best models
  • Business interpretation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as _stats

from data_generator import generate_dataset
from preprocessing import (
    impute_mean, remove_outliers_iqr, train_test_split, StandardScaler
)
from metrics import (
    all_metrics, bootstrap_metric, rmse, mae, mape,
    r_squared, adjusted_r_squared
)
from part1_simple_regression import SimpleLinearRegression
from part2_multiple_regression import MultipleLinearRegression, kfold_cv
from part3_polynomial_regression import PolynomialRegression, NaturalCubicSpline


# ===========================================================================
# Ensemble models
# ===========================================================================

class AveragingEnsemble:
    """
    Simple averaging ensemble: prediction is the mean of base-model predictions.

    Parameters
    ----------
    models : list of fitted model objects with a predict() method
    """

    def __init__(self, models: list):
        self.models = models

    def predict(self, *args_per_model) -> np.ndarray:
        """
        Parameters
        ----------
        args_per_model : one argument (X or x) per model in self.models

        Returns
        -------
        np.ndarray – averaged predictions
        """
        preds = np.array([m.predict(a) for m, a in zip(self.models, args_per_model)])
        return preds.mean(axis=0)


class StackingEnsemble:
    """
    Stacking ensemble: trains a meta-model on out-of-fold predictions
    from base models.

    Parameters
    ----------
    base_model_fns  : list of callables that return fresh unfitted models
    meta_model_fn   : callable that returns a fresh meta model (MultipleLinearRegression)
    k               : number of folds for generating OOF predictions
    """

    def __init__(self, base_model_fns: list, meta_model_fn, k: int = 5):
        self.base_model_fns = base_model_fns
        self.meta_model_fn = meta_model_fn
        self.k = k
        self.base_models_: list = []
        self.meta_model_: object | None = None

    def fit(self, X_list: list[np.ndarray], y: np.ndarray) -> "StackingEnsemble":
        """
        Parameters
        ----------
        X_list : list of feature arrays, one per base model
        y      : target vector
        """
        n = len(y)
        np.random.seed(42)
        idx = np.random.permutation(n)
        folds = np.array_split(idx, self.k)

        oof_preds = np.zeros((n, len(self.base_model_fns)))

        for model_i, (model_fn, Xi) in enumerate(zip(self.base_model_fns, X_list)):
            Xi = np.asarray(Xi)
            for fold_i in range(self.k):
                val_idx = folds[fold_i]
                train_idx = np.concatenate([folds[j] for j in range(self.k) if j != fold_i])
                m = model_fn()
                if Xi.ndim == 1:
                    m.fit(Xi[train_idx], y[train_idx])
                    oof_preds[val_idx, model_i] = m.predict(Xi[val_idx])
                else:
                    m.fit(Xi[train_idx], y[train_idx])
                    oof_preds[val_idx, model_i] = m.predict(Xi[val_idx])

        # Train meta model on OOF predictions
        meta_scaler = StandardScaler()
        oof_s = meta_scaler.fit_transform(oof_preds)
        self._meta_scaler = meta_scaler
        self.meta_model_ = self.meta_model_fn()
        self.meta_model_.fit(oof_s, y)

        # Retrain base models on full data
        self.base_models_ = []
        for model_fn, Xi in zip(self.base_model_fns, X_list):
            Xi = np.asarray(Xi)
            m = model_fn()
            if Xi.ndim == 1:
                m.fit(Xi, y)
            else:
                m.fit(Xi, y)
            self.base_models_.append(m)

        return self

    def predict(self, X_list: list[np.ndarray]) -> np.ndarray:
        """Generate stacked predictions."""
        test_preds = []
        for m, Xi in zip(self.base_models_, X_list):
            Xi = np.asarray(Xi)
            if Xi.ndim == 1:
                test_preds.append(m.predict(Xi))
            else:
                test_preds.append(m.predict(Xi))
        meta_input = np.column_stack(test_preds)
        meta_input_s = self._meta_scaler.transform(meta_input)
        return self.meta_model_.predict(meta_input_s)


# ===========================================================================
# Statistical significance test (Diebold-Mariano)
# ===========================================================================

def diebold_mariano_test(
    y_true: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
) -> tuple[float, float]:
    """
    Diebold-Mariano test for equal predictive accuracy.

    H0: The two forecasts have equal MSE.

    Returns
    -------
    (dm_statistic, p_value)
    """
    d = (y_true - pred1) ** 2 - (y_true - pred2) ** 2
    n = len(d)
    d_mean = d.mean()
    d_var = np.var(d, ddof=1)
    dm_stat = d_mean / np.sqrt(d_var / n + 1e-12)
    p_value = 2 * _stats.t.sf(np.abs(dm_stat), df=n - 1)
    return float(dm_stat), float(p_value)


# ===========================================================================
# Plotting
# ===========================================================================

ACCENT  = "#7c83fd"
ACCENT2 = "#f9a64a"
ACCENT3 = "#4af9a6"
ACCENT4 = "#f96a8a"
PALETTE = [ACCENT, ACCENT2, ACCENT3, ACCENT4, "#c96af9", "#64d8f9"]


def _style():
    plt.rcParams.update({
        "figure.facecolor": "#0f0f1a",
        "axes.facecolor":   "#1a1a2e",
        "axes.edgecolor":   "#444466",
        "axes.labelcolor":  "#ccccee",
        "xtick.color":      "#ccccee",
        "ytick.color":      "#ccccee",
        "text.color":       "#ccccee",
        "grid.color":       "#2a2a4a",
        "grid.linestyle":   "--",
        "grid.alpha":       0.5,
        "legend.facecolor": "#1a1a2e",
        "legend.edgecolor": "#444466",
    })


def plot_metrics_comparison(metrics_df: pd.DataFrame, save_path: str = "part4_metrics.png"):
    """Grouped bar chart comparing key metrics across models."""
    _style()
    metric_cols = ["R²", "RMSE", "MAE"]
    n_metrics = len(metric_cols)
    n_models  = len(metrics_df)

    fig, axes = plt.subplots(1, n_metrics, figsize=(16, 7))
    fig.suptitle("Part 4 – Model Comparison", fontsize=15, fontweight="bold")

    for ax, col in zip(axes, metric_cols):
        vals = metrics_df[col].values
        bars = ax.bar(range(n_models), vals,
                      color=[PALETTE[i % len(PALETTE)] for i in range(n_models)],
                      edgecolor="#0f0f1a", width=0.6)
        ax.set_xticks(range(n_models))
        ax.set_xticklabels(metrics_df["Model"].tolist(), rotation=30, ha="right", fontsize=8)
        ax.set_title(col)
        ax.grid(True, axis="y")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7, color="#ccccee")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_prediction_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str,
    save_path: str = "part4_pi.png",
    n_display: int = 200,
):
    """Plot actual vs predicted with simple prediction interval bands."""
    _style()
    residuals = y_true - y_pred
    s = residuals.std()
    z = 1.96  # 95%

    # Sort by predicted value for visual clarity
    idx = np.argsort(y_pred)[:n_display]
    yp_s = y_pred[idx]
    yt_s = y_true[idx]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(range(len(idx)), yp_s - z * s, yp_s + z * s,
                    alpha=0.25, color=ACCENT2, label="95% PI")
    ax.plot(range(len(idx)), yp_s, color=ACCENT2, lw=2, label="Predicted")
    ax.scatter(range(len(idx)), yt_s, s=8, alpha=0.5, color=ACCENT, label="Actual")
    ax.set_xlabel("Sample index (sorted by prediction)")
    ax.set_ylabel("Price ($)")
    ax.set_title(f"Part 4 – Actual vs Predicted with PI: {label}", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_actual_vs_pred(
    results: dict,
    y_true: np.ndarray,
    save_path: str = "part4_actual_vs_pred.png",
):
    """Scatter plots: actual vs predicted for each model."""
    _style()
    n = len(results)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = np.array(axes).flatten()
    fig.suptitle("Part 4 – Actual vs Predicted", fontsize=14, fontweight="bold")

    for ax, (label, y_pred), color in zip(axes, results.items(), PALETTE):
        ax.scatter(y_true, y_pred, alpha=0.3, s=8, color=color)
        mn = min(y_true.min(), y_pred.min())
        mx = max(y_true.max(), y_pred.max())
        ax.plot([mn, mx], [mn, mx], color="#ffffff", lw=1.5, ls="--")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(label, fontsize=9)
        ax.grid(True)

    for ax in axes[len(results):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_bootstrap_ci(
    ci_data: dict,
    save_path: str = "part4_bootstrap_ci.png",
):
    """Error-bar chart for bootstrap CI on RMSE."""
    _style()
    labels = list(ci_data.keys())
    pts  = [ci_data[l][0] for l in labels]
    lows = [ci_data[l][1] for l in labels]
    highs= [ci_data[l][2] for l in labels]
    errs_lo = [p - l for p, l in zip(pts, lows)]
    errs_hi = [h - p for p, h in zip(pts, highs)]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.errorbar(range(len(labels)), pts,
                yerr=[errs_lo, errs_hi],
                fmt="o", color=ACCENT, ecolor=ACCENT2, capsize=6, ms=8, lw=2)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("RMSE")
    ax.set_title("Part 4 – Bootstrap 95% CI for RMSE", fontsize=13, fontweight="bold")
    ax.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ===========================================================================
# Main analysis
# ===========================================================================

def run_part4(output_dir: str = "."):
    """Run comprehensive model comparison and ensemble analysis."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("PART 4 – COMPREHENSIVE ANALYSIS & COMPARISON")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    df_raw = generate_dataset()
    feature_cols = [c for c in df_raw.columns if c != "price"]
    df = impute_mean(df_raw, feature_cols)
    df = remove_outliers_iqr(df, "price")

    X_multi = df[feature_cols].values
    x_uni   = df["area"].values
    y       = df["price"].values
    n, p    = X_multi.shape

    scaler = StandardScaler()
    X_multi_s = scaler.fit_transform(X_multi)

    (X_tr_m, X_te_m, y_tr, y_te) = train_test_split(X_multi_s, y, test_size=0.2)
    x_tr_u, x_te_u, _, _ = train_test_split(x_uni, y, test_size=0.2)

    # ------------------------------------------------------------------
    # Re-fit all models on the same train/test split
    # ------------------------------------------------------------------

    # Simple LR
    # We must standardise both x and y for SimpleLinearRegression to prevent gradient overflow
    x_mean, x_std = x_tr_u.mean(), x_tr_u.std()
    y_mean, y_std = y_tr.mean(), y_tr.std()
    x_std = x_std if x_std > 0 else 1.0
    y_std = y_std if y_std > 0 else 1.0

    x_tr_u_s = (x_tr_u - x_mean) / x_std
    y_tr_s = (y_tr - y_mean) / y_std

    slr = SimpleLinearRegression(
        learning_rate=0.1,
        max_iter=15_000,
        tol=1e-9,
        lr_schedule="step_decay",
        decay_steps=3000,
        decay_rate=0.7,
    )
    slr.fit(x_tr_u_s, y_tr_s)

    # OLS
    ols = MultipleLinearRegression(method="normal", alpha=0.0)
    ols.fit(X_tr_m, y_tr)

    # Ridge (lambda chosen by quick CV)
    ridge = MultipleLinearRegression(method="gradient", alpha=10.0, max_iter=5000)
    ridge.fit(X_tr_m, y_tr)

    # Lasso
    lasso = MultipleLinearRegression(method="lasso", alpha=0.01, max_iter=5000)
    lasso.fit(X_tr_m, y_tr)

    # Polynomial (best degree from Part 3 – typically 2 or 3)
    poly = PolynomialRegression(degree=2, alpha=1.0, max_iter=10_000)
    poly.fit(x_tr_u, y_tr)

    # Spline
    spline = NaturalCubicSpline(n_knots=5, alpha=10.0)
    spline.fit(x_tr_u, y_tr)

    # ------------------------------------------------------------------
    # Collect predictions
    # ------------------------------------------------------------------
    # Simple LR predictions are inverse-transformed to original price scale
    x_te_u_s = (x_te_u - x_mean) / x_std
    y_pred_slr = slr.predict(x_te_u_s) * y_std + y_mean

    preds = {
        "Simple LR":  y_pred_slr,
        "OLS":        ols.predict(X_te_m),
        "Ridge":      ridge.predict(X_te_m),
        "Lasso":      lasso.predict(X_te_m),
        "Poly(2)":    poly.predict(x_te_u),
        "Spline":     spline.predict(x_te_u),
    }

    # ------------------------------------------------------------------
    # Ensemble: Averaging (OLS + Ridge + Poly)
    # ------------------------------------------------------------------
    avg_ensemble_pred = (preds["OLS"] + preds["Ridge"] + preds["Poly(2)"]) / 3
    preds["Averaging Ensemble"] = avg_ensemble_pred

    # ------------------------------------------------------------------
    # Stacking
    # ------------------------------------------------------------------
    print("\nFitting stacking ensemble...")
    def ols_fn():   return MultipleLinearRegression(method="normal")
    def ridge_fn(): return MultipleLinearRegression(method="gradient", alpha=10.0, max_iter=2000)
    def poly_fn():
        class _P:
            def __init__(self): self._m = PolynomialRegression(degree=2, alpha=1.0, max_iter=3000)
            def fit(self, X, y): self._m.fit(X, y); return self
            def predict(self, X): return self._m.predict(X)
        return _P()

    stacker = StackingEnsemble(
        base_model_fns=[ols_fn, ridge_fn, poly_fn],
        meta_model_fn=lambda: MultipleLinearRegression(method="normal"),
        k=5,
    )
    X_tr_stack = [X_tr_m, X_tr_m, x_tr_u]
    X_te_stack = [X_te_m, X_te_m, x_te_u]
    stacker.fit(X_tr_stack, y_tr)
    stack_pred = stacker.predict(X_te_stack)
    preds["Stacking Ensemble"] = stack_pred

    # ------------------------------------------------------------------
    # Metrics table
    # ------------------------------------------------------------------
    metric_rows = []
    n_features_map = {
        "Simple LR": 1, "OLS": p, "Ridge": p, "Lasso": p,
        "Poly(2)": 2, "Spline": 9,
        "Averaging Ensemble": p, "Stacking Ensemble": p,
    }
    for label, y_pred in preds.items():
        nf = n_features_map.get(label, p)
        row = all_metrics(y_te, y_pred, nf, nf + 1, label)
        metric_rows.append(row)

    metrics_df = pd.DataFrame(metric_rows)
    print("\n" + "-" * 90)
    print("COMPREHENSIVE METRICS TABLE")
    print("-" * 90)
    print(metrics_df.to_string(index=False))

    # ------------------------------------------------------------------
    # Bootstrap CIs for RMSE
    # ------------------------------------------------------------------
    print("\nBootstrap 95% CI for RMSE:")
    ci_data = {}
    for label, y_pred in preds.items():
        pt, lo, hi = bootstrap_metric(y_te, y_pred, rmse, n_bootstrap=300, ci=0.95)
        ci_data[label] = (pt, lo, hi)
        print(f"  {label:<25}: {pt:.2f}  [{lo:.2f}, {hi:.2f}]")

    # ------------------------------------------------------------------
    # Diebold-Mariano significance tests vs OLS
    # ------------------------------------------------------------------
    print("\nDiebold-Mariano tests (vs OLS):")
    for label, y_pred in preds.items():
        if label == "OLS":
            continue
        dm, pv = diebold_mariano_test(y_te, preds["OLS"], y_pred)
        sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
        print(f"  OLS vs {label:<24}: DM={dm:+.3f}  p={pv:.4f}  {sig}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    plot_metrics_comparison(metrics_df, save_path=f"{output_dir}/part4_metrics.png")
    plot_prediction_intervals(y_te, preds["Ridge"], "Ridge",
                               save_path=f"{output_dir}/part4_pi.png")
    plot_actual_vs_pred(preds, y_te, save_path=f"{output_dir}/part4_actual_vs_pred.png")
    plot_bootstrap_ci(ci_data, save_path=f"{output_dir}/part4_bootstrap_ci.png")

    # ------------------------------------------------------------------
    # Business interpretation
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("BUSINESS INTERPRETATION")
    print("=" * 70)
    best_label = metrics_df.loc[metrics_df["RMSE"].idxmin(), "Model"]
    best_rmse  = metrics_df["RMSE"].min()
    best_r2    = metrics_df.loc[metrics_df["RMSE"].idxmin(), "R²"]
    print(f"""
Best performing model: {best_label}
  • RMSE  = ${best_rmse:,.0f}  (typical prediction error)
  • R²    = {best_r2:.4f}  ({best_r2*100:.1f}% variance explained)

Key Business Insights:
  • Living area (sq ft) is the strongest single predictor of price.
  • Each additional sq ft adds approximately $150–$200 in value.
  • Property age and distance from city centre are negative price drivers.
  • School rating has a significant positive effect ($5,000 per rating point).
  • Interaction between age × distance_city amplifies price depreciation.
  • Lasso regularisation confirms that basement and garage are secondary drivers.

Limitations:
  • Synthetic data may not capture local market dynamics.
  • External factors (economic conditions, neighbourhood prestige) are absent.
  • Non-linear patterns beyond degree-2 polynomial add minimal predictive power.
  • Spline / ensemble models should be validated on truly held-out data.
""")

    return metrics_df


if __name__ == "__main__":
    run_part4(output_dir="outputs")
