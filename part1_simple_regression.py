"""
part1_simple_regression.py
--------------------------
Part 1 – Simple Linear Regression from scratch using gradient descent.

Covers:
  • Custom SimpleLinearRegression class (fit / predict)
  • Learning-rate scheduling and convergence criteria
  • Two imputation methods (mean vs. median) comparison
  • IQR outlier removal comparison
  • Confidence intervals for predictions (parametric)
  • Cost-function convergence plot
  • Regression line with 95% confidence bands
  • Residual-analysis plots
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from data_generator import generate_dataset
from preprocessing import impute_mean, impute_median, remove_outliers_iqr, train_test_split
from metrics import all_metrics, bootstrap_metric, rmse


# ===========================================================================
# SimpleLinearRegression class
# ===========================================================================

class SimpleLinearRegression:
    """
    Simple (univariate) linear regression trained with gradient descent.

    Model:  ŷ = w * x + b

    Parameters
    ----------
    learning_rate   : initial step size
    max_iter        : maximum gradient-descent iterations
    tol             : convergence tolerance (relative cost change)
    lr_schedule     : 'constant' | 'step_decay' | 'inverse_decay'
    decay_rate      : applied when lr_schedule != 'constant'
    decay_steps     : interval (iterations) for step-decay schedule
    verbose         : print progress every N iterations (0 = silent)
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 10_000,
        tol: float = 1e-6,
        lr_schedule: str = "step_decay",
        decay_rate: float = 0.5,
        decay_steps: int = 2000,
        verbose: int = 0,
    ):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.lr_schedule = lr_schedule
        self.decay_rate = decay_rate
        self.decay_steps = decay_steps
        self.verbose = verbose

        # Fitted parameters
        self.w_: float = 0.0
        self.b_: float = 0.0
        self.cost_history_: list[float] = []
        self.lr_history_: list[float] = []
        self.n_iter_: int = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_cost(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean-squared error (not halved) for interpretability."""
        residuals = self.w_ * X + self.b_ - y
        return float(np.mean(residuals ** 2))

    def _get_lr(self, iteration: int) -> float:
        """Return the learning rate at a given iteration."""
        if self.lr_schedule == "constant":
            return self.learning_rate
        elif self.lr_schedule == "step_decay":
            drop = self.decay_rate ** (iteration // self.decay_steps)
            return self.learning_rate * drop
        elif self.lr_schedule == "inverse_decay":
            return self.learning_rate / (1 + self.decay_rate * iteration)
        else:
            raise ValueError(f"Unknown lr_schedule: {self.lr_schedule!r}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleLinearRegression":
        """
        Train the model.

        Parameters
        ----------
        X : 1-D array of shape (n,) – single feature
        y : 1-D array of shape (n,) – target

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        n = len(y)

        # Initialise weights near zero
        self.w_ = 0.0
        self.b_ = float(y.mean())
        self.cost_history_ = []
        self.lr_history_ = []

        prev_cost = np.inf

        for i in range(self.max_iter):
            residuals = self.w_ * X + self.b_ - y
            dw = (2 / n) * np.dot(residuals, X)
            db = (2 / n) * residuals.sum()

            lr = self._get_lr(i)
            self.w_ -= lr * dw
            self.b_ -= lr * db

            cost = self._compute_cost(X, y)
            self.cost_history_.append(cost)
            self.lr_history_.append(lr)

            # Convergence check
            if abs(prev_cost - cost) / (abs(prev_cost) + 1e-12) < self.tol:
                self.n_iter_ = i + 1
                if self.verbose:
                    print(f"Converged at iteration {self.n_iter_}, cost={cost:.4f}")
                break
            prev_cost = cost

            if self.verbose and (i + 1) % self.verbose == 0:
                print(f"  iter {i+1:6d} | LR={lr:.6f} | Cost={cost:.4f}")
        else:
            self.n_iter_ = self.max_iter

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values.

        Parameters
        ----------
        X : array-like of shape (n,)

        Returns
        -------
        np.ndarray of shape (n,)
        """
        return self.w_ * np.asarray(X, dtype=float).ravel() + self.b_

    def prediction_interval(
        self, X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray, alpha: float = 0.05
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Parametric 95% confidence / prediction interval for new points.

        Returns
        -------
        (lower, upper) arrays
        """
        from scipy import stats

        n = len(y_train)
        y_hat_train = self.predict(X_train)
        residuals = y_train - y_hat_train
        s = np.sqrt(np.sum(residuals ** 2) / (n - 2))     # residual std dev
        x_mean = X_train.mean()
        sxx = np.sum((X_train - x_mean) ** 2)
        t_val = stats.t.ppf(1 - alpha / 2, df=n - 2)

        y_hat_new = self.predict(X_new)
        se = s * np.sqrt(1 + 1 / n + (X_new - x_mean) ** 2 / sxx)
        return y_hat_new - t_val * se, y_hat_new + t_val * se

    def confidence_interval(
        self, X_train: np.ndarray, y_train: np.ndarray, X_new: np.ndarray, alpha: float = 0.05
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        95% confidence interval for the *mean* prediction.

        Returns
        -------
        (lower, upper) arrays
        """
        from scipy import stats

        n = len(y_train)
        y_hat_train = self.predict(X_train)
        residuals = y_train - y_hat_train
        s = np.sqrt(np.sum(residuals ** 2) / (n - 2))
        x_mean = X_train.mean()
        sxx = np.sum((X_train - x_mean) ** 2)
        t_val = stats.t.ppf(1 - alpha / 2, df=n - 2)

        y_hat_new = self.predict(X_new)
        se = s * np.sqrt(1 / n + (X_new - x_mean) ** 2 / sxx)
        return y_hat_new - t_val * se, y_hat_new + t_val * se


# ===========================================================================
# Plotting helpers
# ===========================================================================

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
        "font.family":      "DejaVu Sans",
    })


ACCENT  = "#7c83fd"
ACCENT2 = "#f9a64a"
ACCENT3 = "#4af9a6"


def plot_cost_convergence(model: SimpleLinearRegression, save_path: str = "part1_cost.png"):
    """Plot the gradient-descent cost curve."""
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Part 1 – Gradient Descent Convergence", fontsize=15, fontweight="bold")

    ax1.plot(model.cost_history_, color=ACCENT, lw=1.5)
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("MSE Cost")
    ax1.set_title("Cost Function")
    ax1.grid(True)

    ax2.semilogy(model.cost_history_, color=ACCENT2, lw=1.5)
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("log(MSE Cost)")
    ax2.set_title("Cost Function (log scale)")
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_regression_with_ci(
    model: SimpleLinearRegression,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str = "part1_regression.png",
):
    """Plot scatter + regression line + confidence / prediction bands."""
    _style()
    x_sorted = np.linspace(X_train.min(), X_train.max(), 300)
    y_pred_sorted = model.predict(x_sorted)
    ci_lo, ci_hi = model.confidence_interval(X_train, y_train, x_sorted)
    pi_lo, pi_hi = model.prediction_interval(X_train, y_train, x_sorted)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(X_test, y_test, alpha=0.3, s=10, color="#888899", label="Test data")
    ax.scatter(X_train, y_train, alpha=0.15, s=6, color=ACCENT, label="Train data")
    ax.plot(x_sorted, y_pred_sorted, color=ACCENT2, lw=2.5, label="Regression line")
    ax.fill_between(x_sorted, ci_lo, ci_hi, alpha=0.4, color=ACCENT3, label="95% CI (mean)")
    ax.fill_between(x_sorted, pi_lo, pi_hi, alpha=0.15, color=ACCENT2, label="95% PI")

    ax.set_xlabel("Area (sq ft)")
    ax.set_ylabel("Price ($)")
    ax.set_title("Part 1 – Simple Linear Regression: Price vs Area", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_residuals(
    model: SimpleLinearRegression,
    X: np.ndarray,
    y: np.ndarray,
    save_path: str = "part1_residuals.png",
):
    """Residual diagnostic plots (4-panel)."""
    _style()
    y_pred = model.predict(X)
    residuals = y - y_pred
    standardised = (residuals - residuals.mean()) / residuals.std()

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Part 1 – Residual Analysis", fontsize=15, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # 1. Residuals vs Fitted
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(y_pred, residuals, alpha=0.3, s=8, color=ACCENT)
    ax1.axhline(0, color=ACCENT2, lw=1.5, ls="--")
    ax1.set_xlabel("Fitted values")
    ax1.set_ylabel("Residuals")
    ax1.set_title("Residuals vs Fitted")
    ax1.grid(True)

    # 2. QQ-plot
    from scipy import stats as _stats
    ax2 = fig.add_subplot(gs[0, 1])
    (osm, osr), (slope, intercept, _) = _stats.probplot(residuals, dist="norm")
    ax2.scatter(osm, osr, alpha=0.4, s=8, color=ACCENT)
    line_x = np.array([min(osm), max(osm)])
    ax2.plot(line_x, slope * line_x + intercept, color=ACCENT2, lw=2, label="Normal line")
    ax2.set_xlabel("Theoretical Quantiles")
    ax2.set_ylabel("Sample Quantiles")
    ax2.set_title("Normal Q-Q Plot")
    ax2.legend()
    ax2.grid(True)

    # 3. Scale-location plot
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(y_pred, np.sqrt(np.abs(standardised)), alpha=0.3, s=8, color=ACCENT3)
    ax3.set_xlabel("Fitted values")
    ax3.set_ylabel("√|Standardised Residuals|")
    ax3.set_title("Scale-Location")
    ax3.grid(True)

    # 4. Residual histogram
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(residuals, bins=60, color=ACCENT, edgecolor="#0f0f1a", alpha=0.8)
    x_range = np.linspace(residuals.min(), residuals.max(), 200)
    pdf = _stats.norm.pdf(x_range, residuals.mean(), residuals.std())
    ax4_twin = ax4.twinx()
    ax4_twin.plot(x_range, pdf, color=ACCENT2, lw=2, label="Normal PDF")
    ax4_twin.set_ylabel("Density", color=ACCENT2)
    ax4.set_xlabel("Residuals")
    ax4.set_title("Residual Distribution")
    ax4.grid(True)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ===========================================================================
# Main analysis
# ===========================================================================

def run_part1(output_dir: str = "."):
    """Execute the full Part 1 analysis and print a summary report."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("PART 1 – SIMPLE LINEAR REGRESSION")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Generate and prepare data
    # ------------------------------------------------------------------
    df_raw = generate_dataset()
    print(f"\nRaw dataset shape: {df_raw.shape}")
    print(f"Missing values:\n{df_raw.isnull().sum()}\n")

    feature_cols = [c for c in df_raw.columns if c != "price"]

    # Imputation: mean strategy
    df_mean = impute_mean(df_raw, feature_cols)
    # Imputation: median strategy
    df_median = impute_median(df_raw, feature_cols)

    # ------------------------------------------------------------------
    # 2. Outlier removal (compare with / without)
    # ------------------------------------------------------------------
    df_mean_no_out = remove_outliers_iqr(df_mean, "price")
    df_median_no_out = remove_outliers_iqr(df_median, "price")
    print(f"Rows after outlier removal: {len(df_mean_no_out)} "
          f"(removed {len(df_mean) - len(df_mean_no_out)})")

    # ------------------------------------------------------------------
    # 3. Fit model on MEAN-imputed data (with and without outliers)
    #    Both X (area) and y (price) are standardised before GD to
    #    prevent gradient overflow; predictions are inverse-transformed.
    # ------------------------------------------------------------------
    results = {}

    for label, df in [
        ("Mean imputation + outliers", df_mean),
        ("Mean imputation - no outliers", df_mean_no_out),
        ("Median imputation + outliers", df_median),
        ("Median imputation - no outliers", df_median_no_out),
    ]:
        X_raw = df["area"].values
        y_raw = df["price"].values

        X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = train_test_split(
            X_raw, y_raw, test_size=0.2
        )

        # Standardise both axes to zero-mean unit-std (stable gradients)
        x_mean, x_std = X_tr_raw.mean(), X_tr_raw.std()
        y_mean, y_std = y_tr_raw.mean(), y_tr_raw.std()
        x_std = x_std if x_std > 0 else 1.0
        y_std = y_std if y_std > 0 else 1.0

        X_tr_s = (X_tr_raw - x_mean) / x_std
        X_te_s = (X_te_raw - x_mean) / x_std
        y_tr_s = (y_tr_raw - y_mean) / y_std

        model = SimpleLinearRegression(
            learning_rate=0.1,
            max_iter=15_000,
            tol=1e-9,
            lr_schedule="step_decay",
            decay_steps=3000,
            decay_rate=0.7,
        )
        model.fit(X_tr_s, y_tr_s)

        # Inverse-transform predictions to original price scale
        y_pred_s = model.predict(X_te_s)
        y_pred = y_pred_s * y_std + y_mean

        m = all_metrics(y_te_raw, y_pred, n_features=1, n_params=2, label=label)
        # Report coefficients in original units for interpretability
        w_orig = model.w_ * y_std / x_std
        b_orig = model.b_ * y_std + y_mean - w_orig * x_mean
        results[label] = {**m, "n_iter": model.n_iter_, "w": w_orig, "b": b_orig}
        print(f"\n{label}")
        print(f"  w={w_orig:.4f} ($/sq ft), b={b_orig:.2f} | iter={model.n_iter_}")
        for k, v in m.items():
            if k != "Model":
                print(f"  {k}: {v}")

    # ------------------------------------------------------------------
    # 4. Plots using the best dataset (mean-imputed, no outliers)
    #    We keep everything in standardised space for the model, then
    #    back-transform axes labels in the plot.
    # ------------------------------------------------------------------
    df_best = df_mean_no_out
    X_raw = df_best["area"].values
    y_raw = df_best["price"].values
    X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = train_test_split(X_raw, y_raw, test_size=0.2)

    x_mean, x_std = X_tr_raw.mean(), X_tr_raw.std()
    y_mean, y_std = y_tr_raw.mean(), y_tr_raw.std()
    x_std = x_std if x_std > 0 else 1.0
    y_std = y_std if y_std > 0 else 1.0

    X_tr_s = (X_tr_raw - x_mean) / x_std
    X_te_s = (X_te_raw - x_mean) / x_std
    y_tr_s = (y_tr_raw - y_mean) / y_std

    best_model = SimpleLinearRegression(
        learning_rate=0.1,
        max_iter=15_000,
        tol=1e-9,
        lr_schedule="step_decay",
        decay_steps=3000,
        decay_rate=0.7,
    )
    best_model.fit(X_tr_s, y_tr_s)

    plot_cost_convergence(best_model, save_path=f"{output_dir}/part1_cost.png")

    # --- Regression + CI plot in ORIGINAL units ---
    _style()
    x_grid_s = np.linspace(X_tr_s.min(), X_tr_s.max(), 300)
    x_grid   = x_grid_s * x_std + x_mean
    y_grid_s = best_model.predict(x_grid_s)
    y_grid   = y_grid_s * y_std + y_mean
    ci_lo_s, ci_hi_s = best_model.confidence_interval(X_tr_s, y_tr_s, x_grid_s)
    pi_lo_s, pi_hi_s = best_model.prediction_interval(X_tr_s, y_tr_s, x_grid_s)
    ci_lo = ci_lo_s * y_std + y_mean
    ci_hi = ci_hi_s * y_std + y_mean
    pi_lo = pi_lo_s * y_std + y_mean
    pi_hi = pi_hi_s * y_std + y_mean

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(X_te_raw, y_te_raw, alpha=0.3, s=10, color="#888899", label="Test data")
    ax.scatter(X_tr_raw, y_tr_raw, alpha=0.15, s=6, color=ACCENT, label="Train data")
    ax.plot(x_grid, y_grid, color=ACCENT2, lw=2.5, label="Regression line")
    ax.fill_between(x_grid, ci_lo, ci_hi, alpha=0.4, color=ACCENT3, label="95% CI (mean)")
    ax.fill_between(x_grid, pi_lo, pi_hi, alpha=0.15, color=ACCENT2, label="95% PI")
    ax.set_xlabel("Area (sq ft)")
    ax.set_ylabel("Price ($)")
    ax.set_title("Part 1 - Simple Linear Regression: Price vs Area",
                 fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/part1_regression.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_dir}/part1_regression.png")

    # --- Residuals in original units ---
    y_pred_te = best_model.predict(X_te_s) * y_std + y_mean
    plot_residuals_orig(y_te_raw, y_pred_te,
                        save_path=f"{output_dir}/part1_residuals.png")

    # ------------------------------------------------------------------
    # 5. Bootstrap CI for RMSE
    # ------------------------------------------------------------------
    pt, lo, hi = bootstrap_metric(y_te_raw, y_pred_te, rmse, n_bootstrap=500, ci=0.95)
    print(f"\nBootstrap 95% CI for RMSE: {pt:.2f}  [{lo:.2f}, {hi:.2f}]")

    # ------------------------------------------------------------------
    # 6. Comparison table
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("COMPARISON TABLE")
    print("-" * 70)
    headers = ["Label", "R2", "RMSE", "MAE", "MAPE (%)"]
    row_fmt = "{:<44} {:>8} {:>12} {:>12} {:>10}"
    print(row_fmt.format(*headers))
    for label, m in results.items():
        print(row_fmt.format(
            label[:44], m["R²"], m["RMSE"], m["MAE"], m["MAPE (%)"]
        ))
    print()


def plot_residuals_orig(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str = "part1_residuals.png",
):
    """4-panel residual diagnostic in original price units."""
    _style()
    residuals = y_true - y_pred
    std_res = residuals.std()
    std_res = std_res if std_res > 0 else 1.0
    standardised = (residuals - residuals.mean()) / std_res

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Part 1 - Residual Analysis", fontsize=15, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # 1. Residuals vs Fitted
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(y_pred, residuals, alpha=0.3, s=8, color=ACCENT)
    ax1.axhline(0, color=ACCENT2, lw=1.5, ls="--")
    ax1.set_xlabel("Fitted values ($)")
    ax1.set_ylabel("Residuals ($)")
    ax1.set_title("Residuals vs Fitted")
    ax1.grid(True)

    # 2. QQ-plot
    from scipy import stats as _stats
    ax2 = fig.add_subplot(gs[0, 1])
    (osm, osr), (slope, intercept, _) = _stats.probplot(residuals, dist="norm")
    ax2.scatter(osm, osr, alpha=0.4, s=8, color=ACCENT)
    line_x = np.array([min(osm), max(osm)])
    ax2.plot(line_x, slope * line_x + intercept, color=ACCENT2, lw=2, label="Normal line")
    ax2.set_xlabel("Theoretical Quantiles")
    ax2.set_ylabel("Sample Quantiles")
    ax2.set_title("Normal Q-Q Plot")
    ax2.legend()
    ax2.grid(True)

    # 3. Scale-location plot
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(y_pred, np.sqrt(np.abs(standardised)), alpha=0.3, s=8, color=ACCENT3)
    ax3.set_xlabel("Fitted values ($)")
    ax3.set_ylabel("sqrt(|Standardised Residuals|)")
    ax3.set_title("Scale-Location")
    ax3.grid(True)

    # 4. Residual histogram
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(residuals, bins=60, color=ACCENT, edgecolor="#0f0f1a", alpha=0.8)
    x_range = np.linspace(residuals.min(), residuals.max(), 200)
    pdf = _stats.norm.pdf(x_range, residuals.mean(), residuals.std())
    ax4_twin = ax4.twinx()
    ax4_twin.plot(x_range, pdf, color=ACCENT2, lw=2, label="Normal PDF")
    ax4_twin.set_ylabel("Density", color=ACCENT2)
    ax4.set_xlabel("Residuals ($)")
    ax4.set_title("Residual Distribution")
    ax4.grid(True)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    run_part1(output_dir="outputs")
