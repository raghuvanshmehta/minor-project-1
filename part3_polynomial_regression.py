"""
part3_polynomial_regression.py
--------------------------------
Part 3 – Polynomial Regression

Covers:
  • PolynomialRegression class with degree selection
  • Polynomial feature generation up to degree 5
  • Ridge regularisation for polynomials
  • Validation curves (degree vs CV RMSE)
  • Learning curves (training size vs error)
  • Early stopping in gradient descent
  • AIC / BIC for model selection
  • Bias-variance decomposition
  • Piecewise polynomial (natural cubic spline)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_generator import generate_dataset
from preprocessing import impute_mean, remove_outliers_iqr, train_test_split, StandardScaler
from metrics import all_metrics, rmse, r_squared, aic, bic
from part2_multiple_regression import MultipleLinearRegression, kfold_cv


# ===========================================================================
# Polynomial Feature Transformer
# ===========================================================================

class PolynomialFeatures:
    """
    Generate polynomial features for a single predictor x.

    Creates [x, x², x³, ..., x^degree].

    Parameters
    ----------
    degree        : maximum polynomial degree
    include_bias  : whether to include a column of ones (handled by model)
    """

    def __init__(self, degree: int = 2, include_bias: bool = False):
        self.degree = degree
        self.include_bias = include_bias

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        """Transform 1-D array into polynomial feature matrix."""
        x = np.asarray(x, dtype=float).ravel()
        cols = [x ** d for d in range(1, self.degree + 1)]
        if self.include_bias:
            cols = [np.ones_like(x)] + cols
        return np.column_stack(cols)

    def feature_names(self) -> list[str]:
        """Return list of feature-name strings."""
        names = [f"x^{d}" for d in range(1, self.degree + 1)]
        if self.include_bias:
            names = ["1"] + names
        return names


# ===========================================================================
# PolynomialRegression class
# ===========================================================================

class PolynomialRegression:
    """
    Polynomial regression via gradient descent with optional Ridge regularisation
    and early stopping.

    Parameters
    ----------
    degree        : polynomial degree
    alpha         : Ridge regularisation strength
    learning_rate : initial learning rate
    max_iter      : maximum GD iterations
    tol           : convergence tolerance
    patience      : early-stopping patience (iterations without improvement)
    decay_rate    : inverse-decay factor for learning rate
    """

    def __init__(
        self,
        degree: int = 2,
        alpha: float = 0.0,
        learning_rate: float = 0.01,
        max_iter: int = 10_000,
        tol: float = 1e-7,
        patience: int = 200,
        decay_rate: float = 0.0005,
    ):
        self.degree = degree
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.patience = patience
        self.decay_rate = decay_rate

        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.scaler_: StandardScaler | None = None
        self.cost_history_: list[float] = []
        self.val_cost_history_: list[float] = []
        self.n_iter_: int = 0

    # ------------------------------------------------------------------

    def _poly_features(self, x: np.ndarray) -> np.ndarray:
        pf = PolynomialFeatures(degree=self.degree)
        return pf.fit_transform(x)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "PolynomialRegression":
        """
        Fit polynomial regression model with optional early stopping via
        a validation set.

        Parameters
        ----------
        x, y         : training data (1-D)
        x_val, y_val : validation data for early stopping (optional)
        """
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        n = len(y)

        X = self._poly_features(x)

        # Scale features
        self.scaler_ = StandardScaler()
        X_s = self.scaler_.fit_transform(X)

        p = X_s.shape[1]
        theta = np.zeros(p + 1)               # [bias, w1, w2, ...]
        Xb = np.column_stack([np.ones(n), X_s])

        if x_val is not None:
            X_val = self._poly_features(np.asarray(x_val, dtype=float).ravel())
            X_val_s = self.scaler_.transform(X_val)
            Xb_val = np.column_stack([np.ones(len(y_val)), X_val_s])
            y_val = np.asarray(y_val, dtype=float).ravel()

        self.cost_history_ = []
        self.val_cost_history_ = []
        best_val_cost = np.inf
        patience_count = 0
        best_theta = theta.copy()

        for i in range(self.max_iter):
            residuals = Xb @ theta - y
            grad = (2 / n) * Xb.T @ residuals
            reg = 2 * self.alpha * theta.copy()
            reg[0] = 0.0  # no regularisation on bias
            grad += reg / n

            lr = self.learning_rate / (1 + self.decay_rate * i)
            theta -= lr * grad

            cost = float(np.mean(residuals ** 2)) + self.alpha * np.sum(theta[1:] ** 2) / n
            self.cost_history_.append(cost)

            # Early stopping
            if x_val is not None:
                val_res = Xb_val @ theta - y_val
                val_cost = float(np.mean(val_res ** 2))
                self.val_cost_history_.append(val_cost)
                if val_cost < best_val_cost - 1e-8:
                    best_val_cost = val_cost
                    best_theta = theta.copy()
                    patience_count = 0
                else:
                    patience_count += 1
                if patience_count >= self.patience:
                    theta = best_theta
                    break
            else:
                if i > 0 and abs(self.cost_history_[-2] - cost) / (
                        abs(self.cost_history_[-2]) + 1e-12) < self.tol:
                    break

        self.n_iter_ = i + 1
        self.intercept_ = theta[0]
        self.coef_ = theta[1:]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict for 1-D input x."""
        X = self._poly_features(np.asarray(x, dtype=float).ravel())
        X_s = self.scaler_.transform(X)
        return X_s @ self.coef_ + self.intercept_


# ===========================================================================
# Piecewise Polynomial (Natural Cubic Spline)
# ===========================================================================

class NaturalCubicSpline:
    """
    Fits a natural cubic spline with K interior knots using the truncated
    power basis, estimated via OLS.

    Parameters
    ----------
    n_knots : number of interior knots (evenly spaced by quantile)
    alpha   : Ridge regularisation
    """

    def __init__(self, n_knots: int = 5, alpha: float = 1.0):
        self.n_knots = n_knots
        self.alpha = alpha
        self.knots_: np.ndarray | None = None
        self._model: MultipleLinearRegression | None = None
        self._scaler: StandardScaler | None = None

    def _basis(self, x: np.ndarray) -> np.ndarray:
        """Build truncated power basis: [x, x², x³, (x-k)³₊ for each knot]."""
        cols = [x, x ** 2, x ** 3]
        for k in self.knots_:
            cols.append(np.maximum(x - k, 0) ** 3)
        return np.column_stack(cols)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NaturalCubicSpline":
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        self.knots_ = np.percentile(x, np.linspace(10, 90, self.n_knots))
        B = self._basis(x)
        self._scaler = StandardScaler()
        B_s = self._scaler.fit_transform(B)
        self._model = MultipleLinearRegression(method="normal", alpha=self.alpha)
        self._model.fit(B_s, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).ravel()
        B = self._basis(x)
        B_s = self._scaler.transform(B)
        return self._model.predict(B_s)


# ===========================================================================
# Bias-Variance Decomposition
# ===========================================================================

def bias_variance_decomp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    degrees: list[int],
    n_bootstrap: int = 50,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Estimate bias² and variance for each polynomial degree via bootstrap.

    Returns
    -------
    pd.DataFrame with columns ['degree', 'bias2', 'variance', 'total_error']
    """
    np.random.seed(random_seed)
    n_train = len(y_train)
    rows = []
    for deg in degrees:
        preds = []
        for _ in range(n_bootstrap):
            idx = np.random.choice(n_train, size=n_train, replace=True)
            m = PolynomialRegression(degree=deg, alpha=0.1, max_iter=5000)
            m.fit(x_train[idx], y_train[idx])
            preds.append(m.predict(x_test))
        preds = np.array(preds)                          # (n_bootstrap, n_test)
        mean_pred = preds.mean(axis=0)
        bias2   = float(np.mean((mean_pred - y_test) ** 2))
        variance = float(np.mean(preds.var(axis=0)))
        rows.append({"degree": deg, "bias2": bias2, "variance": variance,
                     "total_error": bias2 + variance})
    return pd.DataFrame(rows)


# ===========================================================================
# Plotting
# ===========================================================================

ACCENT  = "#7c83fd"
ACCENT2 = "#f9a64a"
ACCENT3 = "#4af9a6"
ACCENT4 = "#f96a8a"
PALETTE = [ACCENT, ACCENT2, ACCENT3, ACCENT4, "#c96af9"]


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


def plot_validation_curves(
    degrees: list[int],
    train_rmse: list[float],
    cv_rmse: list[float],
    save_path: str = "part3_validation.png",
):
    _style()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(degrees, train_rmse, "o-", color=ACCENT,  lw=2, ms=7, label="Train RMSE")
    ax.plot(degrees, cv_rmse,    "s-", color=ACCENT2, lw=2, ms=7, label="CV RMSE")
    best_deg = degrees[int(np.argmin(cv_rmse))]
    ax.axvline(best_deg, color=ACCENT3, ls="--", lw=1.5, label=f"Best degree={best_deg}")
    ax.set_xlabel("Polynomial Degree")
    ax.set_ylabel("RMSE")
    ax.set_title("Part 3 – Validation Curves (Degree Selection)", fontsize=13, fontweight="bold")
    ax.set_xticks(degrees)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_learning_curves(
    x_all: np.ndarray,
    y_all: np.ndarray,
    degree: int,
    save_path: str = "part3_learning.png",
):
    """Learning curves: training set size vs train/val RMSE."""
    _style()
    sizes = np.linspace(0.05, 0.9, 15)
    train_errs, val_errs = [], []
    n = len(y_all)
    np.random.seed(42)
    idx = np.random.permutation(n)
    x_all, y_all = x_all[idx], y_all[idx]
    val_size = int(0.1 * n)
    x_val, y_val = x_all[:val_size], y_all[:val_size]
    x_pool, y_pool = x_all[val_size:], y_all[val_size:]

    for sz in sizes:
        k = max(10, int(sz * len(y_pool)))
        m = PolynomialRegression(degree=degree, alpha=1.0, max_iter=5000)
        m.fit(x_pool[:k], y_pool[:k])
        train_errs.append(rmse(y_pool[:k], m.predict(x_pool[:k])))
        val_errs.append(rmse(y_val, m.predict(x_val)))

    counts = [max(10, int(sz * len(y_pool))) for sz in sizes]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(counts, train_errs, "o-", color=ACCENT,  lw=2, ms=6, label="Training RMSE")
    ax.plot(counts, val_errs,   "s-", color=ACCENT2, lw=2, ms=6, label="Validation RMSE")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("RMSE")
    ax.set_title(f"Part 3 – Learning Curves (Degree {degree})", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_bias_variance(bv_df: pd.DataFrame, save_path: str = "part3_bv.png"):
    _style()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(bv_df["degree"], bv_df["bias2"],       "o-", color=ACCENT,  lw=2, ms=7, label="Bias²")
    ax.plot(bv_df["degree"], bv_df["variance"],     "s-", color=ACCENT2, lw=2, ms=7, label="Variance")
    ax.plot(bv_df["degree"], bv_df["total_error"],  "^-", color=ACCENT3, lw=2, ms=7, label="Total Error")
    ax.set_xlabel("Polynomial Degree")
    ax.set_ylabel("Error")
    ax.set_title("Part 3 – Bias-Variance Decomposition", fontsize=13, fontweight="bold")
    ax.set_xticks(bv_df["degree"].tolist())
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_polynomial_fits(
    x: np.ndarray,
    y: np.ndarray,
    models: dict,
    save_path: str = "part3_fits.png",
):
    """Overlay polynomial fits of different degrees on the scatter plot."""
    _style()
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(x, y, alpha=0.15, s=6, color="#666688", label="Data")

    x_sorted = np.linspace(x.min(), x.max(), 400)
    for (deg, model), color in zip(models.items(), PALETTE):
        ax.plot(x_sorted, model.predict(x_sorted), lw=2,
                color=color, label=f"Degree {deg}")

    ax.set_xlabel("Area (sq ft)")
    ax.set_ylabel("Price ($)")
    ax.set_title("Part 3 – Polynomial Fits (Degrees 1-5)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_early_stopping(model: PolynomialRegression, save_path: str = "part3_early_stop.png"):
    _style()
    if not model.val_cost_history_:
        print("No validation history – early stopping was not active.")
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(model.cost_history_,     color=ACCENT,  lw=1.5, label="Train cost")
    ax.plot(model.val_cost_history_, color=ACCENT2, lw=1.5, label="Val cost")
    ax.axvline(model.n_iter_ - 1, color=ACCENT3, ls="--", lw=1.5, label="Early stop")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE Cost")
    ax.set_title("Part 3 – Early Stopping", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ===========================================================================
# Main analysis
# ===========================================================================

def run_part3(output_dir: str = "."):
    """Execute the full Part 3 analysis."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("PART 3 – POLYNOMIAL REGRESSION")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    df_raw = generate_dataset()
    feature_cols = [c for c in df_raw.columns if c != "price"]
    df = impute_mean(df_raw, feature_cols)
    df = remove_outliers_iqr(df, "price")

    x = df["area"].values
    y = df["price"].values

    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2)
    # Validation split from training set for early stopping
    n_val = int(0.1 * len(x_tr))
    x_val, y_val = x_tr[:n_val], y_tr[:n_val]
    x_tr2, y_tr2 = x_tr[n_val:], y_tr[n_val:]

    # ------------------------------------------------------------------
    # Fit degrees 1-5
    # ------------------------------------------------------------------
    degrees = [1, 2, 3, 4, 5]
    trained_models = {}
    train_rmse_list = []
    cv_rmse_list = []
    aic_list, bic_list = [], []
    metric_rows = []

    for deg in degrees:
        # Cross-validation RMSE
        def make_model(d=deg):
            return PolynomialRegression(degree=d, alpha=1.0, max_iter=8000)

        # Wrap PolynomialRegression to accept 2-D X (we use only first col)
        class _Wrapper:
            def __init__(self, d): self._m = PolynomialRegression(degree=d, alpha=1.0, max_iter=5000)
            def fit(self, X, y): self._m.fit(X[:, 0], y); return self
            def predict(self, X): return self._m.predict(X[:, 0])

        x_2d = x_tr.reshape(-1, 1)
        cv = kfold_cv(x_2d, y_tr,
                      model_fn=lambda d=deg: _Wrapper(d),
                      k=5)
        cv_rmse_list.append(cv["mean_rmse"])

        # Fit on full training set for plotting / metrics
        m = PolynomialRegression(degree=deg, alpha=1.0, max_iter=10_000,
                                  patience=300)
        m.fit(x_tr2, y_tr2, x_val=x_val, y_val=y_val)
        trained_models[deg] = m

        y_pred_tr = m.predict(x_tr)
        y_pred_te = m.predict(x_te)
        train_rmse_list.append(rmse(y_tr, y_pred_tr))

        n_params = deg + 1
        row = all_metrics(y_te, y_pred_te, n_features=1, n_params=n_params,
                          label=f"Poly degree {deg}")
        row["AIC"] = aic(y_te, y_pred_te, n_params)
        row["BIC"] = bic(y_te, y_pred_te, n_params)
        metric_rows.append(row)
        aic_list.append(row["AIC"])
        bic_list.append(row["BIC"])
        print(f"\nDegree {deg}: R²={row['R²']:.5f}  RMSE={row['RMSE']:.0f}  "
              f"AIC={row['AIC']:.0f}  BIC={row['BIC']:.0f}")

    # ------------------------------------------------------------------
    # Best degree (CV)
    # ------------------------------------------------------------------
    best_deg = degrees[int(np.argmin(cv_rmse_list))]
    best_model = trained_models[best_deg]
    print(f"\n>>> Best polynomial degree (5-fold CV): {best_deg}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    plot_validation_curves(degrees, train_rmse_list, cv_rmse_list,
                            save_path=f"{output_dir}/part3_validation.png")
    plot_polynomial_fits(x_tr, y_tr, trained_models,
                          save_path=f"{output_dir}/part3_fits.png")
    plot_learning_curves(x, y, best_deg,
                          save_path=f"{output_dir}/part3_learning.png")
    plot_early_stopping(best_model,
                         save_path=f"{output_dir}/part3_early_stop.png")

    # ------------------------------------------------------------------
    # Bias-variance decomposition
    # ------------------------------------------------------------------
    print("\nComputing bias-variance decomposition (this may take a moment)...")
    bv_df = bias_variance_decomp(x_tr2, y_tr2, x_te, y_te, degrees, n_bootstrap=30)
    print(bv_df.to_string(index=False))
    plot_bias_variance(bv_df, save_path=f"{output_dir}/part3_bv.png")

    # ------------------------------------------------------------------
    # Natural Cubic Spline
    # ------------------------------------------------------------------
    print("\n--- Natural Cubic Spline ---")
    spline = NaturalCubicSpline(n_knots=5, alpha=10.0)
    spline.fit(x_tr, y_tr)
    y_pred_spline = spline.predict(x_te)
    row_sp = all_metrics(y_te, y_pred_spline, 1, 5 + 4, "Natural Cubic Spline")
    for k, v in row_sp.items():
        print(f"  {k}: {v}")

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PART 3 SUMMARY")
    print("-" * 70)
    summary = pd.DataFrame(metric_rows)
    print(summary[["Model", "R²", "RMSE", "MAE", "AIC", "BIC"]].to_string(index=False))
    print()

    return {
        "best_model": best_model,
        "trained_models": trained_models,
        "spline": spline,
        "x_test": x_te,
        "y_test": y_te,
    }


if __name__ == "__main__":
    run_part3(output_dir="outputs")
