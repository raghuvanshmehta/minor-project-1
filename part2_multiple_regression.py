"""
part2_multiple_regression.py
-----------------------------
Part 2 – Multiple Linear Regression

Covers:
  • Normal Equation (closed-form OLS)
  • Gradient Descent with L2 (Ridge) regularisation
  • L1 (Lasso) via sub-gradient descent
  • Feature scaling / normalisation
  • K-Fold cross-validation from scratch
  • Interaction-term engineering
  • Forward selection / Backward elimination
  • Statistical significance (t-test / F-test) for feature selection
  • VIF (Variance Inflation Factor) for multicollinearity
  • Cross-validation to choose optimal λ
"""

from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_generator import generate_dataset
from preprocessing import (
    impute_mean, remove_outliers_iqr, train_test_split, StandardScaler
)
from metrics import all_metrics, r_squared, rmse


# ===========================================================================
# MultipleLinearRegression
# ===========================================================================

class MultipleLinearRegression:
    """
    Multiple linear regression supporting three solvers:

    Parameters
    ----------
    method        : 'normal'      – Normal Equation (OLS)
                    'gradient'    – Gradient Descent (Ridge / L2)
                    'lasso'       – Sub-gradient Descent (Lasso / L1)
    alpha         : regularisation strength  (λ)
    learning_rate : initial step size for gradient methods
    max_iter      : maximum iterations for gradient methods
    tol           : convergence tolerance for gradient methods
    lr_schedule   : 'constant' | 'inverse_decay'
    decay_rate    : decay coefficient for lr_schedule='inverse_decay'
    fit_intercept : whether to fit an intercept term
    """

    def __init__(
        self,
        method: str = "normal",
        alpha: float = 0.0,
        learning_rate: float = 0.01,
        max_iter: int = 5_000,
        tol: float = 1e-6,
        lr_schedule: str = "inverse_decay",
        decay_rate: float = 0.001,
        fit_intercept: bool = True,
    ):
        self.method = method
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.lr_schedule = lr_schedule
        self.decay_rate = decay_rate
        self.fit_intercept = fit_intercept

        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.cost_history_: list[float] = []
        self.n_iter_: int = 0

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(X)), X])

    def _get_lr(self, i: int) -> float:
        if self.lr_schedule == "constant":
            return self.learning_rate
        return self.learning_rate / (1 + self.decay_rate * i)

    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultipleLinearRegression":
        """
        Fit the regression model.

        Parameters
        ----------
        X : (n, p) feature matrix
        y : (n,)  target vector
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, p = X.shape

        if self.method == "normal":
            self._fit_normal(X, y, n, p)
        elif self.method == "gradient":
            self._fit_gradient(X, y, n, p)
        elif self.method == "lasso":
            self._fit_lasso(X, y, n, p)
        else:
            raise ValueError(f"Unknown method: {self.method!r}")
        return self

    def _fit_normal(self, X, y, n, p):
        """Closed-form Normal Equation with optional Tikhonov (Ridge) regularisation."""
        Xb = self._add_bias(X) if self.fit_intercept else X
        I = np.eye(Xb.shape[1])
        if self.fit_intercept:
            I[0, 0] = 0.0  # Do not regularise intercept
        theta = np.linalg.lstsq(Xb.T @ Xb + self.alpha * I, Xb.T @ y, rcond=None)[0]
        if self.fit_intercept:
            self.intercept_ = theta[0]
            self.coef_ = theta[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = theta
        self.n_iter_ = 1

    def _fit_gradient(self, X, y, n, p):
        """Gradient descent with L2 regularisation."""
        theta = np.zeros(p + int(self.fit_intercept))
        Xb = self._add_bias(X) if self.fit_intercept else X
        prev_cost = np.inf
        self.cost_history_ = []

        for i in range(self.max_iter):
            residuals = Xb @ theta - y
            grad = (2 / n) * Xb.T @ residuals
            if self.alpha > 0:
                reg = 2 * self.alpha * theta.copy()
                if self.fit_intercept:
                    reg[0] = 0.0  # no regularisation on bias
                grad += reg / n
            lr = self._get_lr(i)
            theta -= lr * grad
            cost = float(np.mean(residuals ** 2)) + self.alpha * np.sum(theta[1:] ** 2) / n
            self.cost_history_.append(cost)
            if abs(prev_cost - cost) / (abs(prev_cost) + 1e-12) < self.tol:
                break
            prev_cost = cost

        self.n_iter_ = len(self.cost_history_)
        if self.fit_intercept:
            self.intercept_ = theta[0]
            self.coef_ = theta[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = theta

    def _fit_lasso(self, X, y, n, p):
        """Sub-gradient (coordinate descent) for L1 regularisation."""
        theta = np.zeros(p + int(self.fit_intercept))
        Xb = self._add_bias(X) if self.fit_intercept else X
        prev_cost = np.inf
        self.cost_history_ = []

        for i in range(self.max_iter):
            residuals = Xb @ theta - y
            grad = (2 / n) * Xb.T @ residuals
            if self.alpha > 0:
                reg = self.alpha * np.sign(theta)
                if self.fit_intercept:
                    reg[0] = 0.0
                grad += reg / n
            lr = self._get_lr(i)
            theta -= lr * grad
            cost = float(np.mean(residuals ** 2)) + self.alpha * np.sum(np.abs(theta[1:])) / n
            self.cost_history_.append(cost)
            if abs(prev_cost - cost) / (abs(prev_cost) + 1e-12) < self.tol:
                break
            prev_cost = cost

        self.n_iter_ = len(self.cost_history_)
        if self.fit_intercept:
            self.intercept_ = theta[0]
            self.coef_ = theta[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = theta

    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target for feature matrix X."""
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def coef_pvalues(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute standard errors and two-sided p-values for each coefficient
        (OLS assumption, no regularisation).

        Returns
        -------
        se     : standard errors (length p)
        pvals  : p-values        (length p)
        """
        from scipy import stats as _stats

        n, p = X.shape
        y_pred = self.predict(X)
        residuals = y - y_pred
        sse = np.sum(residuals ** 2)
        s2 = sse / (n - p - 1)

        Xb = self._add_bias(X) if self.fit_intercept else X
        try:
            cov = s2 * np.linalg.inv(Xb.T @ Xb)
        except np.linalg.LinAlgError:
            cov = s2 * np.linalg.pinv(Xb.T @ Xb)

        if self.fit_intercept:
            se = np.sqrt(np.diag(cov)[1:])
            t_stats = self.coef_ / (se + 1e-10)
        else:
            se = np.sqrt(np.diag(cov))
            t_stats = self.coef_ / (se + 1e-10)

        pvals = 2 * _stats.t.sf(np.abs(t_stats), df=n - p - 1)
        return se, pvals


# ===========================================================================
# K-Fold Cross-Validation (from scratch)
# ===========================================================================

def kfold_cv(
    X: np.ndarray,
    y: np.ndarray,
    model_fn,
    k: int = 5,
    random_seed: int = 42,
) -> dict:
    """
    K-Fold cross-validation.

    Parameters
    ----------
    X        : feature matrix
    y        : target
    model_fn : callable() that returns a fresh unfitted model
    k        : number of folds

    Returns
    -------
    dict with 'rmse_scores', 'r2_scores', 'mean_rmse', 'std_rmse'
    """
    np.random.seed(random_seed)
    n = len(y)
    idx = np.random.permutation(n)
    folds = np.array_split(idx, k)

    rmse_scores, r2_scores = [], []
    for fold_i in range(k):
        val_idx = folds[fold_i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != fold_i])
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X_val)

        model = model_fn()
        model.fit(X_tr_s, y_tr)
        y_pred = model.predict(X_val_s)
        rmse_scores.append(rmse(y_val, y_pred))
        r2_scores.append(r_squared(y_val, y_pred))

    return {
        "rmse_scores": np.array(rmse_scores),
        "r2_scores":   np.array(r2_scores),
        "mean_rmse":   float(np.mean(rmse_scores)),
        "std_rmse":    float(np.std(rmse_scores)),
        "mean_r2":     float(np.mean(r2_scores)),
    }


# ===========================================================================
# Feature Selection
# ===========================================================================

def _fit_and_score(X, y, feature_idx, method="normal", alpha=0.0):
    """Helper: fit OLS on a subset of features and return RMSE."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X[:, feature_idx])
    m = MultipleLinearRegression(method=method, alpha=alpha)
    m.fit(Xs, y)
    return rmse(y, m.predict(Xs)), m


def forward_selection(
    X: np.ndarray, y: np.ndarray, feature_names: list[str], alpha: float = 0.05
) -> list[str]:
    """
    Forward stepwise selection based on p-value significance.

    Parameters
    ----------
    alpha : significance level for inclusion

    Returns
    -------
    list of selected feature names
    """
    from scipy import stats as _stats

    n, p = X.shape
    selected: list[int] = []
    remaining = list(range(p))

    while remaining:
        best_pval = 1.0
        best_feat = None
        for feat in remaining:
            trial = selected + [feat]
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X[:, trial])
            m = MultipleLinearRegression(method="normal")
            m.fit(Xs, y)
            _, pvals = m.coef_pvalues(Xs, y)
            # p-value of the newly added feature (last position)
            pval = pvals[-1]
            if pval < best_pval:
                best_pval = pval
                best_feat = feat
        if best_pval < alpha and best_feat is not None:
            selected.append(best_feat)
            remaining.remove(best_feat)
        else:
            break

    selected_names = [feature_names[i] for i in selected]
    print(f"Forward selection chose: {selected_names}")
    return selected_names


def backward_elimination(
    X: np.ndarray, y: np.ndarray, feature_names: list[str], alpha: float = 0.05
) -> list[str]:
    """
    Backward elimination based on p-value significance.

    Parameters
    ----------
    alpha : significance level for removal (remove if p > alpha)

    Returns
    -------
    list of selected feature names
    """
    n, p = X.shape
    selected = list(range(p))

    while True:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X[:, selected])
        m = MultipleLinearRegression(method="normal")
        m.fit(Xs, y)
        _, pvals = m.coef_pvalues(Xs, y)
        max_pval = pvals.max()
        if max_pval > alpha:
            worst_local = int(pvals.argmax())
            removed = selected.pop(worst_local)
            print(f"  Backward elimination: removed '{feature_names[removed]}' "
                  f"(p={max_pval:.4f})")
        else:
            break

    selected_names = [feature_names[i] for i in selected]
    print(f"Backward elimination kept: {selected_names}")
    return selected_names


# ===========================================================================
# VIF Analysis
# ===========================================================================

def compute_vif(X: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    """
    Compute Variance Inflation Factor for each feature.

    VIF_j = 1 / (1 - R²_j)  where R²_j is from regressing feature j on others.

    Returns
    -------
    pd.DataFrame with columns ['Feature', 'VIF']
    """
    vif_data = []
    p = X.shape[1]
    for j in range(p):
        y_j = X[:, j]
        X_others = np.delete(X, j, axis=1)
        scaler = StandardScaler()
        X_others_s = scaler.fit_transform(X_others)
        m = MultipleLinearRegression(method="normal")
        m.fit(X_others_s, y_j)
        r2 = r_squared(y_j, m.predict(X_others_s))
        vif = 1 / (1 - r2 + 1e-10)
        vif_data.append({"Feature": feature_names[j], "VIF": round(vif, 3)})
    return pd.DataFrame(vif_data).sort_values("VIF", ascending=False)


# ===========================================================================
# Interaction Terms
# ===========================================================================

def add_interaction_terms(
    X: np.ndarray, feature_names: list[str], pairs: list[tuple[int, int]] | None = None
) -> tuple[np.ndarray, list[str]]:
    """
    Append pairwise interaction columns to X.

    Parameters
    ----------
    pairs : list of (i, j) index tuples; if None, use all pairs

    Returns
    -------
    X_new, new_feature_names
    """
    if pairs is None:
        pairs = list(itertools.combinations(range(X.shape[1]), 2))
    interaction_cols = []
    interaction_names = []
    for i, j in pairs:
        interaction_cols.append((X[:, i] * X[:, j]).reshape(-1, 1))
        interaction_names.append(f"{feature_names[i]}×{feature_names[j]}")
    X_new = np.hstack([X] + interaction_cols)
    return X_new, feature_names + interaction_names


# ===========================================================================
# Plotting helpers
# ===========================================================================

ACCENT  = "#7c83fd"
ACCENT2 = "#f9a64a"
ACCENT3 = "#4af9a6"
ACCENT4 = "#f96a8a"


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


def plot_cv_lambda(
    lambdas: np.ndarray,
    cv_rmse_means: list[float],
    cv_rmse_stds: list[float],
    method: str = "Ridge",
    save_path: str = "part2_cv_lambda.png",
):
    """Plot cross-validated RMSE vs regularisation strength."""
    _style()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(lambdas, cv_rmse_means, yerr=cv_rmse_stds,
                fmt="o-", color=ACCENT, ecolor=ACCENT2, capsize=4, lw=2, ms=5)
    best_idx = int(np.argmin(cv_rmse_means))
    ax.axvline(lambdas[best_idx], color=ACCENT3, ls="--", lw=1.5,
               label=f"Best λ={lambdas[best_idx]:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Regularisation λ (log scale)")
    ax.set_ylabel("CV RMSE")
    ax.set_title(f"Part 2 – {method}: CV RMSE vs λ", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_feature_importance(
    coef: np.ndarray, feature_names: list[str], title: str, save_path: str
):
    """Horizontal bar chart of feature coefficients (importance proxy)."""
    _style()
    sorted_idx = np.argsort(np.abs(coef))
    names_sorted = [feature_names[i] for i in sorted_idx]
    coef_sorted = coef[sorted_idx]
    colors = [ACCENT if c >= 0 else ACCENT4 for c in coef_sorted]

    fig, ax = plt.subplots(figsize=(10, max(5, len(coef) * 0.4)))
    bars = ax.barh(names_sorted, coef_sorted, color=colors, edgecolor="#0f0f1a")
    ax.axvline(0, color="#aaaacc", lw=1)
    ax.set_xlabel("Standardised Coefficient")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, axis="x")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_vif(vif_df: pd.DataFrame, save_path: str = "part2_vif.png"):
    """Bar chart of VIF values."""
    _style()
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [ACCENT4 if v > 10 else (ACCENT2 if v > 5 else ACCENT)
              for v in vif_df["VIF"]]
    ax.barh(vif_df["Feature"], vif_df["VIF"], color=colors, edgecolor="#0f0f1a")
    ax.axvline(5,  color=ACCENT2, ls="--", lw=1.5, label="VIF=5 (moderate)")
    ax.axvline(10, color=ACCENT4, ls="--", lw=1.5, label="VIF=10 (high)")
    ax.set_xlabel("VIF")
    ax.set_title("Part 2 – Variance Inflation Factors", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="x")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ===========================================================================
# Main analysis
# ===========================================================================

def run_part2(output_dir: str = "."):
    """Execute the full Part 2 analysis."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("PART 2 – MULTIPLE LINEAR REGRESSION")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------
    df_raw = generate_dataset()
    feature_cols = [c for c in df_raw.columns if c != "price"]
    df = impute_mean(df_raw, feature_cols)
    df = remove_outliers_iqr(df, "price")

    X_raw = df[feature_cols].values
    y = df["price"].values
    n, p = X_raw.shape
    print(f"Dataset: {n} samples, {p} features")

    # ------------------------------------------------------------------
    # Interaction terms
    # ------------------------------------------------------------------
    key_pairs = [(0, 3), (3, 4), (0, 8)]  # area×age, age×distance, area×basement
    X_inter, feat_inter = add_interaction_terms(X_raw, feature_cols, pairs=key_pairs)
    print(f"Feature matrix with interactions: {X_inter.shape[1]} features")

    # ------------------------------------------------------------------
    # VIF analysis (raw features)
    # ------------------------------------------------------------------
    scaler_raw = StandardScaler()
    X_scaled = scaler_raw.fit_transform(X_raw)
    vif_df = compute_vif(X_scaled, feature_cols)
    print("\nVIF Analysis:\n", vif_df.to_string(index=False))
    plot_vif(vif_df, save_path=f"{output_dir}/part2_vif.png")

    # ------------------------------------------------------------------
    # Feature selection
    # ------------------------------------------------------------------
    print("\n--- Forward Selection ---")
    selected_fwd = forward_selection(X_raw, y, feature_cols)
    print("\n--- Backward Elimination ---")
    selected_bwd = backward_elimination(X_raw, y, feature_cols)

    # ------------------------------------------------------------------
    # Normal Equation (OLS)
    # ------------------------------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2)
    ols = MultipleLinearRegression(method="normal", alpha=0.0)
    ols.fit(X_tr, y_tr)
    y_pred_ols = ols.predict(X_te)
    print("\n--- OLS (Normal Equation) ---")
    for k, v in all_metrics(y_te, y_pred_ols, p, p+1, "OLS").items():
        print(f"  {k}: {v}")
    plot_feature_importance(ols.coef_, feature_cols,
                             "OLS Feature Coefficients",
                             f"{output_dir}/part2_ols_coef.png")

    # ------------------------------------------------------------------
    # Ridge – CV to find optimal lambda
    # ------------------------------------------------------------------
    lambdas = np.logspace(-3, 3, 25)
    cv_means, cv_stds = [], []
    for lam in lambdas:
        cv = kfold_cv(X_scaled, y,
                      model_fn=lambda l=lam: MultipleLinearRegression(
                          method="gradient", alpha=l, max_iter=3000),
                      k=5)
        cv_means.append(cv["mean_rmse"])
        cv_stds.append(cv["std_rmse"])

    best_lam_ridge = lambdas[int(np.argmin(cv_means))]
    print(f"\nBest Ridge lambda (5-fold CV): {best_lam_ridge:.4f}")
    plot_cv_lambda(lambdas, cv_means, cv_stds, "Ridge",
                   save_path=f"{output_dir}/part2_ridge_cv.png")

    ridge = MultipleLinearRegression(method="gradient", alpha=best_lam_ridge, max_iter=5000)
    ridge.fit(X_tr, y_tr)
    y_pred_ridge = ridge.predict(X_te)
    print("\n--- Ridge Regression ---")
    for k, v in all_metrics(y_te, y_pred_ridge, p, p+1, f"Ridge lambda={best_lam_ridge:.4f}").items():
        print(f"  {k}: {v}")
    plot_feature_importance(ridge.coef_, feature_cols,
                             "Ridge Coefficients",
                             f"{output_dir}/part2_ridge_coef.png")

    # ------------------------------------------------------------------
    # Lasso – CV
    # ------------------------------------------------------------------
    cv_means_l, cv_stds_l = [], []
    for lam in lambdas:
        cv = kfold_cv(X_scaled, y,
                      model_fn=lambda l=lam: MultipleLinearRegression(
                          method="lasso", alpha=l, max_iter=3000),
                      k=5)
        cv_means_l.append(cv["mean_rmse"])
        cv_stds_l.append(cv["std_rmse"])

    best_lam_lasso = lambdas[int(np.argmin(cv_means_l))]
    print(f"\nBest Lasso lambda (5-fold CV): {best_lam_lasso:.4f}")
    plot_cv_lambda(lambdas, cv_means_l, cv_stds_l, "Lasso",
                   save_path=f"{output_dir}/part2_lasso_cv.png")

    lasso = MultipleLinearRegression(method="lasso", alpha=best_lam_lasso, max_iter=5000)
    lasso.fit(X_tr, y_tr)
    y_pred_lasso = lasso.predict(X_te)
    print("\n--- Lasso Regression ---")
    for k, v in all_metrics(y_te, y_pred_lasso, p, p+1, f"Lasso lambda={best_lam_lasso:.4f}").items():
        print(f"  {k}: {v}")
    plot_feature_importance(lasso.coef_, feature_cols,
                             "Lasso Coefficients",
                             f"{output_dir}/part2_lasso_coef.png")

    # ------------------------------------------------------------------
    # Summary comparison
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PART 2 SUMMARY")
    print("-" * 70)
    rows = [
        all_metrics(y_te, y_pred_ols,   p, p+1, "OLS"),
        all_metrics(y_te, y_pred_ridge, p, p+1, f"Ridge lambda={best_lam_ridge:.4f}"),
        all_metrics(y_te, y_pred_lasso, p, p+1, f"Lasso lambda={best_lam_lasso:.4f}"),
    ]
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    print()

    return {
        "ols": ols, "ridge": ridge, "lasso": lasso,
        "scaler": scaler_raw, "feature_names": feature_cols,
        "X_test": X_te, "y_test": y_te,
    }


if __name__ == "__main__":
    run_part2(output_dir="outputs")
