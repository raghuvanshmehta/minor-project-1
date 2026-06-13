"""
metrics.py
----------
Shared regression performance metrics and bootstrap confidence intervals.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R²."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot


def adjusted_r_squared(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> float:
    """Adjusted R² penalised for the number of predictors."""
    n = len(y_true)
    r2 = r_squared(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - n_features - 1)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error (%)."""
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)


def aic(y_true: np.ndarray, y_pred: np.ndarray, n_params: int) -> float:
    """Akaike Information Criterion (assumes Gaussian errors)."""
    n = len(y_true)
    sse = np.sum((y_true - y_pred) ** 2)
    sigma2 = sse / n
    log_lik = -n / 2 * np.log(2 * np.pi * sigma2) - sse / (2 * sigma2)
    return 2 * n_params - 2 * log_lik


def bic(y_true: np.ndarray, y_pred: np.ndarray, n_params: int) -> float:
    """Bayesian Information Criterion (assumes Gaussian errors)."""
    n = len(y_true)
    sse = np.sum((y_true - y_pred) ** 2)
    sigma2 = sse / n
    log_lik = -n / 2 * np.log(2 * np.pi * sigma2) - sse / (2 * sigma2)
    return np.log(n) * n_params - 2 * log_lik


def all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int,
    n_params: int,
    label: str = "Model",
) -> dict:
    """
    Return a dictionary of all metrics.

    Parameters
    ----------
    y_true     : ground-truth target
    y_pred     : model predictions
    n_features : number of predictor features (for Adj-R²)
    n_params   : total number of parameters including intercept (for AIC/BIC)
    label      : human-readable model name
    """
    return {
        "Model":       label,
        "R²":          round(r_squared(y_true, y_pred), 6),
        "Adj-R²":      round(adjusted_r_squared(y_true, y_pred, n_features), 6),
        "RMSE":        round(rmse(y_true, y_pred), 2),
        "MAE":         round(mae(y_true, y_pred), 2),
        "MAPE (%)":    round(mape(y_true, y_pred), 4),
        "AIC":         round(aic(y_true, y_pred, n_params), 2),
        "BIC":         round(bic(y_true, y_pred, n_params), 2),
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals for metrics
# ---------------------------------------------------------------------------

def bootstrap_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_seed: int = 42,
) -> tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for a scalar metric.

    Parameters
    ----------
    y_true      : ground-truth values
    y_pred      : predicted values
    metric_fn   : callable(y_true, y_pred) -> float
    n_bootstrap : number of bootstrap resamples
    ci          : confidence level (e.g. 0.95)
    random_seed : reproducibility seed

    Returns
    -------
    (point_estimate, lower_bound, upper_bound)
    """
    np.random.seed(random_seed)
    n = len(y_true)
    boot_scores = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        boot_scores.append(metric_fn(y_true[idx], y_pred[idx]))
    boot_scores = np.array(boot_scores)
    alpha = 1 - ci
    lower = np.percentile(boot_scores, 100 * alpha / 2)
    upper = np.percentile(boot_scores, 100 * (1 - alpha / 2))
    return metric_fn(y_true, y_pred), lower, upper
