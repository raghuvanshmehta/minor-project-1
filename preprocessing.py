"""
preprocessing.py
----------------
Shared data-preprocessing utilities used across all three parts:
  - Missing-value imputation (mean & median)
  - IQR-based outlier removal
  - Feature scaling (standardisation & min-max)
  - Train/test split
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Missing-value imputation
# ---------------------------------------------------------------------------

def impute_mean(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Fill NaN values with column mean.

    Parameters
    ----------
    df   : pd.DataFrame
    cols : list of column names to impute

    Returns
    -------
    pd.DataFrame (copy)
    """
    out = df.copy()
    for col in cols:
        out[col] = out[col].fillna(out[col].mean())
    return out


def impute_median(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Fill NaN values with column median.

    Parameters
    ----------
    df   : pd.DataFrame
    cols : list of column names to impute

    Returns
    -------
    pd.DataFrame (copy)
    """
    out = df.copy()
    for col in cols:
        out[col] = out[col].fillna(out[col].median())
    return out


# ---------------------------------------------------------------------------
# Outlier removal
# ---------------------------------------------------------------------------

def remove_outliers_iqr(df: pd.DataFrame, col: str, factor: float = 1.5) -> pd.DataFrame:
    """
    Remove rows where *col* falls outside [Q1 - factor*IQR, Q3 + factor*IQR].

    Parameters
    ----------
    df     : pd.DataFrame
    col    : column to check for outliers
    factor : IQR multiplier (default 1.5)

    Returns
    -------
    pd.DataFrame (copy, filtered)
    """
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    mask = (df[col] >= lower) & (df[col] <= upper)
    return df[mask].copy()


# ---------------------------------------------------------------------------
# Feature scaling
# ---------------------------------------------------------------------------

class StandardScaler:
    """
    Standardise features to zero mean and unit variance (z-score).

    Attributes
    ----------
    mean_ : np.ndarray
    std_  : np.ndarray
    """

    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        """Compute per-column mean and std from training data."""
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0  # Avoid division by zero
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply standardisation."""
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit then transform."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """Reverse standardisation."""
        return X_scaled * self.std_ + self.mean_


class MinMaxScaler:
    """
    Scale features to [0, 1].

    Attributes
    ----------
    min_ : np.ndarray
    max_ : np.ndarray
    """

    def __init__(self):
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        rng = self.max_ - self.min_
        rng[rng == 0] = 1.0
        return (X - self.min_) / rng

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split arrays into random train and test subsets.

    Parameters
    ----------
    X           : feature matrix
    y           : target vector
    test_size   : fraction of samples for the test set
    random_seed : reproducibility seed

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    np.random.seed(random_seed)
    n = len(y)
    idx = np.random.permutation(n)
    split = int(n * (1 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
