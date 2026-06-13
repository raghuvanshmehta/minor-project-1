"""
test_regression.py
------------------
Unit tests for all regression classes.
Run with:  python test_regression.py
"""

import unittest
import numpy as np

from preprocessing import (
    impute_mean, impute_median, remove_outliers_iqr,
    StandardScaler, MinMaxScaler, train_test_split,
)
from metrics import r_squared, rmse, mae, mape, aic, bic
from part1_simple_regression import SimpleLinearRegression
from part2_multiple_regression import (
    MultipleLinearRegression, kfold_cv, compute_vif,
    add_interaction_terms,
)
from part3_polynomial_regression import PolynomialFeatures, PolynomialRegression


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_linear_data(n=200, w=3.0, b=10.0, noise=0.5, seed=0):
    np.random.seed(seed)
    x = np.random.uniform(0, 10, n)
    y = w * x + b + np.random.normal(0, noise, n)
    return x, y


def make_multi_data(n=200, seed=0):
    np.random.seed(seed)
    X = np.random.randn(n, 4)
    w = np.array([2.0, -1.5, 0.8, 3.2])
    y = X @ w + 5.0 + np.random.normal(0, 0.5, n)
    return X, y


# ===========================================================================
# Preprocessing
# ===========================================================================

class TestPreprocessing(unittest.TestCase):

    def test_impute_mean_fills_nan(self):
        import pandas as pd
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 4.0]})
        out = impute_mean(df, ["a", "b"])
        self.assertFalse(out.isnull().any().any())
        self.assertAlmostEqual(out["a"].iloc[1], 2.0)

    def test_impute_median_fills_nan(self):
        import pandas as pd
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 5.0]})
        out = impute_median(df, ["a"])
        self.assertFalse(out.isnull().any().any())
        # Median of [1, 3, 5] = 3
        self.assertAlmostEqual(out["a"].iloc[1], 3.0)

    def test_iqr_removes_outliers(self):
        import pandas as pd
        vals = list(range(100)) + [10000, -10000]
        df = pd.DataFrame({"x": vals})
        out = remove_outliers_iqr(df, "x")
        self.assertTrue(len(out) < len(df))
        self.assertFalse((out["x"] > 200).any())

    def test_standard_scaler(self):
        X = np.random.randn(100, 3)
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        self.assertAlmostEqual(float(Xs.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(Xs.std()), 1.0, places=3)

    def test_minmax_scaler(self):
        X = np.random.uniform(2, 8, (100, 2))
        sc = MinMaxScaler()
        Xs = sc.fit_transform(X)
        self.assertAlmostEqual(float(Xs.min()), 0.0, places=5)
        self.assertAlmostEqual(float(Xs.max()), 1.0, places=5)

    def test_train_test_split_sizes(self):
        X = np.arange(100).reshape(50, 2)
        y = np.arange(50)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
        self.assertEqual(len(y_te), 10)
        self.assertEqual(len(y_tr), 40)


# ===========================================================================
# Metrics
# ===========================================================================

class TestMetrics(unittest.TestCase):

    def test_r2_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(r_squared(y, y), 1.0)

    def test_r2_zero(self):
        y = np.array([1.0, 2.0, 3.0])
        y_pred = np.full_like(y, y.mean())
        self.assertAlmostEqual(r_squared(y, y_pred), 0.0, places=5)

    def test_rmse_known(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 4.0])
        # error = [0, 0, 1], MSE=1/3, RMSE=sqrt(1/3)
        self.assertAlmostEqual(rmse(y_true, y_pred), np.sqrt(1 / 3), places=6)

    def test_mae_known(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 3.0, 4.0])
        self.assertAlmostEqual(mae(y_true, y_pred), 1.0)

    def test_aic_bic_shape(self):
        y = np.random.randn(100)
        y_pred = y + np.random.randn(100) * 0.1
        a = aic(y, y_pred, n_params=3)
        b = bic(y, y_pred, n_params=3)
        self.assertIsInstance(a, float)
        self.assertIsInstance(b, float)


# ===========================================================================
# Simple Linear Regression
# ===========================================================================

class TestSimpleLinearRegression(unittest.TestCase):

    def setUp(self):
        x_raw, self.y = make_linear_data(w=3.0, b=10.0, noise=0.3)
        # Normalise x to zero-mean unit-std so gradient stays stable
        self.x_mean = x_raw.mean()
        self.x_std  = x_raw.std()
        self.x = (x_raw - self.x_mean) / self.x_std
        self.model = SimpleLinearRegression(
            learning_rate=0.1, max_iter=20_000, tol=1e-9,
            lr_schedule="step_decay", decay_steps=4000, decay_rate=0.5,
        )
        self.model.fit(self.x, self.y)

    def test_slope_close(self):
        # True slope in normalised space = 3.0 * x_std ≈ 3 * 2.89 ≈ 8.66
        expected_w = 3.0 * self.x_std
        self.assertAlmostEqual(self.model.w_, expected_w, delta=1.0)

    def test_intercept_close(self):
        # Intercept in normalised space = b + w * x_mean = 10 + 3*5 = 25
        expected_b = 10.0 + 3.0 * self.x_mean
        self.assertAlmostEqual(self.model.b_, expected_b, delta=1.0)

    def test_cost_decreasing(self):
        hist = self.model.cost_history_
        self.assertGreater(hist[0], hist[-1])

    def test_predict_shape(self):
        preds = self.model.predict(self.x)
        self.assertEqual(preds.shape, self.x.shape)

    def test_r2_high(self):
        preds = self.model.predict(self.x)
        self.assertGreater(r_squared(self.y, preds), 0.95)

    def test_confidence_interval(self):
        x_new = np.array([3.0, 5.0, 7.0])
        lo, hi = self.model.confidence_interval(self.x, self.y, x_new)
        self.assertTrue(np.all(lo < hi))
        y_hat = self.model.predict(x_new)
        self.assertTrue(np.all((lo <= y_hat) & (y_hat <= hi)))

    def test_convergence_before_max_iter(self):
        self.assertLess(self.model.n_iter_, 20_000)


# ===========================================================================
# Multiple Linear Regression
# ===========================================================================

class TestMultipleLinearRegression(unittest.TestCase):

    def setUp(self):
        self.X, self.y = make_multi_data()
        self.scaler = StandardScaler()
        self.Xs = self.scaler.fit_transform(self.X)

    def test_normal_equation_r2(self):
        m = MultipleLinearRegression(method="normal")
        m.fit(self.Xs, self.y)
        self.assertGreater(r_squared(self.y, m.predict(self.Xs)), 0.95)

    def test_gradient_r2(self):
        m = MultipleLinearRegression(method="gradient", alpha=0.01, max_iter=5000)
        m.fit(self.Xs, self.y)
        self.assertGreater(r_squared(self.y, m.predict(self.Xs)), 0.90)

    def test_lasso_r2(self):
        m = MultipleLinearRegression(method="lasso", alpha=0.001, max_iter=5000)
        m.fit(self.Xs, self.y)
        self.assertGreater(r_squared(self.y, m.predict(self.Xs)), 0.90)

    def test_ridge_shrinks_coefficients(self):
        m_ols   = MultipleLinearRegression(method="normal", alpha=0.0)
        m_ridge = MultipleLinearRegression(method="normal", alpha=1000.0)
        m_ols.fit(self.Xs, self.y)
        m_ridge.fit(self.Xs, self.y)
        self.assertLess(np.sum(m_ridge.coef_ ** 2), np.sum(m_ols.coef_ ** 2))

    def test_predict_shape(self):
        m = MultipleLinearRegression(method="normal")
        m.fit(self.Xs, self.y)
        self.assertEqual(m.predict(self.Xs).shape, (len(self.y),))

    def test_pvalues_shape(self):
        m = MultipleLinearRegression(method="normal")
        m.fit(self.Xs, self.y)
        se, pvals = m.coef_pvalues(self.Xs, self.y)
        self.assertEqual(len(pvals), self.Xs.shape[1])
        self.assertTrue(np.all((pvals >= 0) & (pvals <= 1)))


class TestKFoldCV(unittest.TestCase):

    def test_cv_returns_correct_keys(self):
        X, y = make_multi_data()
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        result = kfold_cv(Xs, y,
                           model_fn=lambda: MultipleLinearRegression(method="normal"),
                           k=3)
        for key in ["mean_rmse", "std_rmse", "mean_r2", "rmse_scores"]:
            self.assertIn(key, result)

    def test_cv_rmse_positive(self):
        X, y = make_multi_data()
        sc = StandardScaler()
        Xs = sc.fit_transform(X)
        result = kfold_cv(Xs, y,
                           model_fn=lambda: MultipleLinearRegression(method="normal"),
                           k=3)
        self.assertGreater(result["mean_rmse"], 0)


class TestVIF(unittest.TestCase):

    def test_vif_independent_features(self):
        """Uncorrelated features should have VIF ≈ 1."""
        np.random.seed(0)
        X = np.random.randn(300, 3)
        names = ["a", "b", "c"]
        vif_df = compute_vif(X, names)
        for v in vif_df["VIF"]:
            self.assertLess(v, 5.0)

    def test_vif_collinear_features(self):
        """Highly collinear features should have high VIF."""
        np.random.seed(0)
        x1 = np.random.randn(300)
        x2 = x1 + np.random.randn(300) * 0.01  # nearly identical
        X = np.column_stack([x1, x2, np.random.randn(300)])
        vif_df = compute_vif(X, ["x1", "x2", "x3"])
        high_vif = vif_df[vif_df["Feature"].isin(["x1", "x2"])]["VIF"].values
        self.assertTrue(any(v > 50 for v in high_vif))


class TestInteractionTerms(unittest.TestCase):

    def test_shape(self):
        X = np.random.randn(50, 3)
        names = ["a", "b", "c"]
        X_new, new_names = add_interaction_terms(X, names)
        # 3 original + 3 pairwise = 6 features
        self.assertEqual(X_new.shape[1], 6)
        self.assertEqual(len(new_names), 6)


# ===========================================================================
# Polynomial Regression
# ===========================================================================

class TestPolynomialFeatures(unittest.TestCase):

    def test_shape_degree3(self):
        x = np.random.randn(50)
        pf = PolynomialFeatures(degree=3)
        X = pf.fit_transform(x)
        self.assertEqual(X.shape, (50, 3))

    def test_values_correct(self):
        x = np.array([2.0, 3.0])
        pf = PolynomialFeatures(degree=2)
        X = pf.fit_transform(x)
        np.testing.assert_allclose(X[:, 0], [2.0, 3.0])
        np.testing.assert_allclose(X[:, 1], [4.0, 9.0])


class TestPolynomialRegression(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.x = np.linspace(-3, 3, 300)
        self.y = 2 * self.x ** 2 - 3 * self.x + 1 + np.random.randn(300) * 0.5

    def test_degree2_fits_quadratic(self):
        m = PolynomialRegression(degree=2, alpha=0.001, max_iter=15_000)
        m.fit(self.x, self.y)
        r2 = r_squared(self.y, m.predict(self.x))
        self.assertGreater(r2, 0.95)

    def test_higher_degree_no_worse(self):
        r2_scores = []
        for deg in [1, 2, 3]:
            m = PolynomialRegression(degree=deg, alpha=0.01, max_iter=10_000)
            m.fit(self.x, self.y)
            r2_scores.append(r_squared(self.y, m.predict(self.x)))
        # Degree 2 should beat degree 1
        self.assertGreater(r2_scores[1], r2_scores[0])

    def test_early_stopping_reduces_iters(self):
        x_tr = self.x[:200]
        y_tr = self.y[:200]
        x_val = self.x[200:]
        y_val = self.y[200:]
        m = PolynomialRegression(degree=3, alpha=0.1, max_iter=50_000, patience=50)
        m.fit(x_tr, y_tr, x_val=x_val, y_val=y_val)
        self.assertLess(m.n_iter_, 50_000)

    def test_predict_shape(self):
        m = PolynomialRegression(degree=2, max_iter=1000)
        m.fit(self.x, self.y)
        self.assertEqual(m.predict(self.x).shape, (len(self.x),))


# ===========================================================================
# Run tests
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
