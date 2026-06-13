"""
data_generator.py
-----------------
Generates the synthetic real estate dataset with:
  - 10,000 samples
  - Correlated features, non-linearities, and interaction terms
  - 5% missing values (randomly distributed)
  - 2% outliers in the price column
"""

import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 10_000, random_seed: int = 42) -> pd.DataFrame:
    """
    Generate the synthetic real estate dataset.

    Parameters
    ----------
    n_samples : int
        Number of property records to generate.
    random_seed : int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame containing all features and the target variable ``price``.
    """
    np.random.seed(random_seed)

    # ------------------------------------------------------------------
    # Feature generation
    # ------------------------------------------------------------------
    area = np.random.normal(2000, 500, n_samples)
    bedrooms = np.random.poisson(3, n_samples) + 1
    bathrooms = bedrooms * 0.8 + np.random.normal(0, 0.5, n_samples)
    age = np.random.exponential(15, n_samples)
    distance_city = np.random.gamma(2, 3, n_samples)
    crime_rate = np.random.exponential(5, n_samples)
    school_rating = np.random.beta(2, 1, n_samples) * 9 + 1
    garage = np.random.binomial(3, 0.6, n_samples)
    basement = area * 0.3 + np.random.normal(0, 200, n_samples)

    # ------------------------------------------------------------------
    # Complex price relationship
    # ------------------------------------------------------------------
    price = (
        150 * area
        + 10_000 * bedrooms
        + 8_000 * bathrooms
        - 300 * age
        - 2_000 * distance_city
        - 1_000 * crime_rate
        + 5_000 * school_rating
        + 3_000 * garage
        + 50 * basement
        + 0.01 * area ** 2        # Non-linear term
        - 100 * age * distance_city  # Interaction term
        + np.random.normal(0, 20_000, n_samples)  # Noise
    )

    df = pd.DataFrame({
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age,
        "distance_city": distance_city,
        "crime_rate": crime_rate,
        "school_rating": school_rating,
        "garage": garage,
        "basement": basement,
        "price": price,
    })

    # ------------------------------------------------------------------
    # Introduce 5% missing values (uniformly across all feature columns)
    # ------------------------------------------------------------------
    feature_cols = [c for c in df.columns if c != "price"]
    for col in feature_cols:
        missing_idx = np.random.choice(n_samples, size=int(0.05 * n_samples), replace=False)
        df.loc[missing_idx, col] = np.nan

    # ------------------------------------------------------------------
    # Introduce 2% outliers in the price column
    # ------------------------------------------------------------------
    outlier_idx = np.random.choice(n_samples, size=int(0.02 * n_samples), replace=False)
    df.loc[outlier_idx, "price"] = df["price"].mean() + np.random.choice(
        [-1, 1], size=len(outlier_idx)
    ) * np.random.uniform(5, 10, size=len(outlier_idx)) * df["price"].std()

    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("real_estate_data.csv", index=False)
    print(f"Dataset saved: {df.shape[0]} rows × {df.shape[1]} columns")
    print(df.describe())
