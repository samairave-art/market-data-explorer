import numpy as np


def validate_prices(df):
    """Validate a market-price DataFrame."""

    if df.empty:
        raise ValueError("Price dataframe is empty.")

    if df.index.duplicated().any():
        raise ValueError("Duplicate dates detected.")

    if not df.index.is_monotonic_increasing:
        raise ValueError("Dates are not sorted.")

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        raise ValueError("No numeric price columns found.")

    if numeric_df.isna().all().any():
        raise ValueError(
            "At least one column contains only missing values."
        )

    if np.isinf(numeric_df).any().any():
        raise ValueError("Infinite values detected.")

    if (numeric_df <= 0).any().any():
        raise ValueError(
            "Non-positive prices detected."
        )

    return True