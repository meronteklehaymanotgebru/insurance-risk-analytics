"""Data loading and preprocessing functions for ACIS insurance data."""

import pandas as pd
import os

def load_data(file_path: str = "data/insurance_data.csv") -> pd.DataFrame:
    """
    Load the insurance CSV and perform basic preprocessing.

    Returns:
        pd.DataFrame with additional columns:
            - TransactionMonth (datetime)
            - YearMonth (YYYY-MM string)
            - LossRatio (TotalClaims / TotalPremium)
            - Margin (TotalPremium - TotalClaims)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at {file_path}")

    df = pd.read_csv(file_path, parse_dates=["TransactionDate"])

    # Derived temporal features
    df["TransactionMonth"] = df["TransactionDate"].dt.to_period("M").dt.to_timestamp()
    df["YearMonth"] = df["TransactionDate"].dt.strftime("%Y-%m")

    # Core metrics
    df["LossRatio"] = df["TotalClaims"] / df["TotalPremium"]
    df["Margin"] = df["TotalPremium"] - df["TotalClaims"]

    # Ensure correct dtypes (categorical columns for analysis)
    cat_cols = [
        "Gender", "Province", "VehicleType", "CoverType", "CoverCategory",
        "AutoMake", "VehicleModel", "MaritalStatus", "Citizenship", "LegalType",
        "Title", "Language", "Bank", "AccountType", "Section", "Product",
        "StatutoryClass", "StatutoryRiskType"
    ]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    return df

def get_summary_stats(df: pd.DataFrame, cols: list = None) -> pd.DataFrame:
    """
    Return descriptive statistics for selected numerical columns.
    If cols is None, use common financial columns.
    """
    if cols is None:
        cols = ["TotalPremium", "TotalClaims", "AnnualPremium", "Deductible",
                "NCD", "CustomValueEstimate", "AnnualIncome", "RiskScore",
                "LossRatio", "Margin"]
    return df[cols].describe()

def missing_values_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with missing value counts and percentage."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    report = pd.DataFrame({
        "Missing": missing,
        "Percentage": missing_pct
    })
    return report[report["Missing"] > 0].sort_values("Missing", ascending=False)