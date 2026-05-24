import pandas as pd
import numpy as np
import sys
import os

def clean_data(input_path, output_path):
    df = pd.read_csv(input_path, parse_dates=["TransactionDate"])
    
    # Example cleaning steps (adjust based on your EDA findings)
    # 1. Drop columns with >30% missing (if any)
    threshold = 0.3
    missing_pct = df.isnull().mean()
    cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
    
    # 2. Impute or drop rows (example: drop rows where TotalPremium is missing)
    df = df.dropna(subset=["TotalPremium", "TotalClaims"])
    
    # 3. Create derived columns (consistent with your EDA)
    df["TransactionMonth"] = pd.to_datetime(df["TransactionDate"]).dt.to_period("M").dt.to_timestamp()
    df["YearMonth"] = pd.to_datetime(df["TransactionDate"]).dt.strftime("%Y-%m")
    df["LossRatio"] = df["TotalClaims"] / df["TotalPremium"]
    df["Margin"] = df["TotalPremium"] - df["TotalClaims"]
    
    # 4. Save cleaned data
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path}")

if __name__ == "__main__":
    clean_data("data/insurance_data.csv", "data/insurance_data_cleaned.csv")