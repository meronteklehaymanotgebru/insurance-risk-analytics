"""Reusable plotting and analysis functions for EDA."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set a consistent style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

def plot_numeric_histograms(df: pd.DataFrame, cols: list = None):
    """Plot histograms for a list of numerical columns."""
    if cols is None:
        cols = ["TotalPremium", "TotalClaims", "AnnualPremium", "Deductible",
                "NCD", "CustomValueEstimate", "AnnualIncome", "RiskScore"]
    n_cols = 3
    n_rows = (len(cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 4))
    axes = axes.flatten()
    for ax, col in zip(axes, cols):
        df[col].hist(bins=30, ax=ax, edgecolor="black")
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel("")
    # Hide unused axes
    for ax in axes[len(cols):]:
        ax.set_visible(False)
    plt.tight_layout()
    return fig

def plot_categorical_bars(df: pd.DataFrame, cols: list = None, top_n: int = 10):
    """Plot bar charts for categorical columns."""
    if cols is None:
        cols = ["Province", "Gender", "VehicleType", "CoverType", "AutoMake"]
    n_cols = 2
    n_rows = (len(cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5 * n_rows))
    axes = axes.flatten()
    for ax, col in zip(axes, cols):
        counts = df[col].value_counts().head(top_n)
        sns.barplot(x=counts.values, y=counts.index, ax=ax, palette="viridis")
        ax.set_title(f"Top {top_n} {col}")
    # Hide unused axes
    for ax in axes[len(cols):]:
        ax.set_visible(False)
    plt.tight_layout()
    return fig

def plot_box_outliers(df: pd.DataFrame, cols: list = None):
    """Create box plots to detect outliers in numerical columns."""
    if cols is None:
        cols = ["TotalPremium", "TotalClaims", "CustomValueEstimate", "AnnualIncome"]
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 6))
    if len(cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        sns.boxplot(y=df[col], ax=ax, color="lightblue")
        ax.set_title(f"Box plot of {col}")
    plt.tight_layout()
    return fig

def correlation_heatmap(df: pd.DataFrame, cols: list = None):
    """Plot correlation heatmap for selected numerical columns."""
    if cols is None:
        cols = ["TotalPremium", "TotalClaims", "AnnualPremium", "Deductible",
                "NCD", "CustomValueEstimate", "AnnualIncome", "RiskScore"]
    corr = df[cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                square=True, ax=ax, linewidths=0.5)
    ax.set_title("Correlation Matrix")
    return fig

def loss_ratio_by_category(df: pd.DataFrame, group_col: str, top_n: int = None):
    """
    Compute and plot LossRatio by a categorical column.
    Returns a summary DataFrame.
    """
    summary = df.groupby(group_col).agg(
        TotalPremium=("TotalPremium", "sum"),
        TotalClaims=("TotalClaims", "sum"),
        LossRatio=("LossRatio", "mean"),
        Count=("CustomerID", "count")
    ).reset_index()
    summary["OverallLossRatio"] = summary["TotalClaims"] / summary["TotalPremium"]
    summary = summary.sort_values("OverallLossRatio", ascending=False)
    if top_n:
        summary = summary.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=summary, x=group_col, y="OverallLossRatio", ax=ax, palette="rocket")
    ax.set_title(f"Loss Ratio by {group_col}")
    ax.set_ylabel("Loss Ratio (TotalClaims / TotalPremium)")
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    return summary, fig