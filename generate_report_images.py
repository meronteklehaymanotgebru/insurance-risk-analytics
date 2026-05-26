#!/usr/bin/env python3
"""
Generate all figures required for the interim report.
No dependencies on custom src package – loads CSV directly.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------
# 0. Setup
# -------------------------------------------------------------------
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
OUT_DIR = "reports/images"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------------------------------------------
# 1. Load the cleaned data
# -------------------------------------------------------------------
DATA_PATH = "data/insurance_data_cleaned.csv"
df = pd.read_csv(DATA_PATH, parse_dates=["TransactionDate"])

# Derive metrics (same as data_loader)
df["TransactionMonth"] = df["TransactionDate"].dt.to_period("M").dt.to_timestamp()
df["YearMonth"] = df["TransactionDate"].dt.strftime("%Y-%m")
df["LossRatio"] = df["TotalClaims"] / df["TotalPremium"]
df["Margin"] = df["TotalPremium"] - df["TotalClaims"]
df["Claimed"] = df["TotalClaims"] > 0

# -------------------------------------------------------------------
# 2. Figure 1: Loss Ratio by Province
# -------------------------------------------------------------------
prov_loss = df.groupby("Province").agg(
    TotalPremium=("TotalPremium", "sum"),
    TotalClaims=("TotalClaims", "sum")
).reset_index()
prov_loss["LossRatio"] = prov_loss["TotalClaims"] / prov_loss["TotalPremium"]
prov_loss = prov_loss.sort_values("LossRatio", ascending=False)

fig1, ax1 = plt.subplots(figsize=(10, 6))
sns.barplot(data=prov_loss, x="Province", y="LossRatio", palette="coolwarm", ax=ax1)
ax1.set_title("Loss Ratio by Province", fontsize=14, fontweight="bold")
ax1.set_ylabel("Loss Ratio (TotalClaims / TotalPremium)")
for p in ax1.patches:
    ax1.annotate(f"{p.get_height():.3f}",
                 (p.get_x() + p.get_width() / 2., p.get_height()),
                 ha='center', va='bottom')
plt.tight_layout()
fig1.savefig(os.path.join(OUT_DIR, "loss_ratio_province.png"), dpi=150, bbox_inches="tight")
plt.close(fig1)

# -------------------------------------------------------------------
# 3. Figure 2: Box plots
# -------------------------------------------------------------------
box_cols = ["TotalPremium", "TotalClaims", "CustomValueEstimate", "AnnualIncome"]
fig2, axes2 = plt.subplots(1, len(box_cols), figsize=(16, 5))
for ax, col in zip(axes2, box_cols):
    sns.boxplot(y=df[col], ax=ax, color="lightblue")
    ax.set_title(col, fontsize=12)
    ax.set_ylabel("")
plt.suptitle("Box Plots of Key Financial Features", fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
fig2.savefig(os.path.join(OUT_DIR, "box_plots.png"), dpi=150, bbox_inches="tight")
plt.close(fig2)

# -------------------------------------------------------------------
# 4. Figure 3: Temporal trends
# -------------------------------------------------------------------
monthly = df.groupby("YearMonth").agg(
    ClaimCount=("Claimed", "sum"),
    PolicyCount=("CustomerID", "count"),
    AvgClaimAmount=("TotalClaims", "mean")
).reset_index()
monthly["ClaimFrequency"] = monthly["ClaimCount"] / monthly["PolicyCount"]
monthly = monthly.sort_values("YearMonth")

fig3, ax1 = plt.subplots(figsize=(14, 6))
ax1.plot(monthly["YearMonth"], monthly["ClaimFrequency"], marker="o", color="tab:blue", linewidth=2)
ax1.set_ylabel("Claim Frequency", color="tab:blue", fontsize=12)
ax1.set_xlabel("Month")
ax1.tick_params(axis='y', labelcolor="tab:blue")
ax2 = ax1.twinx()
ax2.plot(monthly["YearMonth"], monthly["AvgClaimAmount"], marker="s", color="tab:red", linewidth=2)
ax2.set_ylabel("Average Claim Amount", color="tab:red", fontsize=12)
ax2.tick_params(axis='y', labelcolor="tab:red")
ax1.set_title("Monthly Claim Frequency and Average Severity", fontsize=14, fontweight="bold")
ax1.set_xticklabels(monthly["YearMonth"], rotation=45)
plt.tight_layout()
fig3.savefig(os.path.join(OUT_DIR, "temporal_trends.png"), dpi=150, bbox_inches="tight")
plt.close(fig3)

# -------------------------------------------------------------------
# 5. Figure 4: Correlation Heatmap
# -------------------------------------------------------------------
corr_cols = [
    "TotalPremium", "TotalClaims", "AnnualPremium", "Deductible",
    "NCD", "CustomValueEstimate", "AnnualIncome", "RiskScore"
]
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
fig4, ax4 = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            square=True, ax=ax4, linewidths=0.5, cbar_kws={"shrink": 0.8})
ax4.set_title("Correlation Matrix of Key Financial Features", fontsize=14, fontweight="bold")
plt.tight_layout()
fig4.savefig(os.path.join(OUT_DIR, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close(fig4)

print(f"All figures saved to '{OUT_DIR}'.")