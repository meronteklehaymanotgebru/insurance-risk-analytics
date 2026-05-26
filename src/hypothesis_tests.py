"""Hypothesis testing utilities for ACIS insurance risk analysis."""

import pandas as pd
import numpy as np
from scipy import stats

def test_difference_proportions(
    df: pd.DataFrame,
    feature: str,
    target: str = "Claimed",
    group_a: str = None,
    group_b: str = None,
    alpha: float = 0.05
) -> dict:
    """
    Chi‑squared test for difference in proportions (claim frequency)
    between two categories of a feature.

    Parameters
    ----------
    df : DataFrame
    feature : str
        Categorical column to segment by.
    target : str
        Binary column (True/False).
    group_a, group_b : str
        The two categories to compare. If None, the first two are used.
    alpha : float
        Significance level.

    Returns
    -------
    dict with keys: test_type, feature, group_a, group_b, p_value,
                    reject_H0, interpretation.
    """
    if group_a is None or group_b is None:
        cats = df[feature].dropna().unique()
        if len(cats) < 2:
            raise ValueError(f"Feature {feature} has less than 2 categories.")
        group_a, group_b = cats[0], cats[1]

    subset = df[df[feature].isin([group_a, group_b])]
    contingency = pd.crosstab(subset[feature], subset[target])

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    reject = p_value < alpha

    interpretation = (
        f"Reject H₀: significant difference in claim frequency between "
        f"{group_a} and {group_b} (p = {p_value:.4f})."
        if reject else
        f"Fail to reject H₀: no significant difference in claim frequency "
        f"between {group_a} and {group_b} (p = {p_value:.4f})."
    )
    return {
        "test_type": "chi-squared (proportions)",
        "feature": feature,
        "group_a": group_a,
        "group_b": group_b,
        "p_value": p_value,
        "reject_H0": reject,
        "interpretation": interpretation
    }

def test_difference_means(
    df: pd.DataFrame,
    feature: str,
    kpi: str = "Margin",
    group_a: str = None,
    group_b: str = None,
    alpha: float = 0.05
) -> dict:
    """
    Independent t‑test for difference in means of a numerical KPI
    between two categories of a feature.

    Parameters
    ----------
    df : DataFrame
    feature : str
        Categorical column to segment by.
    kpi : str
        Numerical column to compare (e.g., 'TotalClaims', 'Margin').
    group_a, group_b : str
        The two categories to compare.
    alpha : float
        Significance level.

    Returns
    -------
    dict with keys: test_type, feature, group_a, group_b, kpi,
                    p_value, reject_H0, interpretation.
    """
    if group_a is None or group_b is None:
        cats = df[feature].dropna().unique()
        if len(cats) < 2:
            raise ValueError(f"Feature {feature} has less than 2 categories.")
        group_a, group_b = cats[0], cats[1]

    data_a = df.loc[df[feature] == group_a, kpi].dropna()
    data_b = df.loc[df[feature] == group_b, kpi].dropna()

    t_stat, p_value = stats.ttest_ind(data_a, data_b, equal_var=False)
    reject = p_value < alpha

    interpretation = (
        f"Reject H₀: significant difference in {kpi} between "
        f"{group_a} and {group_b} (p = {p_value:.4f})."
        if reject else
        f"Fail to reject H₀: no significant difference in {kpi} "
        f"between {group_a} and {group_b} (p = {p_value:.4f})."
    )
    return {
        "test_type": "t-test (means)",
        "feature": feature,
        "group_a": group_a,
        "group_b": group_b,
        "kpi": kpi,
        "p_value": p_value,
        "reject_H0": reject,
        "interpretation": interpretation
    }

def test_hypothesis_table(*results) -> pd.DataFrame:
    """Combine test result dicts into a formatted summary table."""
    rows = []
    for res in results:
        rows.append({
            "Hypothesis": f"No difference in {res.get('kpi', 'Claim Frequency')} by {res['feature']}",
            "Test": res["test_type"],
            "Groups Compared": f"{res['group_a']} vs {res['group_b']}",
            "P-value": f"{res['p_value']:.4f}",
            "Decision": "Reject H₀" if res["reject_H0"] else "Fail to reject H₀"
        })
    return pd.DataFrame(rows)