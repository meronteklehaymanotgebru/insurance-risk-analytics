"""Modeling utilities for insurance risk prediction."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings("ignore")


def preprocess_features(
    df: pd.DataFrame,
    target: str,
    drop_cols: list = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Prepare features and target for modeling.

    Parameters:
        df: Input DataFrame.
        target: Name of target column.
        drop_cols: Columns to exclude (e.g., ID, date, leaky features).
        test_size: Fraction for test split.
        random_state: Seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    if drop_cols is None:
        drop_cols = [
            "CustomerID", "TransactionDate", "TransactionMonth",
            "YearMonth", "LossRatio", "Margin", "Claimed",
            "UnderwrittenCoverID", "PolicyID", "Country"
        ]

    # Remove target and unwanted columns
    X = df.drop(columns=[col for col in drop_cols + [target] if col in df.columns], errors="ignore")
    y = df[target]

    # Encode categorical columns with label encoding
    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test, X.columns.tolist()


def train_regression_models(X_train, y_train):
    """Train Linear Regression, Random Forest, and XGBoost regression models."""
    models = {}

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    models["Linear Regression"] = lr

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    # XGBoost
    xg = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    xg.fit(X_train, y_train)
    models["XGBoost"] = xg

    return models


def evaluate_regression(model, X_test, y_test):
    """Return RMSE and R² for a regression model."""
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)
    return {"RMSE": round(rmse, 2), "R²": round(r2, 4)}


def train_classification_models(X_train, y_train):
    """Train Logistic Regression, Random Forest, and XGBoost classifiers."""
    models = {}

    # Logistic Regression
    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(X_train, y_train)
    models["Logistic Regression"] = logreg

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    # XGBoost
    xg = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
    xg.fit(X_train, y_train)
    models["XGBoost"] = xg

    return models


def evaluate_classification(model, X_test, y_test):
    """Return accuracy, precision, recall, F1 for a classification model."""
    preds = model.predict(X_test)
    return {
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds), 4),
        "Recall": round(recall_score(y_test, preds), 4),
        "F1": round(f1_score(y_test, preds), 4),
    }


def build_comparison_table(results_dict, metric_type="regression"):
    """
    Build a comparison DataFrame from a dict of model evaluations.

    results_dict: {model_name: {"Metric": value}}
    """
    df = pd.DataFrame(results_dict).T
    df.index.name = "Model"
    return df.reset_index()


def shap_summary(model, X_train, feature_names, model_type="regression"):
    """
    Compute SHAP values and return a summary plot figure.

    Returns:
        shap_values, fig
    """
    if model_type == "regression":
        explainer = shap.Explainer(model, X_train)
        shap_values = explainer(X_train)
        shap.summary_plot(shap_values, X_train, feature_names=feature_names, show=False)
    else:
        # For classification, use probability if available
        explainer = shap.Explainer(model, X_train)
        shap_values = explainer(X_train)
        shap.summary_plot(shap_values, X_train, feature_names=feature_names, show=False)

    fig = shap.pyplot.gcf()
    shap.pyplot.close()
    return shap_values, fig