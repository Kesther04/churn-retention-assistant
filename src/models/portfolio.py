"""Scores every customer in the dataset for the dashboard overview."""

from pathlib import Path

import pandas as pd

from src.models.predict import load_artifacts, risk_level

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "Telco-Customer-Churn.csv"


def load_scored_customers() -> pd.DataFrame:
    """Returns the dataset with churn_probability, risk_level and revenue_at_risk added.

    Includes customers who already left (Churn == "Yes"), so filter them out when
    reporting on current risk.
    """
    customers = pd.read_csv(DATA_PATH)
    # TotalCharges is blank for customers who have not been billed yet.
    customers["TotalCharges"] = pd.to_numeric(customers["TotalCharges"], errors="coerce").fillna(0)

    preprocessor, model = load_artifacts()
    customers["churn_probability"] = model.predict_proba(preprocessor.transform(customers))[:, 1]
    customers["risk_level"] = customers["churn_probability"].map(risk_level)
    customers["revenue_at_risk"] = customers["churn_probability"] * customers["MonthlyCharges"]
    return customers
