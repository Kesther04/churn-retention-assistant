"""Churn prediction: input validation, scoring and per-customer risk drivers."""

import math
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

# Suppress unpickling version warnings
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

MODEL_DIR = Path(__file__).resolve().parent
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
MODEL_PATH = MODEL_DIR / "best_model_logistic_regression.joblib"

DEFAULT_CUSTOMER_FEATURES = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 70.0,
}

# Accepted ranges. Values outside them are rejected rather than extrapolated.
NUMERIC_BOUNDS = {
    "tenure": (0, 120),
    "MonthlyCharges": (0, 300),
    "TotalCharges": (0, 36_000),
}

INTERNET_ADDONS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)
NO_INTERNET = "No internet service"

# Averages in the training data, used as the reference point for risk drivers.
AVERAGE_TENURE = 32
AVERAGE_MONTHLY_CHARGES = 65.0

_CANONICAL_KEYS = {key.lower(): key for key in DEFAULT_CUSTOMER_FEATURES}


@lru_cache(maxsize=1)
def load_artifacts() -> Tuple[Any, Any]:
    """Loads the preprocessor and model once per process.

    joblib files can run code when loaded, so only ever load these fixed paths.
    """
    if not PREPROCESSOR_PATH.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run notebooks/02_model_training.ipynb first."
        )
    return joblib.load(PREPROCESSOR_PATH), joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def _allowed_categories() -> Dict[str, Tuple[Any, ...]]:
    preprocessor, _ = load_artifacts()
    columns = next(cols for name, _, cols in preprocessor.transformers_ if name == "cat")
    encoder = preprocessor.named_transformers_["cat"]
    return {col: tuple(cats) for col, cats in zip(columns, encoder.categories_)}


def _to_number(name: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.") from None
    low, high = NUMERIC_BOUNDS[name]
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return number


def _normalise(customer_data: Dict[str, Any]) -> Dict[str, Any]:
    """Validates input and fills in every feature the model expects."""
    if not isinstance(customer_data, dict):
        raise ValueError("Customer data must be a dictionary.")

    # Match keys case-insensitively so "Tenure" is not silently ignored.
    provided = {}
    for key, value in customer_data.items():
        canonical = _CANONICAL_KEYS.get(str(key).lower())
        if canonical and value is not None:
            provided[canonical] = value

    row = {**DEFAULT_CUSTOMER_FEATURES, **provided}
    row["tenure"] = _to_number("tenure", row["tenure"])
    row["MonthlyCharges"] = _to_number("MonthlyCharges", row["MonthlyCharges"])
    row["TotalCharges"] = _to_number(
        "TotalCharges",
        provided.get("TotalCharges", row["tenure"] * row["MonthlyCharges"]),
    )

    # Keep add-ons consistent with the internet service, as in the training data.
    for addon in INTERNET_ADDONS:
        if row["InternetService"] == "No":
            row[addon] = NO_INTERNET
        elif row[addon] == NO_INTERNET:
            row[addon] = "No"

    for name, allowed in _allowed_categories().items():
        if row[name] not in allowed:
            options = ", ".join(str(option) for option in allowed)
            raise ValueError(f"{name} must be one of: {options}.")
    return row


def _counterfactuals(row: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Lists (driver label, changes to the row) pairs to compare against."""
    options: List[Tuple[str, Dict[str, Any]]] = []

    if row["Contract"] != "Two year":
        options.append((f"{row['Contract']} contract", {"Contract": "Two year"}))
    if row["tenure"] < AVERAGE_TENURE:
        options.append((
            f"Short tenure ({int(row['tenure'])} mo)",
            {
                "tenure": AVERAGE_TENURE,
                "TotalCharges": AVERAGE_TENURE * row["MonthlyCharges"],
            },
        ))
    if row["MonthlyCharges"] > AVERAGE_MONTHLY_CHARGES:
        options.append((
            f"High monthly charge (${row['MonthlyCharges']:.2f})",
            {
                "MonthlyCharges": AVERAGE_MONTHLY_CHARGES,
                "TotalCharges": row["tenure"] * AVERAGE_MONTHLY_CHARGES,
            },
        ))
    if row["InternetService"] == "Fiber optic":
        options.append(("Fiber optic service", {"InternetService": "DSL"}))
    if row["PaymentMethod"] in ("Electronic check", "Mailed check"):
        options.append((
            f"{row['PaymentMethod']} payment",
            {"PaymentMethod": "Credit card (automatic)"},
        ))
    if row["OnlineSecurity"] == "No":
        options.append(("No online security", {"OnlineSecurity": "Yes"}))
    if row["TechSupport"] == "No":
        options.append(("No tech support", {"TechSupport": "Yes"}))
    return options


def risk_level(probability: float) -> str:
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Medium"
    return "High"


def predict_churn_risk(customer_data: dict) -> dict:
    """Predicts churn probability and the drivers behind it for one customer.

    Each entry in ``risk_drivers`` has an ``impact``: how far the predicted
    probability would fall if that one attribute were at its lower-risk
    reference value. Drivers come from the model, so they can differ from intuition.

    Raises ValueError when an input is invalid.
    """
    preprocessor, model = load_artifacts()
    row = _normalise(customer_data)
    counterfactuals = _counterfactuals(row)

    # Score the customer and every counterfactual in one batch.
    frame = pd.DataFrame([row] + [{**row, **changes} for _, changes in counterfactuals])
    probabilities = model.predict_proba(preprocessor.transform(frame))[:, 1]
    churn_prob = float(probabilities[0])

    drivers = [
        {"factor": label, "impact": round(churn_prob - float(prob), 4)}
        for (label, _), prob in zip(counterfactuals, probabilities[1:])
    ]
    drivers = sorted(
        (d for d in drivers if d["impact"] >= 0.005),
        key=lambda d: d["impact"],
        reverse=True,
    )

    return {
        "churn_probability": round(churn_prob, 4),
        "risk_level": risk_level(churn_prob),
        "risk_drivers": drivers,
        "top_risk_factors": [d["factor"] for d in drivers[:3]]
        or ["No major high-risk indicators detected."],
    }
