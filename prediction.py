
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression

from expense_manager import fetch_expenses


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "expense_prediction_model.joblib"


# ==========================================
# PREPARE MONTHLY DATA
# ==========================================

def prepare_monthly_data():

    records = fetch_expenses()

    if records is None or len(records) == 0:
        raise ValueError("No expense records found.")

    df = pd.DataFrame(records)

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df["amount"] = pd.to_numeric(
        df["amount"], errors="coerce"
    )

    df = df.dropna(subset=["date", "amount"])

    if df.empty:
        raise ValueError("No valid expense records found.")

    df["month"] = df["date"].dt.to_period("M")

    monthly = (
        df.groupby("month")["amount"]
        .sum()
        .sort_index()
    )

    all_months = pd.period_range(
        start=monthly.index.min(),
        end=monthly.index.max(),
        freq="M"
    )

    monthly = monthly.reindex(
        all_months,
        fill_value=0
    )

    return monthly


# ==========================================
# PREDICTION
# ==========================================

def predict_next_month():

    monthly = prepare_monthly_data()

    next_month = (
        monthly.index[-1] + 1
    ).strftime("%B %Y")

    average = float(monthly.mean())

    previous = float(monthly.iloc[-1])

    # --------------------------------------
    # CASE 1: THREE OR MORE MONTHS
    # --------------------------------------

    if len(monthly) >= 3:

        X = np.arange(
            len(monthly)
        ).reshape(-1, 1)

        y = monthly.values

        model = LinearRegression()

        model.fit(X, y)

        next_index = np.array([[len(monthly)]])

        prediction = model.predict(next_index)[0]

        joblib.dump(model, MODEL_PATH)

        method = "Linear Regression"
        status = "Model trained with historical data"

    # --------------------------------------
    # CASE 2: LESS THAN THREE MONTHS
    # --------------------------------------

    else:

        # Preliminary estimate based on average
        prediction = average

        method = "Historical Average"
        status = "Preliminary estimate - limited history"

    prediction = max(0, float(prediction))

    change = prediction - previous

    if previous > 0:
        change_percentage = (
            change / previous
        ) * 100
    else:
        change_percentage = 0.0

    return {
        "month": next_month,
        "predicted_expense": round(prediction, 2),
        "average_expense": round(average, 2),
        "previous_expense": round(previous, 2),
        "change": round(change, 2),
        "change_percentage": round(change_percentage, 2),
        "monthly_history": monthly,
        "method": method,
        "status": status
    }


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":

    try:

        result = predict_next_month()

        print("\nAI EXPENSE PREDICTION")
        print("============================")

        print("Predicted Month:", result["month"])

        print(
            "Predicted Expenses: ₹",
            result["predicted_expense"]
        )

        print(
            "Average Expenses: ₹",
            result["average_expense"]
        )

        print(
            "Previous Month: ₹",
            result["previous_expense"]
        )

        print(
            "Expected Change: ₹",
            result["change"]
        )

        print(
            "Change Percentage:",
            result["change_percentage"],
            "%"
        )

        print("Prediction Method:", result["method"])
        print("Prediction Status:", result["status"])

        print("\nMonthly History:")
        print(result["monthly_history"])

    except ValueError as e:

        print("Prediction unavailable:", e)
