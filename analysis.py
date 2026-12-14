
import pandas as pd
from expense_manager import fetch_expenses


def analyze_expenses():
    expenses = fetch_expenses()

    if not expenses:
        return {
            "total_expenses": 0,
            "category_summary": pd.DataFrame(),
            "monthly_summary": pd.DataFrame(),
            "average_expense": 0
        }

    df = pd.DataFrame(expenses)

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["amount", "date"])

    total = df["amount"].sum()
    average = df["amount"].mean()

    category_summary = (
        df.groupby("category")["amount"]
        .sum()
        .reset_index()
        .sort_values("amount", ascending=False)
    )

    monthly_summary = (
        df.groupby(df["date"].dt.to_period("M"))["amount"]
        .sum()
        .reset_index()
    )

    monthly_summary["date"] = monthly_summary["date"].astype(str)

    return {
        "total_expenses": round(total, 2),
        "category_summary": category_summary,
        "monthly_summary": monthly_summary,
        "average_expense": round(average, 2)
    }
