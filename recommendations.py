
from expense_manager import fetch_expenses


def generate_recommendations():

    records = fetch_expenses()

    # Check whether the database contains expenses
    if records.empty:
        return {
            "message": "No expense records found. Add expenses to receive saving recommendations.",
            "recommendations": [],
            "potential_savings": 0,
            "total_spending": 0
        }

    # Calculate total spending
    total_spending = float(records["amount"].sum())

    # Calculate category-wise spending
    category_summary = (
        records.groupby("category")["amount"]
        .sum()
        .sort_values(ascending=False)
    )

    recommendations = []
    potential_savings = 0

    # Generate recommendations for high-spending categories
    for category, amount in category_summary.items():

        amount = float(amount)
        percentage = (amount / total_spending) * 100

        if percentage >= 30:
            saving = amount * 0.10
            potential_savings += saving

            recommendations.append({
                "category": category,
                "message": (
                    f"You spend {percentage:.1f}% of your money "
                    f"on {category}. Try reducing this expense by 10%."
                ),
                "potential_savings": round(saving, 2)
            })

    if not recommendations:
        message = "Your spending is distributed across categories. Keep tracking your expenses!"
    else:
        message = "Here are some suggestions to improve your savings."

    return {
        "message": message,
        "recommendations": recommendations,
        "potential_savings": round(potential_savings, 2),
        "total_spending": round(total_spending, 2)
    }


def generate_saving_recommendations():
    return generate_recommendations()
