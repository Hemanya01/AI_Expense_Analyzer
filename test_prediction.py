
from prediction import predict_next_month

print("\nTesting AI Expense Prediction")
print("==============================")

try:

    result = predict_next_month()

    print("\nPredicted Month:")
    print(result["month"])

    print("\nPredicted Expenses:")
    print("₹", result["predicted_expense"])

    print("\nAverage Monthly Expenses:")
    print("₹", result["average_expense"])

    print("\nPrevious Month Expenses:")
    print("₹", result["previous_expense"])

    print("\nExpected Change:")
    print("₹", result["change"])

    print("\nExpected Change Percentage:")
    print(result["change_percentage"], "%")

    print("\nMonthly Expense History:")
    print(result["monthly_history"])

except ValueError as e:

    print("\nPrediction Message:")
    print(e)
