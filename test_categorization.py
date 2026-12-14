
from categorization import predict_category

print("\nTesting AI Expense Categorization")
print("----------------------------------")

expenses = [
    "Chicken biryani",
    "Uber ride to college",
    "Bought new shoes",
    "Electricity bill payment",
    "Movie ticket",
    "Doctor appointment",
    "College tuition fees",
    "Monthly house rent",
    "Flight ticket to Hyderabad",
    "Internet bill"
]

for description in expenses:

    result = predict_category(description)

    print("\nExpense:", description)
    print("Predicted Category:", result["category"])
    print("Confidence:", str(result["confidence"]) + "%")
