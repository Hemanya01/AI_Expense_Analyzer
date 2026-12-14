
from database import (
    add_expense,
    get_all_expenses,
    get_total_expenses,
    get_expenses_by_category
)

# Add sample expenses
expense_id = add_expense(
    150,
    "Food",
    "Lunch",
    "2026-12-13",
    "UPI"
)

print("Expense added successfully!")
print("Expense ID:", expense_id)

# Display all expenses
print("\nAll Expenses:")
for expense in get_all_expenses():
    print(expense)

# Display food expenses
print("\nFood Expenses:")
for expense in get_expenses_by_category("Food"):
    print(expense)

# Display total expenses
print("\nTotal Expenses: ₹", get_total_expenses())
