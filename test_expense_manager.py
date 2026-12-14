
from expense_manager import (
    create_expense,
    fetch_expenses,
    edit_expense,
    remove_expense
)

print("\nTesting PostgreSQL Expense Manager")
print("=" * 40)

# 1. Add a test expense
result = create_expense(
    amount=250,
    category="Food",
    description="PostgreSQL test expense",
    date="2026-12-13",
    payment_method="UPI"
)

print("\nAdd Expense:", result)

# 2. View expenses
expenses = fetch_expenses()
print("\nExpenses:")
print(expenses)

# Get the newly added test expense ID
test_expenses = expenses[
    expenses["description"] == "PostgreSQL test expense"
]

if not test_expenses.empty:
    expense_id = int(test_expenses.iloc[0]["id"])

    # 3. Update expense
    update_result = edit_expense(
        expense_id,
        amount=300,
        category="Food",
        description="Updated PostgreSQL test expense",
        date="2026-12-13",
        payment_method="UPI"
    )

    print("\nUpdate Expense:", update_result)

    # 4. Delete test expense
    delete_result = remove_expense(expense_id)

    print("\nDelete Expense:", delete_result)

print("\nExpense Manager Testing Completed!")
