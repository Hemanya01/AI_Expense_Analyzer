
from datetime import datetime
from database import (
    add_expense as db_add_expense,
    get_all_expenses as db_get_all_expenses,
    update_expense as db_update_expense,
    delete_expense as db_delete_expense,
    get_expenses_by_category as db_get_by_category,
    get_expenses_by_date as db_get_by_date
)

# Available expense categories
CATEGORIES = [
    "Food",
    "Transport",
    "Shopping",
    "Entertainment",
    "Healthcare",
    "Education",
    "Bills",
    "Rent",
    "Travel",
    "Other"
]

# Available payment methods
PAYMENT_METHODS = [
    "Cash",
    "UPI",
    "Debit Card",
    "Credit Card",
    "Net Banking",
    "Other"
]


# Validate expense details
def validate_expense(
    amount, category, description, date, payment_method
):
    try:
        amount = float(amount)
    except (ValueError, TypeError):
        raise ValueError("Enter a valid expense amount.")

    if amount <= 0:
        raise ValueError("Amount must be greater than zero.")

    if category not in CATEGORIES:
        raise ValueError("Please select a valid category.")

    if not isinstance(description, str) or not description.strip():
        raise ValueError("Description cannot be empty.")

    try:
        datetime.strptime(date, "%Y-%m-%d")
    except (ValueError, TypeError):
        raise ValueError("Date must be in YYYY-MM-DD format.")

    if payment_method not in PAYMENT_METHODS:
        raise ValueError("Please select a valid payment method.")

    return amount


# Add a new expense
def create_expense(
    amount, category, description, date, payment_method
):
    amount = validate_expense(
        amount, category, description, date, payment_method
    )

    return db_add_expense(
        amount, category, description.strip(),
        date, payment_method
    )


# Get all expenses
def fetch_expenses():
    return db_get_all_expenses()


# Update an expense
def edit_expense(
    expense_id, amount, category, description, date, payment_method
):
    amount = validate_expense(
        amount, category, description, date, payment_method
    )

    return db_update_expense(
        expense_id, amount, category,
        description.strip(), date, payment_method
    )


# Delete an expense
def remove_expense(expense_id):
    return db_delete_expense(expense_id)


# Search by category
def search_by_category(category):
    if category not in CATEGORIES:
        raise ValueError("Invalid category.")

    return db_get_by_category(category)


# Search by date range
def search_by_date_range(start_date, end_date):
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
    except (ValueError, TypeError):
        raise ValueError("Dates must use YYYY-MM-DD format.")

    if start > end:
        raise ValueError("Start date cannot be after end date.")

    return db_get_by_date(start_date, end_date)
