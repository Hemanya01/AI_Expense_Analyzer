
import os
import psycopg2
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def get_connection():
    """Create and return a PostgreSQL connection."""
    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD")
    )


def initialize_database():
    """Create the expenses table if it does not exist."""
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id SERIAL PRIMARY KEY,
                amount NUMERIC(12, 2) NOT NULL,
                category VARCHAR(100) NOT NULL,
                description TEXT,
                date DATE NOT NULL,
                payment_method VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        connection.commit()
        cursor.close()

    finally:
        connection.close()


def add_expense(amount, category, description, date, payment_method):
    """Add a new expense."""
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO expenses
            (amount, category, description, date, payment_method)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id;
        """, (amount, category, description, date, payment_method))

        expense_id = cursor.fetchone()[0]
        connection.commit()

        return expense_id

    finally:
        connection.close()


def get_all_expenses():
    """Fetch all expenses."""
    connection = get_connection()

    try:
        query = """
            SELECT id, amount, category, description,
                   date, payment_method, created_at
            FROM expenses
            ORDER BY date DESC, id DESC;
        """

        return pd.read_sql_query(query, connection)

    finally:
        connection.close()


def get_expenses_by_category(category):
    """Fetch expenses belonging to a category."""
    connection = get_connection()

    try:
        query = """
            SELECT id, amount, category, description,
                   date, payment_method, created_at
            FROM expenses
            WHERE category = %s
            ORDER BY date DESC;
        """

        return pd.read_sql_query(
            query, connection, params=(category,)
        )

    finally:
        connection.close()


def update_expense(
    expense_id, amount, category, description, date, payment_method
):
    """Update an existing expense."""
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            UPDATE expenses
            SET amount = %s,
                category = %s,
                description = %s,
                date = %s,
                payment_method = %s
            WHERE id = %s;
        """, (
            amount, category, description,
            date, payment_method, expense_id
        ))

        updated = cursor.rowcount > 0
        connection.commit()

        return updated

    finally:
        connection.close()


def delete_expense(expense_id):
    """Delete an expense using its ID."""
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            "DELETE FROM expenses WHERE id = %s;",
            (expense_id,)
        )

        deleted = cursor.rowcount > 0
        connection.commit()

        return deleted

    finally:
        connection.close()


def get_expenses_by_date(start_date, end_date):
    """Fetch expenses within a date range."""
    connection = get_connection()

    try:
        query = """
            SELECT id, amount, category, description,
                   date, payment_method, created_at
            FROM expenses
            WHERE date BETWEEN %s AND %s
            ORDER BY date DESC;
        """

        return pd.read_sql_query(
            query,
            connection,
            params=(start_date, end_date)
        )

    finally:
        connection.close()


def get_total_expenses():
    """Calculate the total amount of all expenses."""
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT COALESCE(SUM(amount), 0)
            FROM expenses;
        """)

        total = cursor.fetchone()[0]
        return float(total)

    finally:
        connection.close()


# Initialize the PostgreSQL table
initialize_database()
