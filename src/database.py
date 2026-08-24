import sqlite3
from pathlib import Path
from datetime import datetime


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = DATA_DIR / "expenses.db"

DATA_DIR.mkdir(exist_ok=True)


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():
    """Create and return a database connection."""
    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# ============================================================
# INITIALIZE DATABASE
# ============================================================

def initialize_database():
    """Create required database tables."""

    connection = get_connection()

    cursor = connection.cursor()

    # Transactions table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_type TEXT NOT NULL,
            amount REAL NOT NULL,
            category TEXT NOT NULL,
            description TEXT,
            transaction_date TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    # Budgets table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS budgets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            amount REAL NOT NULL,
            month TEXT NOT NULL,
            UNIQUE(category, month)
        )
        """
    )

    connection.commit()
    connection.close()


# ============================================================
# ADD TRANSACTION
# ============================================================

def add_transaction(
    transaction_type,
    amount,
    category,
    description,
    transaction_date,
):
    """Add a new income or expense."""

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO transactions (
            transaction_type,
            amount,
            category,
            description,
            transaction_date,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            transaction_type,
            amount,
            category,
            description,
            transaction_date,
            datetime.now().isoformat(),
        ),
    )

    connection.commit()
    connection.close()


# ============================================================
# GET ALL TRANSACTIONS
# ============================================================

def get_transactions():
    """Return all transactions."""

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT *
        FROM transactions
        ORDER BY transaction_date DESC, id DESC
        """
    )

    transactions = cursor.fetchall()

    connection.close()

    return transactions


# ============================================================
# DELETE TRANSACTION
# ============================================================

def delete_transaction(transaction_id):
    """Delete a transaction using its ID."""

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        DELETE FROM transactions
        WHERE id = ?
        """,
        (transaction_id,),
    )

    connection.commit()
    connection.close()


# ============================================================
# UPDATE TRANSACTION
# ============================================================

def update_transaction(
    transaction_id,
    transaction_type,
    amount,
    category,
    description,
    transaction_date,
):
    """Update an existing transaction."""

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        UPDATE transactions
        SET
            transaction_type = ?,
            amount = ?,
            category = ?,
            description = ?,
            transaction_date = ?
        WHERE id = ?
        """,
        (
            transaction_type,
            amount,
            category,
            description,
            transaction_date,
            transaction_id,
        ),
    )

    connection.commit()
    connection.close()


# ============================================================
# SET BUDGET
# ============================================================

def set_budget(category, amount, month):
    """Create or update a monthly category budget."""

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO budgets (
            category,
            amount,
            month
        )
        VALUES (?, ?, ?)

        ON CONFLICT(category, month)
        DO UPDATE SET amount = excluded.amount
        """,
        (
            category,
            amount,
            month,
        ),
    )

    connection.commit()
    connection.close()


# ============================================================
# GET BUDGETS
# ============================================================

def get_budgets(month):
    """Return budgets for a specific month."""

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT *
        FROM budgets
        WHERE month = ?
        ORDER BY category
        """,
        (month,),
    )

    budgets = cursor.fetchall()

    connection.close()

    return budgets


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

initialize_database()