import pandas as pd
from collections import defaultdict


# ============================================================
# CONVERT DATABASE DATA TO DATAFRAME
# ============================================================

def transactions_to_dataframe(transactions):
    """Convert SQLite transaction rows into a Pandas DataFrame."""

    if not transactions:
        return pd.DataFrame(
            columns=[
                "id",
                "transaction_type",
                "amount",
                "category",
                "description",
                "transaction_date",
                "created_at",
            ]
        )

    data = [dict(row) for row in transactions]

    df = pd.DataFrame(data)

    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"],
        errors="coerce",
    )

    df["amount"] = pd.to_numeric(
        df["amount"],
        errors="coerce",
    ).fillna(0)

    return df


# ============================================================
# BASIC FINANCIAL SUMMARY
# ============================================================

def calculate_summary(df):
    """Calculate total income, expenses, savings and savings rate."""

    if df.empty:
        return {
            "income": 0.0,
            "expenses": 0.0,
            "savings": 0.0,
            "savings_rate": 0.0,
        }

    income = df.loc[
        df["transaction_type"] == "income",
        "amount",
    ].sum()

    expenses = df.loc[
        df["transaction_type"] == "expense",
        "amount",
    ].sum()

    savings = income - expenses

    if income > 0:
        savings_rate = (savings / income) * 100
    else:
        savings_rate = 0.0

    return {
        "income": round(float(income), 2),
        "expenses": round(float(expenses), 2),
        "savings": round(float(savings), 2),
        "savings_rate": round(float(savings_rate), 2),
    }


# ============================================================
# CATEGORY ANALYSIS
# ============================================================

def category_expense_summary(df):
    """Calculate expenses grouped by category."""

    if df.empty:
        return pd.DataFrame(
            columns=["category", "amount"]
        )

    expenses = df[
        df["transaction_type"] == "expense"
    ].copy()

    if expenses.empty:
        return pd.DataFrame(
            columns=["category", "amount"]
        )

    result = (
        expenses
        .groupby("category", as_index=False)["amount"]
        .sum()
        .sort_values(
            "amount",
            ascending=False,
        )
    )

    return result


# ============================================================
# MONTHLY ANALYSIS
# ============================================================

def monthly_summary(df):
    """Calculate income and expenses for every month."""

    if df.empty:
        return pd.DataFrame(
            columns=[
                "month",
                "income",
                "expenses",
                "savings",
            ]
        )

    data = df.copy()

    data["month"] = (
        data["transaction_date"]
        .dt.to_period("M")
        .astype(str)
    )

    income = (
        data[data["transaction_type"] == "income"]
        .groupby("month")["amount"]
        .sum()
    )

    expenses = (
        data[data["transaction_type"] == "expense"]
        .groupby("month")["amount"]
        .sum()
    )

    result = pd.DataFrame(
        {
            "income": income,
            "expenses": expenses,
        }
    ).fillna(0)

    result["savings"] = (
        result["income"]
        - result["expenses"]
    )

    result = result.reset_index()

    return result


# ============================================================
# DAILY SPENDING
# ============================================================

def daily_expense_summary(df):
    """Calculate daily expenses."""

    if df.empty:
        return pd.DataFrame(
            columns=["date", "amount"]
        )

    expenses = df[
        df["transaction_type"] == "expense"
    ].copy()

    if expenses.empty:
        return pd.DataFrame(
            columns=["date", "amount"]
        )

    expenses["date"] = (
        expenses["transaction_date"]
        .dt.date
    )

    result = (
        expenses
        .groupby("date", as_index=False)["amount"]
        .sum()
    )

    return result


# ============================================================
# TOP SPENDING CATEGORIES
# ============================================================

def top_categories(df, limit=5):
    """Return the highest spending categories."""

    result = category_expense_summary(df)

    return result.head(limit)


# ============================================================
# MONTHLY CATEGORY SPENDING
# ============================================================

def monthly_category_summary(df):
    """Calculate spending by category and month."""

    if df.empty:
        return pd.DataFrame()

    expenses = df[
        df["transaction_type"] == "expense"
    ].copy()

    if expenses.empty:
        return pd.DataFrame()

    expenses["month"] = (
        expenses["transaction_date"]
        .dt.to_period("M")
        .astype(str)
    )

    result = (
        expenses
        .groupby(
            ["month", "category"],
            as_index=False,
        )["amount"]
        .sum()
    )

    return result


# ============================================================
# BUDGET ANALYSIS
# ============================================================

def budget_analysis(df, budgets):
    """
    Compare actual spending against category budgets.
    """

    category_spending = category_expense_summary(df)

    if category_spending.empty and not budgets:
        return pd.DataFrame(
            columns=[
                "category",
                "budget",
                "spent",
                "remaining",
                "usage_percent",
                "status",
            ]
        )

    budget_data = []

    for budget in budgets:

        category = budget["category"]
        budget_amount = float(
            budget["amount"]
        )

        matching = category_spending[
            category_spending["category"]
            == category
        ]

        if matching.empty:
            spent = 0.0
        else:
            spent = float(
                matching["amount"].iloc[0]
            )

        remaining = budget_amount - spent

        if budget_amount > 0:
            usage = (
                spent / budget_amount
            ) * 100
        else:
            usage = 0

        if usage >= 100:
            status = "Over Budget"
        elif usage >= 80:
            status = "Warning"
        else:
            status = "Healthy"

        budget_data.append(
            {
                "category": category,
                "budget": round(
                    budget_amount,
                    2,
                ),
                "spent": round(
                    spent,
                    2,
                ),
                "remaining": round(
                    remaining,
                    2,
                ),
                "usage_percent": round(
                    usage,
                    2,
                ),
                "status": status,
            }
        )

    return pd.DataFrame(budget_data)


# ============================================================
# SPENDING TRENDS
# ============================================================

def calculate_trend(df):
    """
    Determine whether spending is increasing,
    decreasing or stable.
    """

    monthly = monthly_summary(df)

    if len(monthly) < 2:
        return {
            "direction": "Not enough data",
            "percentage": 0.0,
        }

    previous = float(
        monthly.iloc[-2]["expenses"]
    )

    current = float(
        monthly.iloc[-1]["expenses"]
    )

    if previous == 0:
        return {
            "direction": "New spending",
            "percentage": 100.0,
        }

    change = (
        (current - previous)
        / previous
    ) * 100

    if change > 5:
        direction = "Increasing"
    elif change < -5:
        direction = "Decreasing"
    else:
        direction = "Stable"

    return {
        "direction": direction,
        "percentage": round(
            abs(change),
            2,
        ),
    }


# ============================================================
# FINANCIAL HEALTH SCORE
# ============================================================

def financial_health_score(summary):
    """
    Generate a simple financial health score.
    This is an educational indicator, not financial advice.
    """

    income = summary["income"]
    expenses = summary["expenses"]
    savings_rate = summary["savings_rate"]

    if income <= 0:
        return 0

    score = 0

    # Savings performance
    if savings_rate >= 30:
        score += 40
    elif savings_rate >= 20:
        score += 30
    elif savings_rate >= 10:
        score += 20
    elif savings_rate > 0:
        score += 10

    # Expense-to-income ratio
    expense_ratio = (
        expenses / income
    ) * 100

    if expense_ratio <= 50:
        score += 30
    elif expense_ratio <= 70:
        score += 20
    elif expense_ratio <= 90:
        score += 10

    # Positive balance
    if summary["savings"] > 0:
        score += 20

    # Basic activity
    score += 10

    return min(score, 100)


# ============================================================
# AI-STYLE FINANCIAL INSIGHTS
# ============================================================

def generate_insights(df):
    """Generate useful insights from spending patterns."""

    insights = []

    summary = calculate_summary(df)

    if df.empty:
        return [
            "Add some transactions to generate financial insights."
        ]

    # Savings insight
    if summary["savings"] < 0:
        insights.append(
            "⚠️ Your expenses are higher than your income."
        )
    elif summary["savings_rate"] < 10:
        insights.append(
            "💡 Your current savings rate is low. "
            "Consider reviewing non-essential spending."
        )
    elif summary["savings_rate"] >= 20:
        insights.append(
            "✅ Your savings rate is currently healthy."
        )

    # Category insight
    categories = category_expense_summary(df)

    if not categories.empty:

        highest = categories.iloc[0]

        insights.append(
            f"📊 Your highest spending category is "
            f"{highest['category']} "
            f"at ₹{highest['amount']:,.2f}."
        )

    # Trend insight
    trend = calculate_trend(df)

    if trend["direction"] == "Increasing":
        insights.append(
            f"📈 Your spending increased by "
            f"{trend['percentage']}% compared with the previous month."
        )

    elif trend["direction"] == "Decreasing":
        insights.append(
            f"📉 Your spending decreased by "
            f"{trend['percentage']}% compared with the previous month."
        )

    # Quantities
    expense_count = len(
        df[
            df["transaction_type"]
            == "expense"
        ]
    )

    if expense_count >= 20:
        insights.append(
            "🔎 You have enough transaction history "
            "for more advanced spending-pattern analysis."
        )

    return insights