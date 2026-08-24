import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)


# ============================================================
# EXPENSE CATEGORY KEYWORDS
# ============================================================

CATEGORY_KEYWORDS = {
    "Food": [
        "food",
        "restaurant",
        "pizza",
        "burger",
        "coffee",
        "tea",
        "lunch",
        "dinner",
        "breakfast",
        "swiggy",
        "zomato",
        "dominos",
        "canteen",
        "grocery",
        "groceries",
    ],

    "Transport": [
        "uber",
        "ola",
        "rapido",
        "taxi",
        "cab",
        "bus",
        "train",
        "metro",
        "fuel",
        "petrol",
        "diesel",
        "transport",
        "parking",
        "bike",
        "car",
    ],

    "Shopping": [
        "shopping",
        "amazon",
        "flipkart",
        "clothes",
        "shoes",
        "shirt",
        "jeans",
        "electronics",
        "headphones",
        "watch",
    ],

    "Education": [
        "college",
        "university",
        "course",
        "book",
        "books",
        "exam",
        "education",
        "tuition",
        "udemy",
        "coursera",
        "fee",
        "fees",
    ],

    "Entertainment": [
        "movie",
        "cinema",
        "netflix",
        "spotify",
        "game",
        "gaming",
        "concert",
        "entertainment",
        "youtube",
    ],

    "Bills": [
        "electricity",
        "water",
        "internet",
        "wifi",
        "mobile",
        "phone",
        "recharge",
        "bill",
        "rent",
    ],

    "Health": [
        "hospital",
        "doctor",
        "medicine",
        "medical",
        "pharmacy",
        "health",
        "clinic",
        "dentist",
    ],

    "Travel": [
        "hotel",
        "flight",
        "airport",
        "trip",
        "travel",
        "booking",
        "vacation",
        "tour",
    ],
}


# ============================================================
# TEXT PREPROCESSING
# ============================================================

def clean_description(text):
    """
    Clean transaction description.
    """

    if not text:
        return ""

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


# ============================================================
# AUTOMATIC CATEGORY PREDICTION
# ============================================================

def predict_category(description):
    """
    Predict expense category using a keyword-based
    NLP classification system.

    Returns:
        category
        confidence
    """

    text = clean_description(description)

    if not text:
        return "Other", 0.0

    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():

        score = 0

        for keyword in keywords:

            if keyword in text:
                score += 1

        scores[category] = score

    if not scores:
        return "Other", 0.0

    best_category = max(
        scores,
        key=scores.get,
    )

    best_score = scores[best_category]

    if best_score == 0:
        return "Other", 0.0

    total_score = sum(
        scores.values()
    )

    confidence = (
        best_score / total_score
    ) * 100

    return (
        best_category,
        round(confidence, 2),
    )


# ============================================================
# BATCH CATEGORY PREDICTION
# ============================================================

def predict_categories(df):
    """
    Predict categories for multiple transactions.
    """

    if df.empty:
        return df.copy()

    result = df.copy()

    predictions = []

    confidences = []

    for description in result["description"]:

        category, confidence = (
            predict_category(description)
        )

        predictions.append(category)
        confidences.append(confidence)

    result["predicted_category"] = predictions

    result["prediction_confidence"] = (
        confidences
    )

    return result


# ============================================================
# TRAIN CUSTOM TEXT CLASSIFIER
# ============================================================

def train_category_model(df):
    """
    Train a TF-IDF + Logistic Regression classifier
    using manually categorized transaction history.

    Requires at least two categories.
    """

    from sklearn.linear_model import LogisticRegression

    if df.empty:
        return None

    required_columns = {
        "description",
        "category",
    }

    if not required_columns.issubset(
        df.columns
    ):
        return None

    training_data = df[
        [
            "description",
            "category",
        ]
    ].dropna()

    training_data = training_data[
        training_data["description"].astype(
            str
        ).str.strip() != ""
    ]

    if len(training_data) < 10:
        return None

    if training_data["category"].nunique() < 2:
        return None

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=2000,
        sublinear_tf=True,
    )

    X = vectorizer.fit_transform(
        training_data["description"]
        .astype(str)
    )

    y = training_data["category"]

    model = LogisticRegression(
        max_iter=1000,
    )

    model.fit(X, y)

    joblib.dump(
        vectorizer,
        MODEL_DIR / "category_vectorizer.pkl",
    )

    joblib.dump(
        model,
        MODEL_DIR / "category_model.pkl",
    )

    return model


# ============================================================
# ML CATEGORY PREDICTION
# ============================================================

def predict_category_ml(description):
    """
    Predict category using a trained ML model.

    Returns:
        category
        confidence
    """

    vectorizer_path = (
        MODEL_DIR
        / "category_vectorizer.pkl"
    )

    model_path = (
        MODEL_DIR
        / "category_model.pkl"
    )

    if not vectorizer_path.exists():
        return predict_category(description)

    if not model_path.exists():
        return predict_category(description)

    try:

        vectorizer = joblib.load(
            vectorizer_path
        )

        model = joblib.load(
            model_path
        )

        X = vectorizer.transform(
            [clean_description(description)]
        )

        prediction = model.predict(X)[0]

        if hasattr(
            model,
            "predict_proba",
        ):
            probabilities = (
                model.predict_proba(X)[0]
            )

            confidence = (
                np.max(probabilities)
                * 100
            )
        else:
            confidence = 0.0

        return (
            prediction,
            round(
                float(confidence),
                2,
            ),
        )

    except Exception:
        return predict_category(description)


# ============================================================
# ANOMALY DETECTION
# ============================================================

def detect_anomalies(df):
    """
    Detect unusually large expenses using Isolation Forest.
    """

    if df.empty:
        return df.copy()

    result = df.copy()

    expenses = result[
        result["transaction_type"]
        == "expense"
    ].copy()

    if len(expenses) < 8:
        result["anomaly"] = False
        result["anomaly_score"] = 0.0

        return result

    values = expenses[
        ["amount"]
    ].values

    model = IsolationForest(
        contamination="auto",
        random_state=42,
    )

    predictions = model.fit_predict(
        values
    )

    anomaly_scores = (
        model.decision_function(values)
    )

    expenses["anomaly"] = (
        predictions == -1
    )

    expenses["anomaly_score"] = (
        anomaly_scores
    )

    result["anomaly"] = False

    result["anomaly_score"] = 0.0

    result.loc[
        expenses.index,
        "anomaly",
    ] = expenses["anomaly"]

    result.loc[
        expenses.index,
        "anomaly_score",
    ] = expenses["anomaly_score"]

    return result


# ============================================================
# ANOMALY SUMMARY
# ============================================================

def get_anomaly_summary(df):
    """
    Return detected unusual transactions.
    """

    analyzed = detect_anomalies(df)

    if analyzed.empty:
        return analyzed

    return analyzed[
        analyzed["anomaly"] == True
    ].sort_values(
        "amount",
        ascending=False,
    )


# ============================================================
# MONTHLY EXPENSE FORECAST
# ============================================================

def forecast_next_month(df):
    """
    Forecast next month's total expense
    using linear regression.
    """

    if df.empty:
        return {
            "forecast": 0.0,
            "confidence": "Insufficient data",
        }

    expenses = df[
        df["transaction_type"]
        == "expense"
    ].copy()

    if expenses.empty:
        return {
            "forecast": 0.0,
            "confidence": "No expense data",
        }

    expenses["month"] = (
        pd.to_datetime(
            expenses["transaction_date"]
        )
        .dt.to_period("M")
        .astype(str)
    )

    monthly = (
        expenses
        .groupby("month")["amount"]
        .sum()
        .reset_index()
    )

    monthly = monthly.sort_values(
        "month"
    )

    if len(monthly) < 2:
        average = monthly["amount"].mean()

        return {
            "forecast": round(
                float(average),
                2,
            ),
            "confidence": "Low",
        }

    monthly["index"] = range(
        len(monthly)
    )

    X = monthly[
        ["index"]
    ]

    y = monthly["amount"]

    model = LinearRegression()

    model.fit(X, y)

    next_index = np.array(
        [[len(monthly)]]
    )

    prediction = model.predict(
        next_index
    )[0]

    prediction = max(
        0,
        float(prediction),
    )

    if len(monthly) >= 6:
        confidence = "High"
    elif len(monthly) >= 3:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "forecast": round(
            prediction,
            2,
        ),
        "confidence": confidence,
    }


# ============================================================
# CATEGORY FORECAST
# ============================================================

def forecast_by_category(df):
    """
    Estimate next month's spending
    for each category.
    """

    if df.empty:
        return pd.DataFrame(
            columns=[
                "category",
                "forecast",
            ]
        )

    expenses = df[
        df["transaction_type"]
        == "expense"
    ].copy()

    if expenses.empty:
        return pd.DataFrame(
            columns=[
                "category",
                "forecast",
            ]
        )

    expenses["month"] = (
        pd.to_datetime(
            expenses["transaction_date"]
        )
        .dt.to_period("M")
        .astype(str)
    )

    monthly = (
        expenses
        .groupby(
            ["month", "category"]
        )["amount"]
        .sum()
        .reset_index()
    )

    forecasts = []

    for category in monthly[
        "category"
    ].unique():

        category_data = monthly[
            monthly["category"]
            == category
        ].sort_values("month")

        values = (
            category_data[
                "amount"
            ]
            .values
        )

        if len(values) < 2:

            prediction = (
                float(values.mean())
            )

        else:

            X = np.arange(
                len(values)
            ).reshape(-1, 1)

            y = values

            model = LinearRegression()

            model.fit(X, y)

            prediction = model.predict(
                [[len(values)]]
            )[0]

        forecasts.append(
            {
                "category": category,
                "forecast": round(
                    max(
                        0,
                        float(
                            prediction
                        ),
                    ),
                    2,
                ),
            }
        )

    return pd.DataFrame(
        forecasts
    )


# ============================================================
# SPENDING PATTERN ANALYSIS
# ============================================================

def analyze_spending_patterns(df):
    """
    Identify frequent categories and
    average transaction size.
    """

    if df.empty:
        return {
            "average_expense": 0.0,
            "largest_expense": 0.0,
            "most_frequent_category": "None",
        }

    expenses = df[
        df["transaction_type"]
        == "expense"
    ].copy()

    if expenses.empty:
        return {
            "average_expense": 0.0,
            "largest_expense": 0.0,
            "most_frequent_category": "None",
        }

    average_expense = expenses[
        "amount"
    ].mean()

    largest_expense = expenses[
        "amount"
    ].max()

    category_counts = Counter(
        expenses["category"]
    )

    most_frequent = (
        category_counts.most_common(1)[0][0]
        if category_counts
        else "None"
    )

    return {
        "average_expense": round(
            float(average_expense),
            2,
        ),
        "largest_expense": round(
            float(largest_expense),
            2,
        ),
        "most_frequent_category": (
            most_frequent
        ),
    }


# ============================================================
# AI RECOMMENDATIONS
# ============================================================

def generate_ai_recommendations(df):
    """
    Generate recommendations based on
    spending behavior.
    """

    recommendations = []

    if df.empty:
        return [
            "Add transactions to generate AI recommendations."
        ]

    expenses = df[
        df["transaction_type"]
        == "expense"
    ]

    income = df[
        df["transaction_type"]
        == "income"
    ]["amount"].sum()

    expense_total = expenses[
        "amount"
    ].sum()

    # --------------------------------------------------------
    # Income vs Expense
    # --------------------------------------------------------

    if income > 0:

        expense_ratio = (
            expense_total / income
        ) * 100

        if expense_ratio > 90:

            recommendations.append(
                "🚨 Your expenses are very close "
                "to your income. Review non-essential spending."
            )

        elif expense_ratio > 70:

            recommendations.append(
                "⚠️ Your expense-to-income ratio "
                "is relatively high."
            )

        else:

            recommendations.append(
                "✅ Your expenses are currently "
                "within a manageable range based on recorded income."
            )

    # --------------------------------------------------------
    # Category analysis
    # --------------------------------------------------------

    if not expenses.empty:

        category_totals = (
            expenses
            .groupby("category")["amount"]
            .sum()
            .sort_values(
                ascending=False
            )
        )

        if not category_totals.empty:

            top_category = (
                category_totals.index[0]
            )

            top_amount = (
                category_totals.iloc[0]
            )

            recommendations.append(
                f"📊 {top_category} is your "
                f"largest spending category "
                f"at ₹{top_amount:,.2f}."
            )

    # --------------------------------------------------------
    # Large transactions
    # --------------------------------------------------------

    if not expenses.empty:

        average = expenses[
            "amount"
        ].mean()

        large_transactions = expenses[
            expenses["amount"]
            > average * 3
        ]

        if not large_transactions.empty:

            recommendations.append(
                f"🔎 {len(large_transactions)} "
                "transaction(s) are significantly "
                "larger than your average expense."
            )

    # --------------------------------------------------------
    # Frequency
    # --------------------------------------------------------

    if len(expenses) >= 30:

        recommendations.append(
            "🤖 You now have enough transaction "
            "history for more reliable ML-based pattern analysis."
        )

    return recommendations
