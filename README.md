# 💰 Smart AI Expense Tracker

An intelligent personal finance management application built with Python, Streamlit, SQLite, Pandas, and Machine Learning.

The application helps users track income and expenses, manage budgets, analyze spending patterns, detect unusual transactions, forecast future expenses, and generate financial reports.

---

## 🚀 Features

### 📊 Financial Dashboard
- Total income
- Total expenses
- Savings
- Savings rate
- Financial health score
- Spending by category
- Monthly spending trends

### 💳 Transaction Management
- Add income and expenses
- Categorize transactions
- Search transactions
- Filter by type and category
- Delete transactions
- Persistent SQLite database

### 🎯 Budget Management
- Create monthly category budgets
- Track budget usage
- Remaining budget calculation
- Budget warning indicators

### 🤖 AI & Machine Learning

- Automatic expense categorization
- TF-IDF based text classification
- Logistic Regression category model
- Isolation Forest anomaly detection
- Monthly expense forecasting
- Category-level forecasting
- Spending pattern analysis
- AI-generated financial recommendations

### 📄 Reports
- CSV export
- PDF financial reports
- Category analysis
- Transaction history
- AI-generated insights

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application |
| SQLite | Database |
| Pandas | Data analysis |
| NumPy | Numerical computing |
| Scikit-learn | Machine Learning |
| Joblib | ML model persistence |
| ReportLab | PDF generation |

---

## 📁 Project Structure

```text
AI-Expense-Tracker/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── database.py
│   ├── analytics.py
│   ├── ml_engine.py
│   └── reports.py
│
├── data/
├── models/
├── reports/
├── screenshots/
└── tests/