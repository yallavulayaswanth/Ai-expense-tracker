import streamlit as st
import pandas as pd
from datetime import date

from src.database import (
    initialize_database,
    add_transaction,
    get_transactions,
    delete_transaction,
    update_transaction,
    set_budget,
    get_budgets,
)

from src.analytics import (
    transactions_to_dataframe,
    calculate_summary,
    category_expense_summary,
    monthly_summary,
    budget_analysis,
    financial_health_score,
    generate_insights,
)

from src.ml_engine import (
    predict_category_ml,
    train_category_model,
    detect_anomalies,
    get_anomaly_summary,
    forecast_next_month,
    forecast_by_category,
    analyze_spending_patterns,
    generate_ai_recommendations,
)

from src.reports import (
    export_csv,
    generate_pdf_report,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Smart AI Expense Tracker",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# INITIALIZE DATABASE
# ============================================================

initialize_database()


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 0;
    }

    .subtitle {
        font-size: 17px;
        opacity: 0.75;
        margin-bottom: 25px;
    }

    .metric-card {
        padding: 18px;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 10px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 700;
        margin-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD DATA
# ============================================================

transactions = get_transactions()

df = transactions_to_dataframe(
    transactions
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("💰 AI Expense Tracker")

st.sidebar.markdown(
    "### Navigation"
)

page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard",
        "Transactions",
        "Add Transaction",
        "Budget",
        "AI Insights",
        "Reports",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Smart personal finance analytics powered by Python, "
    "SQLite, Pandas and Machine Learning."
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">'
        '💰 Smart AI Expense Tracker'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">'
        'Your intelligent personal finance dashboard'
        '</div>',
        unsafe_allow_html=True,
    )

    summary = calculate_summary(df)

    health_score = financial_health_score(
        summary
    )

    # --------------------------------------------------------
    # TOP METRICS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "💰 Total Income",
            f"₹{summary['income']:,.2f}",
        )

    with col2:

        st.metric(
            "💸 Total Expenses",
            f"₹{summary['expenses']:,.2f}",
        )

    with col3:

        st.metric(
            "💵 Savings",
            f"₹{summary['savings']:,.2f}",
        )

    with col4:

        st.metric(
            "📊 Savings Rate",
            f"{summary['savings_rate']:.1f}%",
        )

    st.divider()

    # --------------------------------------------------------
    # FINANCIAL HEALTH
    # --------------------------------------------------------

    st.subheader("❤️ Financial Health")

    health_col1, health_col2 = st.columns(
        [1, 2]
    )

    with health_col1:

        st.metric(
            "Health Score",
            f"{health_score}/100",
        )

    with health_col2:

        st.progress(
            health_score / 100
        )

        if health_score >= 80:

            st.success(
                "Excellent financial performance."
            )

        elif health_score >= 60:

            st.info(
                "Your financial position looks reasonable."
            )

        elif health_score >= 40:

            st.warning(
                "Consider reviewing your spending."
            )

        else:

            st.error(
                "Your spending requires attention."
            )

    st.divider()

    # --------------------------------------------------------
    # CHARTS
    # --------------------------------------------------------

    left, right = st.columns(2)

    with left:

        st.subheader(
            "📂 Spending by Category"
        )

        category_data = (
            category_expense_summary(df)
        )

        if not category_data.empty:

            chart_data = (
                category_data
                .set_index("category")
            )

            st.bar_chart(
                chart_data["amount"]
            )

        else:

            st.info(
                "Add expenses to see category analysis."
            )

    with right:

        st.subheader(
            "📈 Monthly Spending"
        )

        monthly_data = monthly_summary(
            df
        )

        if not monthly_data.empty:

            st.line_chart(
                monthly_data.set_index(
                    "month"
                )[["income", "expenses"]]
            )

        else:

            st.info(
                "Add transactions to see monthly trends."
            )

    # --------------------------------------------------------
    # INSIGHTS
    # --------------------------------------------------------

    st.subheader(
        "💡 Financial Insights"
    )

    insights = generate_insights(
        df
    )

    for insight in insights:

        st.info(insight)


# ============================================================
# ADD TRANSACTION
# ============================================================

elif page == "Add Transaction":

    st.title(
        "➕ Add Transaction"
    )

    transaction_type = st.selectbox(
        "Transaction Type",
        [
            "expense",
            "income",
        ],
    )

    amount = st.number_input(
        "Amount (₹)",
        min_value=0.01,
        value=100.0,
        step=10.0,
    )

    description = st.text_input(
        "Description",
        placeholder="Example: Uber ride to college",
    )

    # --------------------------------------------------------
    # AI CATEGORY PREDICTION
    # --------------------------------------------------------

    if description:

        predicted_category, confidence = (
            predict_category_ml(
                description
            )
        )

        st.info(
            f"🤖 AI suggestion: "
            f"**{predicted_category}** "
            f"({confidence:.1f}% confidence)"
        )

    categories = [
        "Food",
        "Transport",
        "Shopping",
        "Education",
        "Entertainment",
        "Bills",
        "Health",
        "Travel",
        "Other",
    ]

    category = st.selectbox(
        "Category",
        categories,
    )

    transaction_date = st.date_input(
        "Date",
        value=date.today(),
    )

    if st.button(
        "💾 Save Transaction",
        type="primary",
        use_container_width=True,
    ):

        if not description.strip():

            st.error(
                "Please enter a description."
            )

        elif amount <= 0:

            st.error(
                "Amount must be greater than zero."
            )

        else:

            add_transaction(
                transaction_type,
                float(amount),
                category,
                description,
                transaction_date.isoformat(),
            )

            st.success(
                "✅ Transaction added successfully!"
            )

            st.rerun()


# ============================================================
# TRANSACTIONS
# ============================================================

elif page == "Transactions":

    st.title(
        "🧾 Transactions"
    )

    if df.empty:

        st.info(
            "No transactions available yet."
        )

    else:

        # ----------------------------------------------------
        # FILTERS
        # ----------------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            type_filter = st.selectbox(
                "Type",
                [
                    "All",
                    "income",
                    "expense",
                ],
            )

        with col2:

            category_filter = st.selectbox(
                "Category",
                [
                    "All"
                ]
                + sorted(
                    df["category"]
                    .dropna()
                    .unique()
                    .tolist()
                ),
            )

        with col3:

            search = st.text_input(
                "Search",
                placeholder="Search description...",
            )

        filtered = df.copy()

        if type_filter != "All":

            filtered = filtered[
                filtered["transaction_type"]
                == type_filter
            ]

        if category_filter != "All":

            filtered = filtered[
                filtered["category"]
                == category_filter
            ]

        if search:

            filtered = filtered[
                filtered["description"]
                .str.contains(
                    search,
                    case=False,
                    na=False,
                )
            ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True,
        )

        st.subheader(
            "🗑️ Delete Transaction"
        )

        transaction_ids = (
            filtered["id"]
            .tolist()
        )

        if transaction_ids:

            selected_id = st.selectbox(
                "Select transaction ID",
                transaction_ids,
            )

            if st.button(
                "Delete Selected Transaction",
                type="secondary",
            ):

                delete_transaction(
                    int(selected_id)
                )

                st.success(
                    "Transaction deleted."
                )

                st.rerun()


# ============================================================
# BUDGET
# ============================================================

elif page == "Budget":

    st.title(
        "🎯 Budget Management"
    )

    categories = [
        "Food",
        "Transport",
        "Shopping",
        "Education",
        "Entertainment",
        "Bills",
        "Health",
        "Travel",
        "Other",
    ]

    col1, col2 = st.columns(2)

    with col1:

        budget_category = st.selectbox(
            "Category",
            categories,
        )

    with col2:

        budget_amount = st.number_input(
            "Monthly Budget (₹)",
            min_value=0.0,
            value=5000.0,
            step=500.0,
        )

    selected_month = st.date_input(
        "Select Month",
        value=date.today(),
    )

    month_string = (
        selected_month.strftime(
            "%Y-%m"
        )
    )

    if st.button(
        "🎯 Save Budget",
        type="primary",
    ):

        set_budget(
            budget_category,
            float(budget_amount),
            month_string,
        )

        st.success(
            "Budget saved successfully."
        )

        st.rerun()

    st.divider()

    st.subheader(
        f"Budget Status — {month_string}"
    )

    budgets = get_budgets(
        month_string
    )

    budget_df = budget_analysis(
        df,
        budgets,
    )

    if budget_df.empty:

        st.info(
            "No budgets configured for this month."
        )

    else:

        st.dataframe(
            budget_df,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# AI INSIGHTS
# ============================================================

elif page == "AI Insights":

    st.title(
        "🤖 AI Financial Intelligence"
    )

    if df.empty:

        st.info(
            "Add more transactions to activate AI analysis."
        )

    else:

        # ----------------------------------------------------
        # AI RECOMMENDATIONS
        # ----------------------------------------------------

        st.subheader(
            "💡 AI Recommendations"
        )

        recommendations = (
            generate_ai_recommendations(
                df
            )
        )

        for recommendation in (
            recommendations
        ):

            st.info(
                recommendation
            )

        st.divider()

        # ----------------------------------------------------
        # FORECAST
        # ----------------------------------------------------

        st.subheader(
            "🔮 Next-Month Expense Forecast"
        )

        forecast = forecast_next_month(
            df
        )

        forecast_col1, forecast_col2 = (
            st.columns(2)
        )

        with forecast_col1:

            st.metric(
                "Predicted Expenses",
                f"₹{forecast['forecast']:,.2f}",
            )

        with forecast_col2:

            st.metric(
                "Model Confidence",
                forecast["confidence"],
            )

        st.divider()

        # ----------------------------------------------------
        # CATEGORY FORECAST
        # ----------------------------------------------------

        st.subheader(
            "📊 Category Forecast"
        )

        category_forecast = (
            forecast_by_category(df)
        )

        if not category_forecast.empty:

            st.dataframe(
                category_forecast,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "Not enough data for category forecasting."
            )

        st.divider()

        # ----------------------------------------------------
        # ANOMALY DETECTION
        # ----------------------------------------------------

        st.subheader(
            "🚨 Unusual Spending Detection"
        )

        anomalies = get_anomaly_summary(
            df
        )

        if anomalies.empty:

            st.success(
                "No unusual transactions detected."
            )

        else:

            st.warning(
                f"{len(anomalies)} unusual "
                "transaction(s) detected."
            )

            st.dataframe(
                anomalies[
                    [
                        "id",
                        "amount",
                        "category",
                        "description",
                        "transaction_date",
                        "anomaly_score",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.divider()

        # ----------------------------------------------------
        # SPENDING PATTERNS
        # ----------------------------------------------------

        st.subheader(
            "🧠 Spending Pattern Analysis"
        )

        patterns = (
            analyze_spending_patterns(
                df
            )
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Average Expense",
                f"₹{patterns['average_expense']:,.2f}",
            )

        with col2:

            st.metric(
                "Largest Expense",
                f"₹{patterns['largest_expense']:,.2f}",
            )

        with col3:

            st.metric(
                "Most Frequent Category",
                patterns[
                    "most_frequent_category"
                ],
            )

        st.divider()

        # ----------------------------------------------------
        # TRAIN MODEL
        # ----------------------------------------------------

        st.subheader(
            "🧠 Train Personal Category Model"
        )

        st.write(
            "The model learns from your existing "
            "transaction descriptions and categories."
        )

        if st.button(
            "🚀 Train AI Model"
        ):

            model = train_category_model(
                df
            )

            if model is None:

                st.warning(
                    "Add at least 10 categorized "
                    "transactions across at least "
                    "2 categories before training."
                )

            else:

                st.success(
                    "✅ Personal ML category model trained successfully!"
                )


# ============================================================
# REPORTS
# ============================================================

elif page == "Reports":

    st.title(
        "📄 Reports & Export"
    )

    if df.empty:

        st.info(
            "Add transactions before generating reports."
        )

    else:

        summary = calculate_summary(
            df
        )

        insights = generate_insights(
            df
        )

        st.subheader(
            "📥 Download Data"
        )

        csv_file = export_csv(
            df
        )

        with open(
            csv_file,
            "rb",
        ) as file:

            st.download_button(
                "📊 Download CSV",
                data=file,
                file_name=csv_file.name,
                mime="text/csv",
                use_container_width=True,
            )

        st.subheader(
            "📄 Generate PDF Report"
        )

        if st.button(
            "Generate PDF Report",
            type="primary",
            use_container_width=True,
        ):

            pdf_file = generate_pdf_report(
                df,
                summary,
                insights,
            )

            with open(
                pdf_file,
                "rb",
            ) as file:

                st.download_button(
                    "⬇️ Download PDF Report",
                    data=file,
                    file_name=pdf_file.name,
                    mime="application/pdf",
                    use_container_width=True,
                )

            st.success(
                "PDF report generated successfully."
            )


# ============================================================
# FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "AI Expense Tracker • Portfolio Project"
)