from pathlib import Path
from datetime import datetime

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)


# ============================================================
# CSV REPORT
# ============================================================

def export_csv(df):
    """
    Export transactions to a CSV file.
    """

    filename = (
        REPORT_DIR
        / f"expense_transactions_"
        f"{datetime.now():%Y%m%d_%H%M%S}.csv"
    )

    export_df = df.copy()

    if not export_df.empty:
        export_df["transaction_date"] = (
            export_df["transaction_date"]
            .astype(str)
        )

    export_df.to_csv(
        filename,
        index=False,
    )

    return filename


# ============================================================
# PDF REPORT
# ============================================================

def generate_pdf_report(
    df,
    summary,
    insights=None,
):
    """
    Generate a professional PDF financial report.
    """

    filename = (
        REPORT_DIR
        / f"financial_report_"
        f"{datetime.now():%Y%m%d_%H%M%S}.pdf"
    )

    document = SimpleDocTemplate(
        str(filename),
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=22,
        spaceAfter=20,
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        fontSize=14,
        spaceBefore=12,
        spaceAfter=8,
    )

    normal_style = ParagraphStyle(
        "CustomNormal",
        parent=styles["BodyText"],
        fontSize=10,
        leading=15,
    )

    story = []

    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Smart AI Expense Tracker",
            title_style,
        )
    )

    story.append(
        Paragraph(
            "Personal Financial Analysis Report",
            normal_style,
        )
    )

    story.append(
        Paragraph(
            f"Generated: "
            f"{datetime.now():%d %B %Y, %I:%M %p}",
            normal_style,
        )
    )

    story.append(
        Spacer(1, 20)
    )

    # --------------------------------------------------------
    # FINANCIAL SUMMARY
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Financial Summary",
            heading_style,
        )
    )

    summary_data = [
        ["Metric", "Amount"],
        [
            "Total Income",
            f"₹{summary['income']:,.2f}",
        ],
        [
            "Total Expenses",
            f"₹{summary['expenses']:,.2f}",
        ],
        [
            "Savings",
            f"₹{summary['savings']:,.2f}",
        ],
        [
            "Savings Rate",
            f"{summary['savings_rate']:.2f}%",
        ],
    ]

    summary_table = Table(
        summary_data,
        colWidths=[250, 180],
    )

    summary_table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor(
                        "#1f2937"
                    ),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white,
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold",
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey,
                ),
                (
                    "ALIGN",
                    (1, 1),
                    (1, -1),
                    "RIGHT",
                ),
                (
                    "FONTNAME",
                    (0, 1),
                    (-1, -1),
                    "Helvetica",
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor(
                            "#f3f4f6"
                        ),
                    ],
                ),
            ]
        )
    )

    story.append(summary_table)

    story.append(
        Spacer(1, 20)
    )

    # --------------------------------------------------------
    # CATEGORY ANALYSIS
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Category Analysis",
            heading_style,
        )
    )

    if not df.empty:

        expenses = df[
            df["transaction_type"]
            == "expense"
        ].copy()

        if not expenses.empty:

            category_data = (
                expenses
                .groupby("category")[
                    "amount"
                ]
                .sum()
                .sort_values(
                    ascending=False
                )
            )

            table_data = [
                [
                    "Category",
                    "Total Spent",
                ]
            ]

            for category, amount in (
                category_data.items()
            ):
                table_data.append(
                    [
                        str(category),
                        f"₹{amount:,.2f}",
                    ]
                )

            category_table = Table(
                table_data,
                colWidths=[250, 180],
            )

            category_table.setStyle(
                TableStyle(
                    [
                        (
                            "BACKGROUND",
                            (0, 0),
                            (-1, 0),
                            colors.HexColor(
                                "#374151"
                            ),
                        ),
                        (
                            "TEXTCOLOR",
                            (0, 0),
                            (-1, 0),
                            colors.white,
                        ),
                        (
                            "FONTNAME",
                            (0, 0),
                            (-1, 0),
                            "Helvetica-Bold",
                        ),
                        (
                            "GRID",
                            (0, 0),
                            (-1, -1),
                            0.5,
                            colors.grey,
                        ),
                        (
                            "ALIGN",
                            (1, 1),
                            (1, -1),
                            "RIGHT",
                        ),
                    ]
                )
            )

            story.append(
                category_table
            )

        else:

            story.append(
                Paragraph(
                    "No expense data available.",
                    normal_style,
                )
            )

    else:

        story.append(
            Paragraph(
                "No transaction data available.",
                normal_style,
            )
        )

    story.append(
        Spacer(1, 20)
    )

    # --------------------------------------------------------
    # TRANSACTION HISTORY
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Recent Transactions",
            heading_style,
        )
    )

    if not df.empty:

        transaction_data = [
            [
                "Date",
                "Type",
                "Category",
                "Amount",
            ]
        ]

        recent = df.tail(20)

        for _, row in recent.iterrows():

            date_value = row[
                "transaction_date"
            ]

            transaction_data.append(
                [
                    str(date_value)[:10],
                    str(
                        row[
                            "transaction_type"
                        ]
                    ).title(),
                    str(
                        row["category"]
                    ),
                    f"₹{float(row['amount']):,.2f}",
                ]
            )

        transaction_table = Table(
            transaction_data,
            repeatRows=1,
            colWidths=[
                85,
                80,
                120,
                100,
            ],
        )

        transaction_table.setStyle(
            TableStyle(
                [
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor(
                            "#374151"
                        ),
                    ),
                    (
                        "TEXTCOLOR",
                        (0, 0),
                        (-1, 0),
                        colors.white,
                    ),
                    (
                        "FONTNAME",
                        (0, 0),
                        (-1, 0),
                        "Helvetica-Bold",
                    ),
                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.4,
                        colors.grey,
                    ),
                    (
                        "ALIGN",
                        (3, 1),
                        (3, -1),
                        "RIGHT",
                    ),
                    (
                        "FONTSIZE",
                        (0, 0),
                        (-1, -1),
                        8,
                    ),
                ]
            )
        )

        story.append(
            transaction_table
        )

    else:

        story.append(
            Paragraph(
                "No transactions available.",
                normal_style,
            )
        )

    story.append(
        Spacer(1, 20)
    )

    # --------------------------------------------------------
    # AI INSIGHTS
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "AI Financial Insights",
            heading_style,
        )
    )

    if insights:

        for insight in insights:

            story.append(
                Paragraph(
                    f"• {insight}",
                    normal_style,
                )
            )

            story.append(
                Spacer(1, 5)
            )

    else:

        story.append(
            Paragraph(
                "No AI insights available yet.",
                normal_style,
            )
        )

    story.append(
        Spacer(1, 25)
    )

    # --------------------------------------------------------
    # DISCLAIMER
    # --------------------------------------------------------

    story.append(
        Paragraph(
            "Disclaimer: This application provides "
            "personal spending analysis for educational "
            "and informational purposes. It is not "
            "professional financial advice.",
            normal_style,
        )
    )

    document.build(story)

    return filename