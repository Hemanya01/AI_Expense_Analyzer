
import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import date

from expense_manager import (
    create_expense,
    fetch_expenses,
    edit_expense,
    remove_expense,
    CATEGORIES,
    PAYMENT_METHODS
)

from categorization import predict_category
from prediction import predict_next_month
from recommendations import generate_recommendations


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SpendWise | AI Expense Analyzer",
    page_icon="💰",
    layout="wide"
)


# ==================================================
# DARK THEME
# ==================================================

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111C30;
}

h1, h2, h3, h4, p, label {
    color: #F1F5F9 !important;
}

[data-testid="stMetric"] {
    background-color: #17243A;
    border: 1px solid #263750;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #AAB8CC !important;
}

[data-testid="stMetricValue"] {
    color: #10B981 !important;
}

.stButton > button {
    background-color: #10B981;
    color: #07111F;
    border-radius: 8px;
    border: none;
    font-weight: bold;
    padding: 8px 18px;
}

.stButton > button:hover {
    background-color: #059669;
    color: white;
}

.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stTextArea textarea {
    background-color: #17243A !important;
    color: white !important;
}

hr {
    border-color: #263750;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# COMMON FUNCTIONS
# ==================================================

def load_expenses():

    records = fetch_expenses()

    if records is None or records.empty:

        return pd.DataFrame(
            columns=[
                "id",
                "amount",
                "category",
                "description",
                "date",
                "payment_method",
                "created_at"
            ]
        )

    df = records.copy()

    df["amount"] = pd.to_numeric(
        df["amount"], errors="coerce"
    )

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    return df


def format_rupees(value):

    return f"₹{float(value):,.2f}"


def style_chart(fig):

    fig.update_layout(
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font_color="white",
        title_font_color="white"
    )

    return fig


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("💰 SpendWise")
st.sidebar.caption("AI-Powered Expense Analyzer")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Add Expense",
        "View Expenses",
        "Manage Expenses",
        "Analytics",
        "Predictions",
        "Saving Recommendations"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Track your money. Understand your spending. Plan better."
)


# ==================================================
# 1. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("📊 Dashboard")

    st.write(
        "Welcome to SpendWise! Your personal AI Expense Analyzer."
    )

    df = load_expenses()

    if df.empty:

        st.warning(
            "No expenses found. Add your first expense to get started."
        )

        st.info(
            "Go to Add Expense to start tracking your spending."
        )

    else:

        total_expenses = df["amount"].sum()
        total_transactions = len(df)
        average_expense = df["amount"].mean()

        current_month = pd.Timestamp.today().to_period("M")

        current_month_data = df[
            df["date"].dt.to_period("M") == current_month
        ]

        monthly_expenses = current_month_data["amount"].sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Expenses",
            format_rupees(total_expenses)
        )

        col2.metric(
            "This Month",
            format_rupees(monthly_expenses)
        )

        col3.metric(
            "Transactions",
            total_transactions
        )

        col4.metric(
            "Average Expense",
            format_rupees(average_expense)
        )

        st.markdown("---")

        left, right = st.columns(2)

        with left:

            st.subheader("Category-wise Spending")

            category_data = (
                df.groupby("category")["amount"]
                .sum()
                .reset_index()
            )

            fig = px.pie(
                category_data,
                names="category",
                values="amount",
                hole=0.55,
                title="Spending Distribution"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        with right:

            st.subheader("Recent Transactions")

            recent = df.sort_values(
                "date",
                ascending=False
            ).head(5)

            st.dataframe(
                recent,
                use_container_width=True,
                hide_index=True
            )


# ==================================================
# 2. ADD EXPENSE WITH AI CATEGORIZATION
# ==================================================

elif page == "Add Expense":

    st.title("➕ Add New Expense")

    st.write(
        "Enter your expense details and let AI suggest its category."
    )

    amount = st.number_input(
        "Amount (₹)",
        min_value=0.0,
        step=10.0
    )

    description = st.text_input(
        "Expense Description",
        placeholder="Example: Lunch at restaurant",
        key="expense_description"
    )

    expense_date = st.date_input(
        "Expense Date",
        value=date.today()
    )

    payment_method = st.selectbox(
        "Payment Method",
        PAYMENT_METHODS
    )

    # ----------------------------------------------
    # AI CATEGORY PREDICTION
    # ----------------------------------------------

    if st.button("🤖 Predict Category Using AI"):

        if description.strip():

            try:

                result = predict_category(description)

                st.session_state["predicted_category"] = (
                    result["category"]
                )

                st.session_state["predicted_confidence"] = min(
                    max(float(result["confidence"]), 0.0),
                    100.0
                )

                st.session_state["prediction_description"] = (
                    description.strip()
                )

                st.success(
                    f"AI Suggested Category: {result['category']}"
                )

            except Exception as e:

                st.error(f"Categorization failed: {e}")

        else:

            st.warning(
                "Please enter an expense description first."
            )

    # ----------------------------------------------
    # CATEGORY SELECTION
    # ----------------------------------------------

    predicted_category = st.session_state.get(
        "predicted_category",
        CATEGORIES[0]
    )

    selected_category = st.selectbox(
        "Expense Category",
        CATEGORIES,
        index=(
            CATEGORIES.index(predicted_category)
            if predicted_category in CATEGORIES
            else 0
        )
    )

    # ----------------------------------------------
    # CATEGORY MATCH PERCENTAGE
    # ----------------------------------------------

    if (
        "predicted_category" in st.session_state
        and st.session_state.get("prediction_description")
        == description.strip()
    ):

        predicted = st.session_state["predicted_category"]

        if selected_category == predicted:

            st.success(
                "✅ Category Match: 100%"
            )

            st.progress(1.0)

            st.caption(
                "The selected category matches the AI-predicted category."
            )

        else:

            confidence = st.session_state.get(
                "predicted_confidence", 0
            )

            confidence = min(
                max(float(confidence), 0.0),
                100.0
            )

            st.warning(
                f"Category does not match the AI prediction. "
                f"AI predicted: {predicted} | "
                f"Your selection: {selected_category}"
            )

            st.info(
                f"AI Model Confidence: {confidence:.2f}%"
            )

            st.progress(confidence / 100)

    # ----------------------------------------------
    # SAVE EXPENSE
    # ----------------------------------------------

    if st.button("💾 Save Expense"):

        if amount <= 0:

            st.error("Amount must be greater than zero.")

        elif not description.strip():

            st.error("Please enter an expense description.")

        else:

            try:

                create_expense(
                    amount,
                    selected_category,
                    description,
                    expense_date.strftime("%Y-%m-%d"),
                    payment_method
                )

                st.success("Expense added successfully!")

                st.session_state.pop(
                    "predicted_category", None
                )

                st.session_state.pop(
                    "predicted_confidence", None
                )

                st.session_state.pop(
                    "prediction_description", None
                )

            except Exception as e:

                st.error(
                    f"Unable to save expense: {e}"
                )


# ==================================================
# 3. VIEW EXPENSES
# ==================================================

elif page == "View Expenses":

    st.title("📋 View All Expenses")

    df = load_expenses()

    if df.empty:

        st.warning("No expenses available.")

    else:

        categories = ["All"] + sorted(
            df["category"].dropna().unique().tolist()
        )

        selected_category = st.selectbox(
            "Filter by Category",
            categories
        )

        if selected_category == "All":

            display_df = df.copy()

        else:

            display_df = df[
                df["category"] == selected_category
            ]

        st.dataframe(
            display_df.sort_values(
                "date",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        csv_data = display_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Expenses as CSV",
            data=csv_data,
            file_name="my_expenses.csv",
            mime="text/csv"
        )


# ==================================================
# 4. MANAGE EXPENSES
# ==================================================

elif page == "Manage Expenses":

    st.title("⚙️ Manage Expenses")

    df = load_expenses()

    if df.empty:

        st.warning("No expenses available to manage.")

    else:

        selected_id = st.selectbox(
            "Select Expense ID",
            df["id"].tolist()
        )

        selected_expense = df[
            df["id"] == selected_id
        ].iloc[0]

        st.subheader("✏️ Edit Expense")

        with st.form("edit_expense_form"):

            amount = st.number_input(
                "Amount (₹)",
                min_value=0.0,
                value=float(selected_expense["amount"]),
                step=10.0
            )

            description = st.text_input(
                "Description",
                value=str(selected_expense["description"] or "")
            )

            current_category = str(
                selected_expense["category"]
            )

            category = st.selectbox(
                "Category",
                CATEGORIES,
                index=(
                    CATEGORIES.index(current_category)
                    if current_category in CATEGORIES
                    else 0
                )
            )

            current_payment = str(
                selected_expense["payment_method"] or ""
            )

            payment_method = st.selectbox(
                "Payment Method",
                PAYMENT_METHODS,
                index=(
                    PAYMENT_METHODS.index(current_payment)
                    if current_payment in PAYMENT_METHODS
                    else 0
                )
            )

            selected_date = selected_expense["date"]

            if pd.isna(selected_date):

                selected_date = pd.Timestamp.today()

            expense_date = st.date_input(
                "Date",
                value=selected_date.date()
            )

            update_button = st.form_submit_button(
                "Update Expense"
            )

            if update_button:

                if amount <= 0 or not description.strip():

                    st.error("Enter valid expense details.")

                else:

                    try:

                        edit_expense(
                            int(selected_id),
                            amount,
                            category,
                            description,
                            expense_date.strftime("%Y-%m-%d"),
                            payment_method
                        )

                        st.success(
                            "Expense updated successfully!"
                        )

                        st.rerun()

                    except Exception as e:

                        st.error(
                            f"Unable to update expense: {e}"
                        )

        st.markdown("---")

        st.subheader("🗑️ Delete Expense")

        if st.button("Delete Selected Expense"):

            try:

                remove_expense(int(selected_id))

                st.success("Expense deleted successfully!")

                st.rerun()

            except Exception as e:

                st.error(f"Unable to delete expense: {e}")


# ==================================================
# 5. ANALYTICS
# ==================================================

elif page == "Analytics":

    st.title("📈 Expense Analytics")

    df = load_expenses()

    if df.empty:

        st.warning("Add expenses to view analytics.")

    else:

        category_data = (
            df.groupby("category")["amount"]
            .sum()
            .reset_index()
            .sort_values("amount", ascending=False)
        )

        st.subheader("Category-wise Spending")

        fig1 = px.bar(
            category_data,
            x="category",
            y="amount",
            color="category",
            title="Total Spending by Category"
        )

        fig1.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig1),
            use_container_width=True
        )

        st.markdown("---")

        monthly_data = df.dropna(
            subset=["date"]
        ).copy()

        monthly_data["month"] = (
            monthly_data["date"]
            .dt.to_period("M")
            .astype(str)
        )

        monthly_summary = (
            monthly_data.groupby("month")["amount"]
            .sum()
            .reset_index()
        )

        st.subheader("Monthly Spending Trend")

        fig2 = px.line(
            monthly_summary,
            x="month",
            y="amount",
            markers=True,
            title="Monthly Expense History"
        )

        st.plotly_chart(
            style_chart(fig2),
            use_container_width=True
        )

        st.subheader("Category Summary")

        st.dataframe(
            category_data,
            use_container_width=True,
            hide_index=True
        )


# ==================================================
# 6. AI EXPENSE PREDICTIONS
# ==================================================

elif page == "Predictions":

    st.title("🔮 AI Expense Predictions")

    st.write(
        "Estimate your next month's expenses using your recorded history."
    )

    st.markdown("---")

    try:

        result = predict_next_month()

        if not isinstance(result, dict):

            st.warning("Prediction result is unavailable.")

        elif result.get("message"):

            st.info(result["message"])

        else:

            predicted = float(result["predicted_expense"])
            average = float(result["average_expense"])
            previous = float(result["previous_expense"])
            change = float(result["change"])

            change_percentage = float(
                result["change_percentage"]
            )

            st.subheader(
                f"Prediction for {result['month']}"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Next Month Expense",
                format_rupees(predicted)
            )

            col2.metric(
                "Average Monthly Expense",
                format_rupees(average)
            )

            col3, col4 = st.columns(2)

            col3.metric(
                "Previous Month Expense",
                format_rupees(previous)
            )

            col4.metric(
                "Expected Change",
                format_rupees(change),
                delta=f"{change_percentage:.2f}%"
            )

            st.markdown("---")

            st.subheader("Prediction Details")

            st.write(f"**Method:** {result['method']}")

            st.info(result["status"])

            st.warning(
                "This is an estimate based on recorded expenses. "
                "It is not a guaranteed prediction. More historical "
                "data can improve the usefulness of the estimate."
            )

            st.markdown("---")

            st.subheader("📈 Monthly Expense History")

            history = result.get("monthly_history", [])

            if isinstance(history, pd.Series):

                history_df = (
                    history.rename("Expense")
                    .rename_axis("Month")
                    .reset_index()
                )

            else:

                history_df = pd.DataFrame(history)

                if not history_df.empty:

                    history_df = history_df.iloc[:, :2]

                    history_df.columns = [
                        "Month",
                        "Expense"
                    ]

            if not history_df.empty:

                history_df["Month"] = (
                    history_df["Month"].astype(str)
                )

                history_df["Expense"] = pd.to_numeric(
                    history_df["Expense"],
                    errors="coerce"
                )

                history_df = history_df.dropna(
                    subset=["Expense"]
                )

                if not history_df.empty:

                    fig = px.line(
                        history_df,
                        x="Month",
                        y="Expense",
                        markers=True,
                        title="Monthly Spending Trend"
                    )

                    st.plotly_chart(
                        style_chart(fig),
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No valid monthly expense values available."
                    )

            else:

                st.info(
                    "Monthly expense history will appear here "
                    "when expense records are available."
                )

    except Exception as e:

        st.error(f"Unable to generate prediction: {e}")


# ==================================================
# 7. AI SAVING RECOMMENDATIONS
# ==================================================

elif page == "Saving Recommendations":

    st.title("💡 AI Saving Recommendations")

    st.write(
        "Analyze your spending habits and discover opportunities to save money."
    )

    st.markdown("---")

    try:

        result = generate_recommendations()

        st.success(result["message"])

        recommendations = result["recommendations"]

        if not recommendations:

            st.info(
                "Add expenses to receive personalized recommendations."
            )

        else:

            col1, col2 = st.columns(2)

            col1.metric(
                "Total Recorded Expenses",
                format_rupees(
                    result.get("total_spending", 0)
                )
            )

            col2.metric(
                "Potential Savings",
                format_rupees(
                    result.get("potential_savings", 0)
                )
            )

            st.markdown("---")

            st.subheader("Your Personalized Suggestions")

            for index, item in enumerate(
                recommendations,
                start=1
            ):

                with st.container(border=True):

                    st.markdown(
                        f"### {index}. {item.get('category', 'Spending tip')}"
                    )

                    st.write(
                        item.get(
                            "message",
                            item.get(
                                "suggestion",
                                "Review this spending category."
                            )
                        )
                    )

                    savings = item.get(
                        "potential_savings",
                        item.get("possible_savings", 0)
                    )

                    st.metric(
                        "Estimated Savings",
                        format_rupees(savings)
                    )

            st.markdown("---")

            st.subheader("Category-wise Spending Analysis")

            df = load_expenses()

            if not df.empty:

                category_data = (
                    df.groupby("category")["amount"]
                    .sum()
                    .reset_index()
                    .sort_values("amount", ascending=False)
                )

                fig = px.pie(
                    category_data,
                    names="category",
                    values="amount",
                    hole=0.55,
                    title="Spending Distribution"
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

    except Exception as e:

        st.error(
            f"Unable to generate recommendations: {e}"
        )
