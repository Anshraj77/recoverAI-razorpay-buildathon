import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="VeloSentinel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

@st.cache_data
def load_transactions():
    data_path = ROOT_DIR / "data" / "transactions.csv"

    if data_path.exists():
        df = pd.read_csv(data_path)

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(
                df["timestamp"],
                errors="coerce",
            )

        return df

    return pd.DataFrame()


# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.title("🛡️ VeloSentinel")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "📊 Live Dashboard",
        "🚨 Fraud Alerts",
        "🔍 Investigation",
        "🧠 Agent Intelligence",
    ],
)

st.sidebar.markdown("---")

st.sidebar.subheader("System Status")

st.sidebar.success("Risk Engine Online")
st.sidebar.success("Agent System Active")
st.sidebar.success("Graph Detection Active")
st.sidebar.success("Streaming Connected")


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

transactions = load_transactions()


# -------------------------------------------------
# MAIN DASHBOARD
# -------------------------------------------------

if page == "📊 Live Dashboard":

    st.title("🛡️ VeloSentinel")

    st.markdown(
        "### Real-Time Fraud Intelligence Dashboard"
    )

    if transactions.empty:

        st.warning(
            "No transaction data found."
        )

        st.stop()

    # ---------------------------------------------
    # METRICS
    # ---------------------------------------------

    total_transactions = len(transactions)

    fraud_count = 0

    if "is_fraud" in transactions.columns:
        fraud_count = int(
            transactions["is_fraud"].sum()
        )

    fraud_rate = (
        fraud_count / total_transactions * 100
        if total_transactions > 0
        else 0
    )

    legitimate_count = (
        total_transactions - fraud_count
    )

    total_amount = 0

    if "amount" in transactions.columns:
        total_amount = transactions["amount"].sum()

    avg_amount = (
        transactions["amount"].mean()
        if "amount" in transactions.columns
        else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}",
    )

    col2.metric(
        "Fraud Transactions",
        f"{fraud_count:,}",
    )

    col3.metric(
        "Fraud Rate",
        f"{fraud_rate:.2f}%",
    )

    col4.metric(
        "Transaction Volume",
        f"₹{total_amount:,.0f}",
    )

    st.divider()

    # ---------------------------------------------
    # CHARTS
    # ---------------------------------------------

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        st.subheader("💰 Transaction Amount Distribution")

        if "amount" in transactions.columns:

            amount_data = (
                transactions["amount"]
                .value_counts(
                    bins=20,
                    sort=False,
                )
            )

            amount_data.index = (
                amount_data.index.astype(str)
            )

            st.bar_chart(amount_data)

    with chart_col2:

        st.subheader("🚨 Fraud vs Legitimate")

        fraud_data = pd.DataFrame(
            {
                "Transaction Type": [
                    "Legitimate",
                    "Fraud",
                ],
                "Count": [
                    legitimate_count,
                    fraud_count,
                ],
            }
        )

        st.bar_chart(
            fraud_data.set_index(
                "Transaction Type"
            )
        )

    st.divider()

    # ---------------------------------------------
    # TRANSACTION TIMELINE
    # ---------------------------------------------

    st.subheader("📈 Transaction Activity")

    if (
        "timestamp" in transactions.columns
        and "amount" in transactions.columns
    ):

        timeline = transactions.dropna(
            subset=["timestamp"]
        ).copy()

        timeline = (
            timeline
            .set_index("timestamp")
            .resample("1h")["amount"]
            .sum()
        )

        st.line_chart(timeline)

    st.divider()

    # ---------------------------------------------
    # RECENT TRANSACTIONS
    # ---------------------------------------------

    st.subheader("📋 Recent Transactions")

    display_columns = [
        column
        for column in [
            "transaction_id",
            "timestamp",
            "card_id",
            "device_id",
            "ip",
            "amount",
            "merchant_id",
            "is_fraud",
        ]
        if column in transactions.columns
    ]

    st.dataframe(
        transactions[display_columns]
        .tail(100)
        .sort_index(
            ascending=False
        ),
        use_container_width=True,
        height=450,
    )


# -------------------------------------------------
# FRAUD ALERTS PAGE
# -------------------------------------------------

elif page == "🚨 Fraud Alerts":

    st.title("🚨 Fraud Alerts")

    if (
        transactions.empty
        or "is_fraud" not in transactions.columns
    ):

        st.warning(
            "Fraud data unavailable."
        )

        st.stop()

    fraud_transactions = transactions[
        transactions["is_fraud"] == 1
    ].copy()

    st.metric(
        "Active Fraud Alerts",
        len(fraud_transactions),
    )

    st.divider()

    st.subheader(
        "Suspicious Transactions"
    )

    st.dataframe(
        fraud_transactions,
        use_container_width=True,
        height=600,
    )


# -------------------------------------------------
# INVESTIGATION PAGE
# -------------------------------------------------

elif page == "🔍 Investigation":

    st.title("🔍 Transaction Investigation")

    if transactions.empty:

        st.warning(
            "No transaction data available."
        )

        st.stop()

    if "transaction_id" not in transactions.columns:

        st.error(
            "transaction_id column not found."
        )

        st.stop()

    transaction_id = st.selectbox(
        "Select Transaction",
        transactions[
            "transaction_id"
        ].astype(str),
    )

    selected = transactions[
        transactions[
            "transaction_id"
        ].astype(str)
        == str(transaction_id)
    ]

    if not selected.empty:

        st.subheader(
            "Transaction Details"
        )

        st.dataframe(
            selected,
            use_container_width=True,
        )

        transaction = selected.iloc[0]

        st.divider()

        st.subheader(
            "Investigation Summary"
        )

        if (
            "is_fraud" in transaction
            and transaction["is_fraud"] == 1
        ):

            st.error(
                "🚨 High Risk Transaction Detected"
            )

        else:

            st.success(
                "✅ No Fraud Label Detected"
            )


# -------------------------------------------------
# AGENT INTELLIGENCE PAGE
# -------------------------------------------------

elif page == "🧠 Agent Intelligence":

    st.title("🧠 Multi-Agent Intelligence")

    st.markdown(
        """
        VeloSentinel uses multiple specialized AI agents
        to analyze transaction risk.
        """
    )

    st.divider()

    agent_col1, agent_col2 = st.columns(2)

    with agent_col1:

        st.subheader(
            "🧠 Risk Intelligence"
        )

        st.success(
            "Risk Engine: ACTIVE"
        )

        st.success(
            "Anomaly Agent: ACTIVE"
        )

        st.success(
            "Behavior Agent: ACTIVE"
        )

        st.success(
            "Graph Agent: ACTIVE"
        )

    with agent_col2:

        st.subheader(
            "⚙️ Decision Pipeline"
        )

        st.markdown(
            """
            Transaction
            ↓
            
            Feature Engineering
            ↓
            
            Risk Scoring
            ↓
            
            Multi-Agent Analysis
            ↓
            
            Graph Fraud Detection
            ↓
            
            Investigation
            ↓
            
            Decision Engine
            """
        )