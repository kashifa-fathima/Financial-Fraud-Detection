import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #E2E8F0;
}

.stMetric {
    background-color: #172554;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
}

.stMetric label {
    color: #93C5FD !important;
}

.stMetric [data-testid="stMetricValue"] {
    color: #FFFFFF;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

button[kind="primary"] {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
}

hr {
    border-color: #334155;
}

</style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("models/fraud_detection_model.pkl")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(
        "data/fraud_detection.csv",
        usecols=["type", "amount", "isFraud"]
    )

df = load_data()

# Title
st.title("💳 Financial Fraud Detection System")
st.markdown("### AI-Powered Transaction Monitoring Dashboard")

st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    ["Overview", "Fraud Analysis", "Model Performance", "Fraud Prediction"]
)

# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.header("Transaction Overview")

    total = len(df)
    fraud = int(df["isFraud"].sum())
    legitimate = total - fraud
    fraud_percentage = (fraud / total) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", f"{total:,}")
    col2.metric("Fraud Transactions", f"{fraud:,}")
    col3.metric("Legitimate Transactions", f"{legitimate:,}")
    col4.metric("Fraud Percentage", f"{fraud_percentage:.4f}%")

    st.subheader("Transaction Distribution")

    chart_data = pd.DataFrame({
        "Transaction Status": ["Legitimate", "Fraud"],
        "Count": [legitimate, fraud]
    })

    fig = px.pie(
        chart_data,
        names="Transaction Status",
        values="Count",
        hole=0.5,
        title="Fraud vs Legitimate Transactions",
        template="plotly_dark"
    )

    st.plotly_chart(fig, width="stretch")

# ---------------- FRAUD ANALYSIS ----------------

elif page == "Fraud Analysis":

    st.header("Fraud Analysis")

    fraud_by_type = (
        df.groupby("type")["isFraud"]
        .sum()
        .reset_index()
    )

    fraud_by_type.columns = ["Transaction Type", "Fraud Count"]

    fig = px.bar(
        fraud_by_type,
        x="Transaction Type",
        y="Fraud Count",
        title="Fraud Transactions by Type",
        text_auto=True,
        template="plotly_dark"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Transaction Amount Analysis")

    amount_data = (
        df.groupby("isFraud")["amount"]
        .mean()
        .reset_index()
    )

    amount_data["Status"] = amount_data["isFraud"].map({
        0: "Legitimate",
        1: "Fraud"
    })

    fig = px.bar(
        amount_data,
        x="Status",
        y="amount",
        color="Status",
        title="Average Transaction Amount",
        template="plotly_dark"
    )

    st.plotly_chart(fig, width="stretch")

# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.header("Model Performance")

    # Load evaluation files
    results = pd.read_csv("outputs/model_comparison.csv")
    cm = pd.read_csv("outputs/confusion_matrix.csv", index_col=0)
    report = pd.read_csv("outputs/classification_report.csv", index_col=0)

    st.subheader("Model Comparison")

    st.dataframe(results, use_container_width=True)

    fig = px.bar(
        results,
        x="Model",
        y=["ROC-AUC", "PR-AUC"],
        barmode="group",
        title="Model Performance Comparison",
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font_color="#F1F5F9"
    )

    st.plotly_chart(fig, width="stretch")

    # Confusion Matrix
    st.subheader("Random Forest Confusion Matrix")

    fig = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Actual vs Predicted Transactions",
        template="plotly_dark"
    )

    st.plotly_chart(fig, width="stretch")

    # Classification Report
    st.subheader("Classification Report")

    st.dataframe(report, use_container_width=True)

    st.success("Selected Model: Random Forest")

# ---------------- FRAUD PREDICTION ----------------

elif page == "Fraud Prediction":

    st.header("Check a Transaction")

    st.write("Enter transaction details below.")

    transaction_type = st.selectbox(
        "Transaction Type",
        ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
    )

    step = st.number_input("Transaction Step", min_value=1, value=100)

    amount = st.number_input("Transaction Amount", min_value=0.0, value=10000.0)

    oldbalanceOrg = st.number_input(
        "Sender's Old Balance",
        min_value=0.0,
        value=20000.0
    )

    newbalanceOrig = st.number_input(
        "Sender's New Balance",
        min_value=0.0,
        value=10000.0
    )

    oldbalanceDest = st.number_input(
        "Receiver's Old Balance",
        min_value=0.0,
        value=5000.0
    )

    newbalanceDest = st.number_input(
        "Receiver's New Balance",
        min_value=0.0,
        value=15000.0
    )

    if st.button("Detect Fraud"):

        input_data = pd.DataFrame([{
            "step": step,
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest
        }])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        st.metric("Fraud Probability", f"{probability * 100:.2f}%")

        if prediction == 1:
            st.error("⚠️ Suspicious Transaction: Potential Fraud Detected!")
        else:
            st.success("✅ Transaction Classified as Legitimate")

        st.caption(
            "This is a model prediction, not a confirmed fraud determination."
        )