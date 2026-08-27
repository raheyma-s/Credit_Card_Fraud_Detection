import streamlit as st
import pandas as pd
import joblib


model = joblib.load("model/fraud_model.pkl")


st.title("💳 Credit Card Fraud Detection")

st.write(
    "Enter transaction details to check whether "
    "a transaction may be fraudulent."
)


amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=100.0
)

transaction_hour = st.number_input(
    "Transaction Hour",
    min_value=0,
    max_value=23,
    value=12
)

merchant_category = st.selectbox(
    "Merchant Category",
    [
        "Electronics",
        "Travel",
        "Grocery",
        "Food"
    ]
)

foreign_transaction = st.selectbox(
    "Foreign Transaction?",
    [0, 1]
)

location_mismatch = st.selectbox(
    "Location Mismatch?",
    [0, 1]
)

device_trust_score = st.slider(
    "Device Trust Score",
    0,
    100,
    70
)

velocity_last_24h = st.number_input(
    "Transactions in Last 24 Hours",
    min_value=0,
    value=2
)

cardholder_age = st.number_input(
    "Cardholder Age",
    min_value=18,
    max_value=100,
    value=30
)


if st.button("Check Transaction"):

    amount_log = __import__("numpy").log1p(amount)

    high_risk_amount = int(
        amount > 100
    )

    data = pd.DataFrame({
        "amount": [amount],
        "transaction_hour": [transaction_hour],
        "merchant_category": [merchant_category],
        "foreign_transaction": [foreign_transaction],
        "location_mismatch": [location_mismatch],
        "device_trust_score": [device_trust_score],
        "velocity_last_24h": [velocity_last_24h],
        "cardholder_age": [cardholder_age],
        "amount_log": [amount_log],
        "high_risk_amount": [high_risk_amount]
    })

    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)[0][1]

    st.subheader("Result")

    if prediction == 1:
        st.error("⚠️ Potential Fraudulent Transaction")
    else:
        st.success("✅ Transaction Appears Legitimate")

    st.write(
        f"Fraud Probability: {probability * 100:.2f}%"
    )