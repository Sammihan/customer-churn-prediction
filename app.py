import streamlit as st
import pandas as pd
import joblib

# Load saved model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Customer Churn Prediction App")

st.write("Enter customer details below:")

# User Inputs
tenure = st.slider("Tenure Months", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)

gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", ["Yes", "No"])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
phone_service = st.selectbox("Phone Service", ["Yes", "No"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

# Create dataframe for prediction
input_data = pd.DataFrame(
    {
        "Tenure Months": [tenure],
        "Monthly Charges": [monthly_charges],
        "Total Charges": [total_charges],
        "Gender": [gender],
        "Senior Citizen": [senior],
        "Partner": [partner],
        "Dependents": [dependents],
        "Phone Service": [phone_service],
        "Internet Service": [internet_service],
        "Contract": [contract],
    }
)

# One-hot encode like training
input_data = pd.get_dummies(input_data)

# Align columns with training data
missing_cols = set(model.feature_names_in_) - set(input_data.columns)
for col in missing_cols:
    input_data[col] = 0

input_data = input_data[model.feature_names_in_]

# Scale numeric columns
numeric_cols = ["Tenure Months", "Monthly Charges", "Total Charges"]
input_data[numeric_cols] = scaler.transform(input_data[numeric_cols])

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"Customer is likely to churn. Probability: {probability:.2f}")
    else:
        st.success(f"Customer is likely to stay. Probability: {probability:.2f}")
