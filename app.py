# --- 1. Import Libraries ---
import streamlit as st
import pandas as pd
import joblib
import os

# --- 2. Load Model and Artifacts ---
artifacts_dir = os.path.join(os.path.dirname(__file__), 'artifacts')
model = joblib.load(os.path.join(artifacts_dir, 'final_model.joblib'))
model_columns = joblib.load(os.path.join(artifacts_dir, 'model_columns.joblib'))

# --- 3. App UI ---
st.title("Customer Churn Predictor")
st.write("Enter customer details in the sidebar to predict churn probability.")

# --- 4. Sidebar Inputs ---
def sidebar_input():
    data = {}
    # Demographics
    data['gender'] = st.sidebar.selectbox("Gender", ["Male","Female"])
    data['Partner'] = st.sidebar.selectbox("Partner", ["Yes","No"])
    data['Dependents'] = st.sidebar.selectbox("Dependents", ["Yes","No"])
    data['tenure'] = st.sidebar.number_input("Tenure (months)", 0, 100, 24)
    
    # Account info
    data['Contract'] = st.sidebar.selectbox("Contract", ["Month-to-month","One year","Two year"])
    data['PaperlessBilling'] = st.sidebar.selectbox("Paperless Billing", ["Yes","No"])
    data['PaymentMethod'] = st.sidebar.selectbox(
        "Payment Method", 
        ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"]
    )
    data['MonthlyCharges'] = st.sidebar.number_input("Monthly Charges", 0.0, 1000.0, 50.0)
    data['TotalCharges'] = st.sidebar.number_input("Total Charges", 0.0, 10000.0, 1200.0)
    
    # Service info
    services = ['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
                'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    for s in services:
        data[s] = st.sidebar.selectbox(
            s, 
            ["Yes","No","No internet service"] if "internet" in s.lower() else ["Yes","No"]
        )
    return pd.DataFrame([data])

input_df = sidebar_input()

# --- 5. Prediction Function ---
def predict(df):
    # 1. Create total_services numeric column
    service_cols = ['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
                    'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    df['total_services'] = df[service_cols].apply(lambda x: sum(x=="Yes"), axis=1)

    # 2. Separate categorical columns
    numeric_cols = ['tenure','MonthlyCharges','TotalCharges','total_services']
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    # 3. One-hot encode categorical columns
    df_encoded = pd.get_dummies(df, columns=categorical_cols)

    # 4. Align features with model columns
    df_aligned = df_encoded.reindex(columns=model_columns, fill_value=0)

    # 5. Predict using the trained model
    prob = model.predict_proba(df_aligned)[0][1]
    label = "Churn" if prob > 0.5 else "No Churn"
    return label, prob

# --- 6. Predict Button ---
if st.button("Predict Churn"):
    label, prob = predict(input_df)
    st.subheader("Prediction Result")
    if label=="Churn":
        st.error("This customer is likely to CHURN")
    else:
        st.success("This customer is likely to NOT CHURN")
    st.metric("Probability of Churn", f"{prob:.2%}")
    st.progress(prob)
