"""Streamlit app for customer churn prediction.

Run:  python churn_main.py          (once, creates the model file)
      streamlit run churn_app.py
"""
import pandas as pd
import streamlit as st
from joblib import load

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉")


@st.cache_resource            # train the model once, not on every click
def get_model():
    from churn_main import load_data, build_pipeline
    X, y = load_data()
    return build_pipeline().fit(X, y)


model = get_model()

st.title("Customer Churn Prediction App")
st.write("Describe a customer and the model estimates how likely they are to leave.")

st.header("Customer information")
col1, col2 = st.columns(2)
with col1:
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
    monthly = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=70.0, step=0.5)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
with col2:
    security = st.radio("Online security", ["No", "Yes", "No internet service"], horizontal=True)
    support = st.radio("Tech support", ["No", "Yes", "No internet service"], horizontal=True)
    paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)
    senior = st.radio("Senior citizen", ["No", "Yes"], horizontal=True)
    know_total = st.checkbox("I know the total charges")
    if know_total:
        total = st.number_input("Total charges", min_value=0.0, max_value=10000.0,
                                value=float(tenure * monthly))
    else:
        total = float(tenure * monthly)
        st.caption(f"Estimated total charges: {total:,.2f} (tenure x monthly)")

# One row with exactly the column names used in training. The pipeline does the rest.
customer = pd.DataFrame([{
    "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
    "Contract": contract, "InternetService": internet, "PaymentMethod": payment,
    "OnlineSecurity": security, "TechSupport": support,
    "PaperlessBilling": paperless, "SeniorCitizen": senior,
}])

if st.button("Predict churn risk", type="primary"):
    probability = float(model.predict_proba(customer)[0, 1])
    st.header("Prediction result")
    st.metric("Churn probability", f"{probability:.0%}")
    st.progress(min(max(probability, 0.0), 1.0))
    if probability < 0.30:
        st.success("Low risk. This customer is likely to stay.")
    elif probability < 0.60:
        st.warning("Medium risk. Keep an eye on this customer.")
    else:
        st.error("High risk. Consider a retention offer this week.")
    st.caption("The model is tuned to catch churners, so probabilities run higher than raw churn rates. "
               "Use them to rank customers, not as exact chances.")
