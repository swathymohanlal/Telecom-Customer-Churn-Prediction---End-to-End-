"""Train the churn model and save the whole pipeline.

Run this once (and again whenever you want to retrain):
    python churn_main.py
It creates churn_pipeline.joblib, which churn_app.py loads.
"""
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The ten inputs the web app will ask for.
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity",
               "TechSupport", "PaperlessBilling", "SeniorCitizen"]
FEATURES = NUMERIC + CATEGORICAL


def load_data(path="Telco_Customer_Churn.csv"):
    df = pd.read_csv(path)
    # TotalCharges has 11 blank strings (new customers with tenure 0). Blank means 0 so far.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})   # same labels the app uses
    y = (df["Churn"] == "Yes").astype(int)
    return df[FEATURES], y


def build_pipeline():
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    # class_weight='balanced' makes a missed churner cost more than a false alarm
    return Pipeline([("preprocess", preprocess),
                     ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    pipeline = build_pipeline().fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    print("Test accuracy:", round(accuracy_score(y_test, pred), 3))
    print("Test ROC AUC :", round(roc_auc_score(y_test, proba), 3))
    print(classification_report(y_test, pred, target_names=["Stays", "Churns"]))

    # Retrain on all the data for the deployed model, then save the whole pipeline
    final = build_pipeline().fit(X, y)
    dump(final, "churn_pipeline.joblib")
    print("Saved churn_pipeline.joblib")
