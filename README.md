# Telecom Customer Churn Prediction: End to End

An end-to-end data science project that predicts which telecom customers are likely to leave, from raw data to a working web app.

The project covers the full workflow: data collection, exploratory analysis, preprocessing, model comparison, evaluation, and deployment as a Streamlit app. It was built as part of the Data Science Workflow course at the Boston Institute of Analytics.

## What it does

You describe a customer (tenure, monthly charges, contract type and so on) and the app returns a **churn probability** with a risk band:

| Probability | Risk | Suggested action |
|---|---|---|
| below 30% | Low | Customer is likely to stay |
| 30% to 60% | Medium | Keep an eye on this customer |
| 60% and above | High | Consider a retention offer |

## Project structure

```
.
├── Telecom_Churn.ipynb   # Full analysis: EDA, model comparison, tuning, threshold study
├── churn_main.py                    # Trains the final model and saves churn_pipeline.joblib
├── app.py                     # Streamlit web app that loads the saved pipeline
├── Telco_Customer_Churn.csv         # Dataset (add this yourself, see below)
└── churn_pipeline.joblib            # Created by churn_main.py
```

## Dataset

The project uses the public **Telco Customer Churn** dataset. Download it and place `Telco_Customer_Churn.csv` in the project folder.

Data issue worth knowing about: `TotalCharges` is stored as text because 11 rows contain a blank space. These are new customers with tenure 0 who have not been billed yet. A plain `isnull()` check does not catch them, so the notebook converts the column to numbers and fills those blanks with 0.

## Workflow

1. **Data collection and cleaning.** Fixed the `TotalCharges` type, checked for duplicates and missing values.
2. **Exploratory data analysis.** Looked at class imbalance, customer profile, churn rate by group, tenure and charges, and correlation with churn.
3. **Preprocessing.** Dropped `customerID`, encoded the target as 0/1, one-hot encoded categories, scaled numeric columns, and used a stratified 80/20 split. Everything sits inside a scikit-learn `Pipeline`, so the test set never influences preparation.
4. **Model comparison.** Baseline, Logistic Regression, Random Forest, linear SVM, AdaBoost, and XGBoost (if installed). Every model gets the same split and the same preprocessing, scored with 5-fold cross-validation on accuracy, precision, recall, F1, and ROC AUC.
5. **Evaluation and tuning.** Chose a model, evaluated it once on the held-out test set, and tried hyperparameter tuning with `GridSearchCV`.
6. **Threshold and class weights.** Studied the precision/recall trade-off at different thresholds and with `class_weight='balanced'`.
7. **Interpretation.** Read the model coefficients to see what drives churn.
8. **Deployment.** Reduced the model to ten inputs a person can realistically fill in, saved the full pipeline with `joblib`, and built the Streamlit app.

## Key findings

- **Accuracy alone is misleading here.** A baseline that always predicts "stays" already scores about 73.5% accuracy and catches 0% of churners.
- **The real models are effectively tied.** They land around 80% accuracy, and the differences are smaller than the fold-to-fold variation. When models tie, the simplest and most explainable one wins, so the project uses **Logistic Regression**.
- **Recall was the weak spot.** At the default 0.5 threshold, close to half of the churners are missed. Class weighting raises recall at the cost of accuracy and precision. Which setting is right is a business decision that depends on what a retention offer costs compared with a lost customer.
- **Tuning barely helped.** Scores hardly moved across the `C` values tried, so the default was kept.
- **What pushes churn up:** month-to-month contracts, fiber optic internet, electronic check payment, no tech support, and senior citizens.
- **What pushes churn down:** longer tenure, two-year contracts, and DSL.
- **Gender makes almost no difference.**

> Correlation shows relationships, not causes. The findings are hypotheses to test, not proven reasons customers leave.

## The ten app inputs

`tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `InternetService`, `PaymentMethod`, `OnlineSecurity`, `TechSupport`, `PaperlessBilling`, `SeniorCitizen`

The notebook compares this ten-input model against the full-feature model so the cost of simplifying is visible. If the user does not know the total charges, the app estimates them as tenure x monthly charges.

## Getting started

**1. Install dependencies**

```bash
pip install pandas numpy scikit-learn joblib streamlit matplotlib seaborn
pip install xgboost   # optional, adds XGBoost to the comparison
```

**2. Train the model** (creates `churn_pipeline.joblib`)

```bash
python churn_main.py
```

This prints test accuracy, ROC AUC, and a classification report, then retrains on all the data and saves the pipeline.

**3. Launch the app**

```bash
streamlit run churn_app.py
```

**4. Explore the analysis**

Open `Telecom_Churn_End_to_End.ipynb` in Jupyter. It works on current pandas 3.

## Limitations

- The model is trained with `class_weight='balanced'` so that missing a churner costs more than a false alarm. As a result, **the probabilities run higher than real churn rates**. Use them to rank customers by risk, not as exact chances.
- The final deployed model is retrained on all the data, so its performance numbers come from the earlier train/test evaluation, not from the deployed file itself.
- The dataset is a single public snapshot. It has no information about why a customer left or what retention offers were tried.
- Dropping from the full feature set to ten inputs trades a little predictive power for a usable form.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib, Streamlit

## Ideas for next steps

- Choose the threshold from real costs, for example a retention offer costing 10 against a lost customer costing 200.
- Try `GradientBoostingClassifier` and check whether it beats Logistic Regression by more than the fold variation.
- Test whether removing `TotalCharges` changes the AUC, since it overlaps with tenure and monthly charges.
- Deploy the app publicly, for example on Streamlit Community Cloud.

## Author

Swathy Mohanlal
[LinkedIn](https://linkedin.com/in/swathy-mohanlal-b94246198) | [GitHub](https://github.com/swathymohanlal)
