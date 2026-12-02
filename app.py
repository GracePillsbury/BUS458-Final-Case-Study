import pickle
from pathlib import Path

import pandas as pd
import streamlit as st


# The first category in each training column was omitted by get_dummies.
BASELINES = {
    "Lender": "A",
    "Fico_Score_group": "excellent",
    "Reason": "cover_an_unexpected_cost",
    "Employment_Status": "full_time",
    "Employment_Sector": "Unknown",
}
CUTOFF = 0.50


@st.cache_resource
def load_model():
    with Path(__file__).with_name("my_model.pkl").open("rb") as file:
        return pickle.load(file)


def category_options(column, features):
    prefix = f"{column}_"
    return [BASELINES[column]] + [
        feature[len(prefix):] for feature in features if feature.startswith(prefix)
    ]


def category_label(value):
    return value.replace("debt_conslidation", "debt_consolidation").replace("_", " ").title()


st.set_page_config(page_title="Loan Approval Predictor")
st.title("Loan Approval Predictor")
st.caption("BUS 458 case study · Logistic regression · Use sample applicant information.")

model = load_model()
features = model.feature_names_in_.tolist()

with st.form("loan_application"):
    left, right = st.columns(2)
    with left:
        lender = st.selectbox("Lender", category_options("Lender", features), index=2)
        fico = st.number_input("FICO score", min_value=300, max_value=850, value=790)
        fico_groups = ["poor", "fair", "good", "very_good", "excellent"]
        fico_group = st.selectbox("FICO score group", fico_groups, index=4,
                                  format_func=category_label)
        loan = st.number_input("Requested loan amount ($)", min_value=1,
                               value=20000, step=1000)
        reason = st.selectbox("Loan purpose", category_options("Reason", features),
                              format_func=category_label)
    with right:
        income = st.number_input("Monthly gross income ($)", value=10000, step=100)
        housing = st.number_input("Monthly housing payment ($)", min_value=0,
                                  value=1500, step=100)
        status = st.selectbox("Employment status", category_options("Employment_Status", features),
                              format_func=category_label)
        sector = st.selectbox("Employment sector", category_options("Employment_Sector", features),
                              format_func=category_label)
        bankruptcy = st.checkbox("Prior bankruptcy or foreclosure")
    submitted = st.form_submit_button("Predict approval", type="primary")

if submitted:
    row = dict.fromkeys(features, 0)
    row.update({
        "Requested_Loan_Amount": loan,
        "FICO_score": fico,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": int(bankruptcy),
    })
    categories = {
        "Lender": lender,
        "Fico_Score_group": fico_group,
        "Reason": reason,
        "Employment_Status": status,
        "Employment_Sector": sector,
    }
    for column, value in categories.items():
        if value != BASELINES[column]:
            row[f"{column}_{value}"] = 1

    inputs = pd.DataFrame([row], columns=features)
    probability = float(model.predict_proba(inputs)[0, 1])
    outcome = "Approved" if probability >= CUTOFF else "Denied"

    chance, decision = st.columns(2)
    chance.metric("Estimated approval probability", f"{probability:.1%}")
    decision.metric("Predicted outcome", outcome)
    st.caption(f"Approval cutoff {CUTOFF:.0%}.")
