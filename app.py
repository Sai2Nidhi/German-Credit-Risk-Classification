
import streamlit as st
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="German Credit Risk Predictor",
    page_icon="💳",
    layout="wide"
)

st.title("German Credit Risk Prediction")
st.write(
    "Enter applicant information to estimate "
    "the credit-risk classification."
)

MODEL_PATH = (
    Path(__file__).parent /
    "credit_risk_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
preprocessor = model.named_steps["preprocessing"]
classifier = model.named_steps["classifier"]

# Extract the original training feature names
feature_names = list(preprocessor.feature_names_in_)

# Identify categorical features from fitted encoders
categorical_options = {}

for transformer_name, transformer, columns in preprocessor.transformers_:
    if transformer == "drop" or transformer == "passthrough":
        continue

    if hasattr(transformer, "named_steps"):
        steps = transformer.named_steps.values()
    else:
        steps = [transformer]

    for step in steps:
        if isinstance(step, OneHotEncoder):
            for col, categories in zip(columns, step.categories_):
                categorical_options[col] = [
                    str(value) for value in categories
                ]

# Build the applicant form
st.subheader("Applicant information")

user_values = {}

with st.form("credit_form"):
    columns = st.columns(2)

    for index, feature in enumerate(feature_names):
        with columns[index % 2]:
            if feature in categorical_options:
                options = categorical_options[feature]

                user_values[feature] = st.selectbox(
                    feature,
                    options
                )
            else:
                user_values[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.2f"
                )

    submitted = st.form_submit_button(
        "Predict credit risk"
    )

if submitted:
    input_df = pd.DataFrame(
        [user_values],
        columns=feature_names
    )

    # Restore numeric feature types
    numeric_features = [
        feature for feature in feature_names
        if feature not in categorical_options
    ]

    for feature in numeric_features:
        input_df[feature] = pd.to_numeric(
            input_df[feature]
        )

    try:
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        classes = list(classifier.classes_)
        bad_index = classes.index("bad")
        bad_probability = probabilities[bad_index]

        st.subheader("Prediction result")

        if prediction == "bad":
            st.error("Predicted classification: BAD CREDIT RISK")
        else:
            st.success("Predicted classification: GOOD CREDIT RISK")

        st.metric(
            "Estimated probability of bad credit",
            f"{bad_probability * 100:.2f}%"
        )

        st.caption(
            "This is a machine-learning estimate, "
            "not a definitive assessment of an applicant."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
