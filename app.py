
import os
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "disease_model.pkl")
SYMPTOMS_PATH = os.path.join(BASE_DIR, "models", "symptoms.pkl")

# Page configuration
st.set_page_config(
    page_title="Smart Disease Prediction System",
    page_icon="🏥",
    layout="centered"
)

# Load saved model
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    symptoms = joblib.load(SYMPTOMS_PATH)
    return model, symptoms

st.title("🏥 Smart Disease Prediction System")
st.write(
    "Select your symptoms to view an experimental "
    "machine-learning prediction."
)

# Important disclaimer
st.warning(
    "Educational prototype only. This system is not medically "
    "validated and cannot diagnose diseases or replace a doctor."
)

# Check model files
if not os.path.exists(MODEL_PATH) or not os.path.exists(SYMPTOMS_PATH):
    st.error("Model files are missing. Please run train_model.py first.")
    st.stop()

model, symptoms = load_model()

# Symptom selection
st.subheader("Select Your Symptoms")

user_input = {}

for symptom in symptoms:
    user_input[symptom] = st.checkbox(
        symptom.replace("_", " ").title()
    )

# Prediction
if st.button("Predict", type="primary"):

    if not any(user_input.values()):
        st.warning("Please select at least one symptom.")

    else:
        input_data = pd.DataFrame(
            [[int(user_input[s]) for s in symptoms]],
            columns=symptoms
        )

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        st.subheader("Prediction Result")
        st.success(f"Model prediction: {prediction}")

        # Doctor suggestions
        doctor_mapping = {
            "Flu": "General Physician",
            "Dengue": "General Physician",
            "Pneumonia": "Pulmonologist",
            "Migraine": "Neurologist",
            "Food Poisoning": "Gastroenterologist",
            "Typhoid": "General Physician",
            "Common Cold": "General Physician",
            "General Infection": "General Physician"
        }

        doctor = doctor_mapping.get(
            prediction,
            "General Physician"
        )

        st.write("**Suggested specialist:**", doctor)

        # Display model probability scores
        st.subheader("Model Probability Scores")

        probability_data = pd.DataFrame({
            "Disease": model.classes_,
            "Probability (%)": probabilities * 100
        }).sort_values(
            by="Probability (%)",
            ascending=False
        )

        st.bar_chart(
            probability_data.set_index("Disease")
        )

        st.dataframe(
            probability_data,
            use_container_width=True,
            hide_index=True
        )

        # General precautions
        st.subheader("General Precautions")

        precautions = [
            "Stay hydrated.",
            "Get adequate rest.",
            "Maintain personal hygiene.",
            "Monitor your symptoms.",
            "Consult a qualified doctor for medical advice."
        ]

        for item in precautions:
            st.write("•", item)

        st.info(
            "These scores are outputs from a tiny demonstration "
            "dataset. They are not reliable medical probabilities."
        )

st.caption(
    "Smart Disease Prediction System | Python, Streamlit "
    "and Random Forest"
)
