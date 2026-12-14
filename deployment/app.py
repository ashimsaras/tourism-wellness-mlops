"""
Streamlit app - Wellness Tourism Package purchase prediction.
Loads the model committed to the repository by the GitHub Actions pipeline.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"

st.set_page_config(page_title="Wellness Tourism Predictor", page_icon="🌿")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("🌿 Wellness Tourism Package - Purchase Predictor")
st.write("Visit with Us: enter customer details to estimate whether they will "
         "buy the Wellness Tourism Package before the sales team calls them.")

st.subheader("Customer details")
c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 100, 35)
    type_of_contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    city_tier = st.selectbox("City tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly income", 0.0, 500000.0, 22000.0, step=500.0)
with c2:
    num_persons = st.number_input("Number of persons visiting", 1, 10, 3)
    num_children = st.number_input("Number of children (below 5) visiting", 0, 5, 1)
    preferred_star = st.selectbox("Preferred property star", [3, 4, 5])
    num_trips = st.number_input("Average trips per year", 0, 30, 3)
    passport = st.selectbox("Has passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])

st.subheader("Sales interaction")
c3, c4 = st.columns(2)
with c3:
    product_pitched = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    pitch_score = st.slider("Pitch satisfaction score", 1, 5, 3)
with c4:
    num_followups = st.number_input("Number of follow-ups", 0, 10, 4)
    duration_of_pitch = st.number_input("Duration of pitch (minutes)", 0, 200, 15)

# Collect inputs into a single-row DataFrame with the training column names
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_persons,
    "NumberOfFollowups": num_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_score,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

with st.expander("Input data sent to the model"):
    st.dataframe(input_df)

if st.button("Predict", type="primary"):
    proba = float(model.predict_proba(input_df)[0, 1])
    if proba >= 0.5:
        st.success(f"Likely to purchase - probability {proba:.1%}. Prioritise this customer.")
    else:
        st.warning(f"Unlikely to purchase - probability {proba:.1%}.")
