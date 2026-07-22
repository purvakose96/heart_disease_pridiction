import streamlit as st
import pandas as pd
import joblib

st.title("❤️ Heart Disease Prediction System")

age = st.number_input("Age", 1, 100, 40)

sex = st.selectbox("Sex", ["M", "F"])

resting_bp = st.number_input("Resting Blood Pressure", 50, 250, 120)

cholesterol = st.number_input("Cholesterol", 50, 700, 200)

fasting_bs = st.selectbox("Fasting Blood Sugar", [0, 1])

max_hr = st.number_input("Maximum Heart Rate", 50, 250, 150)

oldpeak = st.number_input("Old Peak", 0.0, 10.0, 0.0)

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ASY", "ATA", "NAP", "TA"]
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

exercise_angina = st.selectbox(
    "Exercise Angina",
    ["N", "Y"]
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)

# Load Saved Files
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

if st.button("Predict"):

    input_data = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_M": 1 if sex == "M" else 0,
        "ChestPainType_ATA": 1 if chest_pain == "ATA" else 0,
        "ChestPainType_NAP": 1 if chest_pain == "NAP" else 0,
        "ChestPainType_TA": 1 if chest_pain == "TA" else 0,
        "RestingECG_Normal": 1 if resting_ecg == "Normal" else 0,
        "RestingECG_ST": 1 if resting_ecg == "ST" else 0,
        "ExerciseAngina_Y": 1 if exercise_angina == "Y" else 0,
        "ST_Slope_Flat": 1 if st_slope == "Flat" else 0,
        "ST_Slope_Up": 1 if st_slope == "Up" else 0,
    }

    input_df = pd.DataFrame([input_data])

    input_df = input_df.reindex(columns=columns, fill_value=0)

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)

    if prediction[0] == 1:
        st.error("⚠️ Heart Disease Detected")
    else:
        st.success("✅ No Heart Disease Detected")