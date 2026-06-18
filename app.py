import streamlit as st
import joblib as jb
import pandas as pd

# Load saved artifacts
model = jb.load("Logistic_heart.pkl")
scaler = jb.load("scaler.pkl")
ex_columns = jb.load("columns.pkl")

# App UI
st.title("❤️ Heart Disease Prediction App")
st.markdown("Enter patient details below:")

# Inputs
age = st.slider("Age", 18, 100, 40)

sex = st.selectbox("Sex", ["male", "female"])

chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])

resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)

cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)

fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])

resting_ECG = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])

Max_HR = st.slider("Maximum Heart Rate", 60, 220, 150)

exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])

oldpeak = st.slider("Oldpeak (ST depression)", 0.0, 6.0, 1.0)

st_slope = st.selectbox("ST Slope", ["UP", "Flat", "Down"])


# Prediction
if st.button("Predict"):
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': Max_HR,
        'Oldpeak': oldpeak,

        # One-hot encoded features
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ECG: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([raw_input])

    # Add missing columns (important for model compatibility)
    for col in ex_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Arrange columns in correct order
    input_df = input_df[ex_columns]

    # Scale input
    scaled_input = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(scaled_input)[0]

    # Output
    if prediction == 1:
        st.error("🚨 High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")