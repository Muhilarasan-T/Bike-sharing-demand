import json
import os
from datetime import date

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bike Demand Prediction", page_icon="🚲", layout="centered")
st.title("🚲 Bike-Sharing Rental Demand Prediction")
st.write("Estimate hourly bike rental demand from calendar and weather conditions.")
st.info("This model was trained on historical data from 2011–2012. Predictions outside that period are extrapolations and may be unreliable.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "deployment_artifacts")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "bike_demand_model.joblib")
FEATURES_PATH = os.path.join(ARTIFACT_DIR, "feature_columns.json")

if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURES_PATH):
    st.error("Model artifacts are missing. Run train_artifact.py or execute the notebook through the model-saving section.")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(FEATURES_PATH, "r", encoding="utf-8") as f:
    feature_columns = json.load(f)

with st.form("prediction_form"):
    selected_date = st.date_input("Date", value=date(2012, 12, 31))
    hour = st.slider("Hour of day", 0, 23, 8)
    season = st.selectbox("Season", ["springer", "summer", "fall", "winter"])
    holiday = st.selectbox("Holiday", ["No", "Yes"])
    workingday = st.selectbox("Working day", ["Working Day", "No work"])
    weather = st.selectbox("Weather", ["Clear", "Mist", "Light Snow", "Heavy Rain"])
    temp = st.slider("Temperature (normalised)", 0.0, 1.0, 0.5)
    atemp = st.slider("Feels-like temperature (normalised)", 0.0, 1.0, 0.5)
    hum = st.slider("Humidity (normalised)", 0.0, 1.0, 0.5)
    windspeed = st.slider("Windspeed (normalised)", 0.0, 1.0, 0.2)
    submitted = st.form_submit_button("Predict demand")

if submitted:
    dt = pd.Timestamp(selected_date)
    # Dataset weekday convention is Sunday=0, Monday=1, ..., Saturday=6.
    dataset_weekday = (dt.dayofweek + 1) % 7
    values = {
        "season": season,
        "holiday": holiday,
        "workingday": workingday,
        "weathersit": weather,
        "hr": hour,
        "weekday": dataset_weekday,
        "temp": temp,
        "atemp": atemp,
        "hum": hum,
        "windspeed": windspeed,
        "year_feature": dt.year,
        "month_feature": dt.month,
        "day_of_month": dt.day,
        "day_of_week_from_date": dt.dayofweek,
        "is_weekend": int(dt.dayofweek >= 5),
    }
    input_df = pd.DataFrame([{col: values.get(col) for col in feature_columns}])
    prediction = max(0.0, float(model.predict(input_df)[0]))
    st.metric("Estimated hourly bike rentals", f"{prediction:.0f}")
    st.caption("Estimate only, not a guaranteed count. Check season, holiday and working-day values against the selected date.")
