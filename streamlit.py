
import os
import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Food Delivery Time Estimator",
    page_icon="🍔",
    layout="centered"
)

st.title("🍔 Food Delivery Time Estimator")
st.write("Predict food delivery time in minutes using Machine Learning.")

with st.form("predict"):

    distance = st.number_input(
        "Delivery Distance (km)",
        min_value=0.1,
        value=5.5,
        step=0.5
    )

    preparation = st.number_input(
        "Restaurant Preparation Time (minutes)",
        min_value=0.0,
        value=15.0,
        step=1.0
    )

    weather = st.selectbox(
        "Weather Condition",
        ["Clear", "Cloudy", "Rainy", "Foggy", "Windy"]
    )

    traffic = st.selectbox(
        "Traffic Level",
        ["Low", "Medium", "High"]
    )

    submitted = st.form_submit_button("Predict Delivery Time")

if submitted:

    st.session_state.pop("prediction", None)

    try:
        with st.spinner("Calculating delivery time..."):

            response = requests.post(
                API + "/predict",
                json={
                    "Distance_km": distance,
                    "Preparation_Time_min": preparation,
                    "Weather": weather,
                    "Traffic_Level": traffic
                },
                timeout=15
            )

            response.raise_for_status()

            st.session_state["prediction"] = response.json()

    except requests.RequestException:
        st.error(
            "Prediction unavailable. Check your inputs and API connection."
        )

if "prediction" in st.session_state:

    result = st.session_state["prediction"]

    st.success("Delivery Time Predicted Successfully!")

    st.metric(
        "Estimated Delivery Time",
        f"{result['predicted_delivery_time']:.2f} minutes"
    )

    st.info(
        f"Estimated ETA: {result['predicted_delivery_time']:.2f} minutes"
    )
