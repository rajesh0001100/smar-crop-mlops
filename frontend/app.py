import os
import requests
import streamlit as st

import os

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="Smart Crop Advisor", page_icon="🌱", layout="centered")
st.title("🌱 Smart Crop Recommendation")
st.caption("Enter soil and environmental conditions to get a data-driven crop suggestion.")

with st.form("crop_inputs"):
    st.subheader("Soil and climate inputs")
    c1, c2 = st.columns(2)
    with c1:
        n = st.number_input("Nitrogen (N)", 0.0, 300.0, 90.0)
        p = st.number_input("Phosphorus (P)", 0.0, 300.0, 42.0)
        k = st.number_input("Potassium (K)", 0.0, 300.0, 43.0)
        ph = st.number_input("Soil pH", 0.0, 14.0, 6.5, step=0.1)
    with c2:
        temperature = st.number_input("Temperature (°C)", -10.0, 60.0, 25.0)
        humidity = st.number_input("Humidity (%)", 0.0, 100.0, 80.0)
        rainfall = st.number_input("Rainfall (mm)", 0.0, 2000.0, 200.0)
    submitted = st.form_submit_button("Recommend crop", type="primary", use_container_width=True)

if submitted:
    payload = {"N": n, "P": p, "K": k, "temperature": temperature,
               "humidity": humidity, "ph": ph, "rainfall": rainfall}
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
        r.raise_for_status()
        st.session_state["last_prediction"] = {"payload": payload, **r.json()}
    except requests.RequestException as exc:
        st.error(f"Prediction API unavailable at {API_URL}: {exc}")

last = st.session_state.get("last_prediction")
if last:
    st.success(f"Recommended crop: **{last['recommended_crop'].replace('_', ' ').title()}**")
    st.caption(f"Model version: {last['model_version']}")
    st.info(last["disclaimer"])
    st.subheader("Was this recommendation useful?")
    with st.form("feedback_form"):
        vote = st.radio("Your feedback", ["Yes", "No", "Not sure"], horizontal=True)
        actual = st.text_input("Actual crop planted / confirmed crop (optional)")
        comments = st.text_area("Additional comments (optional)")
        send = st.form_submit_button("Submit feedback")
    if send:
        pld = last["payload"]
        data = {**pld, "predicted_crop": last["recommended_crop"],
                "useful": True if vote == "Yes" else False if vote == "No" else None,
                "actual_crop": actual.strip() or None, "verified": False,
                "comments": comments.strip() or None}
        try:
            r = requests.post(f"{API_URL}/feedback", json=data, timeout=20)
            r.raise_for_status()
            st.success("Thank you. Your feedback has been saved for review.")
            st.caption("A usefulness vote is not a training label. Actual crop labels need verification.")
        except requests.RequestException as exc:
            st.error(f"Could not save feedback: {exc}")

st.divider()
st.caption("Educational tool only; not a substitute for local agronomic advice.")
