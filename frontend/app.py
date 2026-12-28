
import os
import requests
import streamlit as st

API_URL = os.getenv(
    "API_URL", "http://127.0.0.1:8000"
).rstrip("/")

st.set_page_config(
    page_title="Smart Crop Advisor",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Smart Crop Recommendation")
st.caption(
    "Enter soil and environmental conditions "
    "to get a data-driven crop suggestion."
)

# Exact minimum and maximum values from the training dataset
FEATURE_RANGES = {
    "Nitrogen (N)": (0.0, 140.0),
    "Phosphorus (P)": (5.0, 145.0),
    "Potassium (K)": (5.0, 205.0),
    "Temperature (°C)": (8.825675, 43.675493),
    "Humidity (%)": (14.258040, 99.981876),
    "Soil pH": (3.504752, 9.935091),
    "Rainfall (mm)": (20.211267, 298.560117)
}

st.subheader("🌿 Soil and Climate Inputs")
st.caption("Enter values within the displayed dataset ranges.")

with st.form("crop_inputs"):

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Soil Nutrients**")

        st.caption("Min: 0 | Max: 140")
        n_input = st.text_input(
            "Nitrogen (N)",
            placeholder="Enter nitrogen value"
        )

        st.caption("Min: 5 | Max: 145")
        p_input = st.text_input(
            "Phosphorus (P)",
            placeholder="Enter phosphorus value"
        )

        st.caption("Min: 5 | Max: 205")
        k_input = st.text_input(
            "Potassium (K)",
            placeholder="Enter potassium value"
        )

        st.caption("Min: 3.504752 | Max: 9.935091")
        ph_input = st.text_input(
            "Soil pH",
            placeholder="Enter soil pH"
        )

    with c2:
        st.markdown("**Climate Conditions**")

        st.caption("Min: 8.825675 | Max: 43.675493")
        temperature_input = st.text_input(
            "Temperature (°C)",
            placeholder="Enter temperature"
        )

        st.caption("Min: 14.258040 | Max: 99.981876")
        humidity_input = st.text_input(
            "Humidity (%)",
            placeholder="Enter humidity"
        )

        st.caption("Min: 20.211267 | Max: 298.560117")
        rainfall_input = st.text_input(
            "Rainfall (mm)",
            placeholder="Enter rainfall"
        )

    submitted = st.form_submit_button(
        "🌱 Recommend Crop",
        type="primary",
        use_container_width=True
    )


if submitted:

    raw_values = {
        "Nitrogen (N)": n_input,
        "Phosphorus (P)": p_input,
        "Potassium (K)": k_input,
        "Temperature (°C)": temperature_input,
        "Humidity (%)": humidity_input,
        "Soil pH": ph_input,
        "Rainfall (mm)": rainfall_input
    }

    values = {}
    errors = []

    # Validate all inputs
    for feature, raw_value in raw_values.items():

        if not raw_value.strip():
            errors.append(f"{feature}: Please enter a value.")
            continue

        try:
            value = float(raw_value.strip())

            minimum, maximum = FEATURE_RANGES[feature]

            if not minimum <= value <= maximum:
                errors.append(
                    f"{feature}: Enter a value between "
                    f"{minimum} and {maximum}."
                )
            else:
                values[feature] = value

        except ValueError:
            errors.append(
                f"{feature}: Please enter a valid numeric value."
            )

    if errors:
        for error in errors:
            st.error(error)

    else:
        payload = {
            "N": values["Nitrogen (N)"],
            "P": values["Phosphorus (P)"],
            "K": values["Potassium (K)"],
            "temperature": values["Temperature (°C)"],
            "humidity": values["Humidity (%)"],
            "ph": values["Soil pH"],
            "rainfall": values["Rainfall (mm)"]
        }

        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=60
            )

            response.raise_for_status()

            st.session_state["last_prediction"] = {
                "payload": payload,
                **response.json()
            }

        except requests.RequestException as exc:
            st.error(f"Prediction API unavailable: {exc}")


# Display prediction
last = st.session_state.get("last_prediction")

if last:

    st.success(
        f"Recommended crop: "
        f"**{last['recommended_crop'].replace('_', ' ').title()}**"
    )

    st.caption(f"Model version: {last['model_version']}")
    st.info(last["disclaimer"])

    st.subheader("Was this recommendation useful?")

    with st.form("feedback_form"):

        vote = st.radio(
            "Your feedback",
            ["Yes", "No", "Not sure"],
            horizontal=True
        )

        actual = st.text_input(
            "Actual crop planted / confirmed crop (optional)"
        )

        comments = st.text_area(
            "Additional comments (optional)"
        )

        send = st.form_submit_button("Submit feedback")

    if send:

        pld = last["payload"]

        data = {
            **pld,
            "predicted_crop": last["recommended_crop"],
            "useful": (
                True if vote == "Yes"
                else False if vote == "No"
                else None
            ),
            "actual_crop": actual.strip() or None,
            "verified": False,
            "comments": comments.strip() or None
        }

        try:
            response = requests.post(
                f"{API_URL}/feedback",
                json=data,
                timeout=60
            )

            response.raise_for_status()

            st.success(
                "Thank you. Your feedback has been saved for review."
            )

            st.caption(
                "A usefulness vote is not a training label. "
                "Actual crop labels need verification."
            )

        except requests.RequestException as exc:
            st.error(f"Could not save feedback: {exc}")


st.divider()

st.caption(
    "Educational tool only; not a substitute for local agronomic advice."
)
