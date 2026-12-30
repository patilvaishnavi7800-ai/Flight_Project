
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import date, time

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Flight Delay Predictor",
    page_icon="✈️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
DATA_PATH = BASE_DIR / "dataset.csv"

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #12345a;
    text-align: center;
}
.sub-title {
    font-size: 17px;
    color: #64748b;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    saved_data = joblib.load(MODEL_PATH)
    return saved_data["pipeline"]

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">✈️ Flight Delay Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Machine Learning Based Flight Delay Prediction</div>',
    unsafe_allow_html=True
)

st.write("---")

# ---------------- SIDEBAR ----------------

st.sidebar.title("✈️ Navigation")

page = st.sidebar.radio(
    "Choose Page",
    ["Home", "Prediction", "About"]
)

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.header("Welcome to Flight Delay Predictor")

    st.write("""
    This application predicts whether a flight will be delayed
    by more than 15 minutes using a Random Forest Classification model.

    Enter flight details to receive a prediction.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "Random Forest")
    col2.metric("ML Type", "Classification")
    col3.metric("Delay Threshold", "15 Minutes")

    st.info("Select Prediction from the sidebar to get started.")

# ---------------- PREDICTION PAGE ----------------

elif page == "Prediction":

    st.header("✈️ Enter Flight Details")

    if not MODEL_PATH.exists():
        st.error("Model not found! Please run train.py first.")
        st.stop()

    # Load available airline and airport names
    if not DATA_PATH.exists():
        st.error("dataset.csv not found!")
        st.stop()

    try:
        df = pd.read_csv(DATA_PATH, usecols=[
            "AIRLINE", "ORIGIN", "DEST"
        ])

        airlines = sorted(df["AIRLINE"].dropna().unique().tolist())
        origins = sorted(df["ORIGIN"].dropna().unique().tolist())
        destinations = sorted(df["DEST"].dropna().unique().tolist())

    except Exception as e:
        st.error(f"Dataset loading error: {e}")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:

        airline = st.selectbox(
            "Select Airline",
            airlines
        )

        origin = st.selectbox(
            "Origin Airport",
            origins
        )

        departure_date = st.date_input(
            "Departure Date",
            value=date.today()
        )

    with col2:

        destination = st.selectbox(
            "Destination Airport",
            destinations
        )

        departure_time = st.time_input(
            "Scheduled Departure Time",
            value=time(10, 0)
        )

        distance = st.number_input(
            "Flight Distance (miles)",
            min_value=1.0,
            max_value=10000.0,
            value=500.0
        )

    st.write("---")

    if st.button(
        "🔍 Predict Flight Delay",
        use_container_width=True
    ):

        if origin == destination:
            st.error("Origin and destination airports must be different.")

        else:
            try:
                model = load_model()

                # Convert departure time into HHMM format
                dep_time = (
                    departure_time.hour * 100
                    + departure_time.minute
                )

                # Prepare input with EXACT training feature names
                input_data = pd.DataFrame([{
                    "AIRLINE": airline,
                    "ORIGIN": origin,
                    "DEST": destination,
                    "MONTH": departure_date.month,
                    "CRS_DEP_TIME": dep_time,
                    "DISTANCE": distance
                }])

                # Make prediction
                prediction = model.predict(input_data)[0]

                st.write("---")
                st.subheader("Prediction Result")

                if int(prediction) == 1:

                    st.error(
                        "⚠️ FLIGHT DELAYED"
                    )

                    st.write(
                        "The model predicts a delay of more than 15 minutes."
                    )

                else:

                    st.success(
                        "✅ FLIGHT ON TIME"
                    )

                    st.write(
                        "The model predicts that the flight will not be delayed by more than 15 minutes."
                    )

                # Show prediction probability
                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(input_data)[0]

                    st.subheader("Prediction Confidence")

                    result_df = pd.DataFrame({
                        "Result": [
                            "On Time",
                            "Delayed"
                        ],
                        "Probability": [
                            probabilities[0] * 100,
                            probabilities[1] * 100
                        ]
                    })

                    st.bar_chart(
                        result_df.set_index("Result")
                    )

            except Exception as e:
                st.error(f"Prediction Error: {e}")

# ---------------- ABOUT PAGE ----------------

elif page == "About":

    st.header("About This Project")

    st.write("""
    ### Flight Delay Predictor

    This project uses Machine Learning to predict flight delays.

    **Machine Learning Algorithm:**
    - Random Forest Classifier

    **Input Features:**
    - Airline
    - Origin Airport
    - Destination Airport
    - Departure Month
    - Scheduled Departure Time
    - Flight Distance

    **Target Variable:**
    DEP_DEL15

    **Prediction:**
    - 0 = On Time (not delayed more than 15 minutes)
    - 1 = Delayed more than 15 minutes
    """)

st.write("---")

st.caption("Flight Delay Predictor | Random Forest Machine Learning Project")
