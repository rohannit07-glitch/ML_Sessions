import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="centered"
)

# Keep main.py and car_model.joblib in the same folder.
MODEL_PATH = Path(__file__).resolve().parent / "car_model.joblib"


@st.cache_resource
def load_model():
    saved_objects = joblib.load(MODEL_PATH)
    model = saved_objects["model"]
    scaler = saved_objects["scaler"]
    return model, scaler


# -------------------- Load saved model --------------------
try:
    model, scaler = load_model()
except FileNotFoundError:
    st.error("car_model.joblib was not found. Keep it in the same folder as main.py.")
    st.stop()
except Exception as error:
    st.error(f"The model could not be loaded: {error}")
    st.info("Check that NumPy, pandas, scikit-learn and joblib are installed in the Python environment running Streamlit.")
    st.stop()


# -------------------- Frontend --------------------
st.title("🚗 Used Car Selling Price Predictor")
st.write(
    "Enter the details of your used car. The saved Linear Regression model "
    "will estimate its selling price."
)
st.divider()

st.subheader("Enter car details")

col1, col2 = st.columns(2)

with col1:
    year = st.number_input(
        "Manufacturing year",
        min_value=1990,
        max_value=2026,
        value=2018,
        step=1
    )
    kilometers = st.number_input(
        "Kilometers driven",
        min_value=0,
        max_value=2_000_000,
        value=50_000,
        step=1
    )
    engine_cc = st.number_input(
        "Engine capacity (CC)",
        min_value=500,
        max_value=10_000,
        value=1500,
        step=100
    )

with col2:
    fuel_type = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
    owner_count = st.selectbox("Number of previous owners", [1, 2, 3, 4, 5])

st.divider()

if st.button("🔍 Predict selling price", type="primary", use_container_width=True):
    # These four numeric columns are scaled using the scaler saved with the model.
    numeric_input = pd.DataFrame(
        [[year, kilometers, engine_cc, owner_count]],
        columns=["Year", "Kilometers_Driven", "Engine_CC", "Owner_Count"]
    )

    try:
        scaled_numeric = scaler.transform(numeric_input)

        # One-hot columns match the training setup: get_dummies(drop_first=True).
        # CNG and Automatic are the baseline categories.
        fuel_diesel = 1 if fuel_type == "Diesel" else 0
        fuel_petrol = 1 if fuel_type == "Petrol" else 0
        transmission_manual = 1 if transmission == "Manual" else 0

        model_input = pd.DataFrame(
            [[
                scaled_numeric[0][0],
                scaled_numeric[0][1],
                scaled_numeric[0][2],
                scaled_numeric[0][3],
                fuel_diesel,
                fuel_petrol,
                transmission_manual
            ]],
            columns=[
                "Year",
                "Kilometers_Driven",
                "Engine_CC",
                "Owner_Count",
                "Fuel_Type_Diesel",
                "Fuel_Type_Petrol",
                "Transmission_Manual"
            ]
        )

        predicted_price = float(model.predict(model_input)[0])
        st.success("Prediction completed!")
        st.metric("Estimated selling price", f"₹ {predicted_price:,.0f}")
        st.caption(
            "This is an estimate from your trained model. The actual selling price "
            "can differ depending on the car's condition, location and market demand."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")

st.divider()
st.caption("Model: Linear Regression | Numeric preprocessing: StandardScaler")
