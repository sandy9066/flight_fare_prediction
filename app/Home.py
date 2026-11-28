import sys
from pathlib import Path
from io import StringIO

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.flight_fare.prediction import (
    predict_fare,
    get_model_metadata,
    AIRLINES,
    CITIES,
    STOP_CATEGORIES,
    CABIN_CLASSES,
)
from src.explainability.live_prediction_explainer import (
    explain_prediction,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Flight Fare Prediction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    .hero {
        padding: 1.8rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #10243A, #205375);
        color: white;
        margin-bottom: 1.5rem;
    }

    .hero h1 {
        color: white;
        font-size: 2.3rem;
        margin-bottom: 0.4rem;
    }

    .hero p {
        color: #D9E8F2;
        margin-bottom: 0;
        font-size: 1rem;
    }

    .fare-card {
        padding: 1.5rem;
        border-radius: 14px;
        background: #10243A;
        color: white;
        margin-top: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }

    .fare-card h2 {
        color: #FFFFFF;
        font-size: 2.4rem;
        margin: 0.4rem 0;
    }

    .fare-label {
        color: #D9E8F2;
        font-size: 0.95rem;
    }

    .section-heading {
        font-size: 1.25rem;
        font-weight: 650;
        margin-top: 1.2rem;
        margin-bottom: 0.6rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.2);
        border-radius: 12px;
        padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "prediction_history": [],
    "last_result": None,
    "last_inputs": None,
    "last_explanation": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("✈️ Fare Predictor")
    st.caption("Machine Learning Application (Row-Preserving Pipeline)")

    st.divider()

    model_labels = {
        "Business Class": "business",
        "Economy Class": "economy",
        "Combined Model": "combined",
    }

    selected_label = st.selectbox(
        "Select Cabin Class / Model",
        list(model_labels.keys()),
    )

    model_name = model_labels[selected_label]
    meta = get_model_metadata(model_name)

    st.divider()

    st.markdown("### Selected Model Architecture")
    st.write(f"**Model:** {meta['model_name']}")
    st.write(f"**Feature Configuration:** {meta['feature_configuration'].replace('_', ' ').title()}")
    st.write(f"**Model Input Features:** {meta['features']}")
    st.write(f"**Supported Airlines:** {len(meta['supported_airlines'])}")

    st.divider()

    st.markdown("### Chronological Test Performance")
    st.write(f"**Holdout Test Rows:** {meta['test_rows']:,}")
    st.write(f"**Test R²:** {meta['r2']:.4f}")
    st.write(f"**Test MAE:** ₹ {meta['mae']:,.2f}")
    st.write(f"**Test RMSE:** ₹ {meta['rmse']:,.2f}")

    st.caption(
        "Reference holdout metrics reflect global test-set performance, "
        "not a guaranteed error bound for single predictions."
    )

    st.divider()

    st.markdown("### Historical Training Coverage")
    st.write("11 February 2022 to 31 March 2022")
    st.caption(
        "Predictions outside this date window are temporal extrapolations."
    )

    if st.button(
        "Clear Prediction History",
        use_container_width=True,
    ):
        st.session_state.prediction_history = []
        st.session_state.last_result = None
        st.session_state.last_inputs = None
        st.session_state.last_explanation = None
        st.rerun()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <h1>Flight Fare Prediction</h1>
        <p>
            Estimate flight ticket fares using the authoritative revised machine learning models.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "ℹ️ **Model Estimate Notice:** Fares are estimated using machine learning models trained on "
    "historical Indian domestic flight data (February–March 2022). Results are statistical estimates, "
    "not real-time airline reservation quotations."
)


# --------------------------------------------------
# FLIGHT INPUT FORM
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">Enter flight journey details</div>',
    unsafe_allow_html=True,
)

with st.form("flight_prediction_form"):

    st.markdown("#### 1. Flight Route")

    col1, col2 = st.columns(2)

    with col1:
        origin = st.selectbox(
            "Origin City",
            CITIES,
            index=CITIES.index("Delhi"),
        )

    with col2:
        destination_options = [city for city in CITIES if city != origin]
        destination = st.selectbox(
            "Destination City",
            destination_options,
            index=(
                destination_options.index("Mumbai")
                if "Mumbai" in destination_options
                else 0
            ),
        )

    st.markdown("#### 2. Flight & Travel Information")

    col3, col4 = st.columns(2)

    with col3:
        travel_date = st.date_input(
            "Travel Date",
            value=pd.Timestamp("2022-03-20").date(),
        )

    with col4:
        airline_options = AIRLINES[model_name]
        airline = st.selectbox(
            "Airline",
            airline_options,
        )

    if model_name == "combined":
        cabin_class = st.selectbox(
            "Cabin Class",
            ["Business", "Economy"],
        )
    else:
        cabin_class = "Business" if model_name == "business" else "Economy"

    st.markdown("#### 3. Flight Schedule & Duration")

    col5, col6, col7 = st.columns(3)

    with col5:
        departure_time = st.time_input(
            "Departure Time",
            value=pd.Timestamp("09:30").time(),
            step=300,
        )

    with col6:
        arrival_time = st.time_input(
            "Arrival Time",
            value=pd.Timestamp("12:15").time(),
            step=300,
        )

    with col7:
        duration_minutes = st.number_input(
            "Flight Duration (minutes)",
            min_value=15,
            max_value=2500,
            value=165,
            step=5,
            help="Total journey duration in minutes.",
        )

    st.markdown("#### 4. Stop Count")

    stop_category = st.selectbox(
        "Number of Stops",
        STOP_CATEGORIES,
        index=0,
    )

    st.divider()

    submitted = st.form_submit_button(
        "Estimate Flight Fare",
        type="primary",
        use_container_width=True,
    )


# --------------------------------------------------
# PREDICTION HANDLING
# --------------------------------------------------

if submitted:

    if origin == destination:
        st.error("Validation Error: Origin and destination cities must be different.")
    elif duration_minutes <= 0:
        st.error("Validation Error: Flight duration must be greater than zero.")
    else:
        inputs = {
            "travel_date": travel_date,
            "departure_time": departure_time.strftime("%H:%M"),
            "arrival_time": arrival_time.strftime("%H:%M"),
            "duration_minutes": duration_minutes,
            "airline": airline,
            "origin": origin,
            "destination": destination,
            "stop_category": stop_category,
            "cabin_class": cabin_class,
        }

        with st.spinner("Processing flight parameters and generating prediction..."):
            try:
                result = predict_fare(inputs, model_name)

                result.update({
                    "origin": origin,
                    "destination": destination,
                    "airline": airline,
                    "cabin_class": cabin_class,
                    "departure_time": inputs["departure_time"],
                    "arrival_time": inputs["arrival_time"],
                    "duration_minutes": duration_minutes,
                    "stop_category": stop_category,
                })

                st.session_state.last_result = result
                st.session_state.last_inputs = inputs
                st.session_state.last_explanation = None

                st.session_state.prediction_history.insert(0, result)
                st.success("Fare prediction generated successfully.")

            except Exception as exc:
                st.error(f"Prediction failed: {exc}")


# --------------------------------------------------
# DISPLAY LATEST RESULT
# --------------------------------------------------

result = st.session_state.last_result

if result is not None:

    st.divider()

    st.markdown(
        '<div class="section-heading">Prediction Result</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="fare-card">
            <div class="fare-label">Estimated Flight Fare</div>
            <h2>₹ {result["predicted_fare"]:,.2f}</h2>
            <div class="fare-label">
                Model: {result["model_name"]} ({result["feature_configuration"].replace('_', ' ').title()})
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Journey summary metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Route",
            f'{result["origin"]} → {result["destination"]}',
        )

    with col2:
        st.metric("Airline", result["airline"])

    with col3:
        st.metric("Cabin Class", result["cabin_class"])

    with col4:
        st.metric("Stops", result["stop_category"])

    col5, col6, col7, col8 = st.columns(4)

    with col5:
        st.metric("Travel Date", result["travel_date"])

    with col6:
        st.metric("Departure", result["departure_time"])

    with col7:
        st.metric("Arrival", result["arrival_time"])

    with col8:
        st.metric("Duration", f'{result["duration_minutes"]} min')

    # Display any model warnings
    for warning in result.get("warnings", []):
        st.warning(f"⚠️ {warning}")

    # Model reference performance details
    ref = result.get("reference_metrics", {})
    with st.expander("📊 View Model Evaluation Benchmark"):
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("Holdout R²", f"{ref.get('r2', 0):.4f}")
        with col_m2:
            st.metric("Holdout MAE", f"₹ {ref.get('mae', 0):,.2f}")
        with col_m3:
            st.metric("Holdout RMSE", f"₹ {ref.get('rmse', 0):,.2f}")
        with col_m4:
            st.metric("Test Observations", f"{ref.get('test_rows', 0):,}")
        st.caption(
            "Benchmark metrics represent holdout evaluation on the chronological test split. "
            "They illustrate expected historical generalization but are not guaranteed error ranges for individual flights."
        )

    # Download summary CSV
    summary_row = [{
        "Travel Date": result["travel_date"],
        "Origin": result["origin"],
        "Destination": result["destination"],
        "Airline": result["airline"],
        "Cabin Class": result["cabin_class"],
        "Stops": result["stop_category"],
        "Duration Minutes": result["duration_minutes"],
        "Departure Time": result["departure_time"],
        "Arrival Time": result["arrival_time"],
        "Predicted Fare (INR)": result["predicted_fare"],
        "Model": result["model_name"],
        "Configuration": result["feature_configuration"],
    }]
    summary_df = pd.DataFrame(summary_row)
    csv_buffer = summary_df.to_csv(index=False)

    st.download_button(
        label="📥 Download Current Prediction (CSV)",
        data=csv_buffer,
        file_name=f"fare_prediction_{result['origin']}_{result['destination']}_{result['travel_date']}.csv",
        mime="text/csv",
    )

    # --------------------------------------------------
    # SHAP EXPLAINABILITY
    # --------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-heading">Feature Explainability (SHAP)</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Inspect how each flight parameter contributed to this individual fare estimate."
    )

    if st.button(
        "Explain this prediction",
        type="secondary",
        use_container_width=True,
        key="explain_prediction_button",
    ):
        try:
            with st.spinner("Calculating SHAP values for this prediction..."):
                explanation = explain_prediction(
                    inputs=st.session_state.last_inputs,
                    model_name=result["model"],
                    predicted_fare=result["predicted_fare"],
                    include_lime=False,
                )
                st.session_state.last_explanation = explanation

        except Exception as exc:
            st.session_state.last_explanation = None
            st.error(f"Explanation could not be generated: {exc}")

    explanation = st.session_state.last_explanation

    if explanation is not None:
        shap_result = explanation["shap"]
        contributions = shap_result["contributions"].copy()

        reconstruction_diff = abs(
            explanation["model_prediction_check"]
            - shap_result["reconstructed_prediction"]
        )

        if reconstruction_diff < 0.01:
            st.success("✅ SHAP explanation validated: individual feature contributions reconstruct the model estimate.")
        else:
            st.warning("⚠️ Small reconstruction difference detected between SHAP sum and prediction.")

        st.markdown("### 1. Feature Attribution Waterfall")
        st.image(
            shap_result["plot"],
            use_container_width=True,
        )

        st.markdown("### 2. Feature Contribution Breakdown")
        contributions["Effect"] = contributions["SHAP contribution (INR)"].apply(
            lambda val: "Increases estimate" if val > 0 else "Reduces estimate" if val < 0 else "Neutral"
        )

        display_df = contributions[["Feature", "SHAP contribution (INR)", "Effect"]].copy()
        display_df["SHAP contribution (INR)"] = display_df["SHAP contribution (INR)"].round(2)

        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.info(
            "📌 **How to interpret:** The baseline represents the expected fare for an average flight. "
            "Positive contributions push the fare upward, while negative contributions lower it. "
            "Attributions reflect model learned associations, not causal real-world guarantees."
        )


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-heading">Session Prediction History</div>',
    unsafe_allow_html=True,
)

history = st.session_state.prediction_history

if history:
    history_rows = []
    for item in history:
        history_rows.append({
            "Date": item["travel_date"],
            "Route": f'{item["origin"]} → {item["destination"]}',
            "Airline": item["airline"],
            "Cabin": item["cabin_class"],
            "Stops": item["stop_category"],
            "Duration (m)": item["duration_minutes"],
            "Model": item["model_name"],
            "Predicted Fare (INR)": item["predicted_fare"],
        })

    history_df = pd.DataFrame(history_rows)
    st.dataframe(history_df, use_container_width=True, hide_index=True)

    hist_csv = history_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Session History (CSV)",
        data=hist_csv,
        file_name="flight_fare_prediction_history.csv",
        mime="text/csv",
    )
else:
    st.caption("Your session predictions will appear here.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Flight Fare Prediction System | Revised Row-Preserving Pipeline | Historical Dataset: Feb–Mar 2022"
)
