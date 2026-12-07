
import streamlit as st
import plotly.express as px
import pandas as pd
from pathlib import Path
import joblib
import json

from llm_assistant import generate_booking_explanation


# -----------------------------------------
# Page Configuration
# Must be the first Streamlit command
# -----------------------------------------
st.set_page_config(
    page_title="Hotel Booking Intelligence",
    page_icon="🏨",
    layout="wide"
)


# -----------------------------------------
# Project Paths
# Supports data/models inside this folder
# or one level above it
# -----------------------------------------
BASE_DIR = Path(__file__).resolve().parent


def find_project_file(folder, filename):
    possible_paths = [
        BASE_DIR / folder / filename,
        BASE_DIR.parent / folder / filename
    ]

    for path in possible_paths:
        if path.exists():
            return path

    return possible_paths[0]


MODEL_PATH = find_project_file(
    "models",
    "hotel_cancellation_model.pkl"
)

FEATURE_PATH = find_project_file(
    "models",
    "feature_columns.json"
)

DATA_PATH = find_project_file(
    "data",
    "hotel_bookings.csv"
)


# -----------------------------------------
# Load Machine Learning Model
# -----------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)

    with open(FEATURE_PATH, "r") as file:
        features = json.load(file)

    return model, features


# -----------------------------------------
# Load Dataset
# -----------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


# -----------------------------------------
# Load Required Files
# -----------------------------------------
try:
    model, feature_columns = load_model()
except Exception as error:
    st.error(f"Unable to load the ML model: {error}")
    st.stop()

try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load the dataset: {error}")
    st.stop()


# -----------------------------------------
# Sidebar Navigation
# -----------------------------------------
st.sidebar.title("🏨 Hotel Intelligence")
st.sidebar.caption("AI-Powered Decision Support System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Cancellation Prediction",
        "AI Assistant",
        "Model Performance"
    ]
)

st.sidebar.divider()
st.sidebar.info("Developed by Prateek Bhandari")


# =========================================
# PAGE 1: DASHBOARD
# =========================================
if page == "Dashboard":

    st.title("Hotel Booking Intelligence")
    st.caption(
        "Booking Analytics and Cancellation Risk Management"
    )

    st.subheader("Business Overview")

    total_bookings = len(df)

    cancelled = int(df["is_canceled"].sum())

    cancellation_rate = (
        cancelled / total_bookings
    ) * 100

    hotel_types = df["hotel"].nunique()

    avg_adr = df["adr"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Bookings",
        f"{total_bookings:,}"
    )

    col2.metric(
        "Cancellation Rate",
        f"{cancellation_rate:.2f}%"
    )

    col3.metric(
        "Hotel Types",
        hotel_types
    )

    col4.metric(
        "Average ADR",
        f"{avg_adr:.2f}"
    )

    st.divider()

    # -------------------------------------
    # Hotel Filter
    # -------------------------------------
    selected_hotel = st.selectbox(
        "Select Hotel",
        ["All Hotels"] + sorted(
            df["hotel"].dropna().unique().tolist()
        )
    )

    if selected_hotel == "All Hotels":
        filtered_df = df.copy()
    else:
        filtered_df = df[
            df["hotel"] == selected_hotel
        ].copy()

    # -------------------------------------
    # Booking Status Distribution
    # -------------------------------------
    booking_status = (
        filtered_df["is_canceled"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .rename(
            index={
                0: "Not Cancelled",
                1: "Cancelled"
            }
        )
        .rename_axis("Booking Status")
        .reset_index(name="Bookings")
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Booking Status Distribution")

        fig = px.pie(
            booking_status,
            names="Booking Status",
            values="Bookings",
            hole=0.45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # -------------------------------------
    # Cancellation Rate by Hotel
    # -------------------------------------
    with col2:

        st.subheader("Cancellation Rate by Hotel")

        hotel_stats = (
            df.groupby("hotel")["is_canceled"]
            .mean()
            .mul(100)
            .reset_index(name="Cancellation Rate")
        )

        fig = px.bar(
            hotel_stats,
            x="hotel",
            y="Cancellation Rate",
            text_auto=".2f",
            labels={
                "hotel": "Hotel Type",
                "Cancellation Rate": "Cancellation Rate (%)"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # -------------------------------------
    # Dataset Preview
    # -------------------------------------
    st.subheader("Booking Dataset Preview")

    st.dataframe(
        filtered_df.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Displaying 10 of {len(filtered_df):,} filtered bookings."
    )


# =========================================
# PAGE 2: CANCELLATION PREDICTION
# =========================================
elif page == "Cancellation Prediction":

    st.title("Hotel Booking Cancellation Prediction")

    st.write(
        "Enter reservation details to estimate the probability "
        "of booking cancellation."
    )

    # -------------------------------------
    # Get features from fitted preprocessor
    # -------------------------------------
    preprocessor = model.named_steps["preprocessor"]

    num_features = []
    cat_features = []

    for name, transformer, columns in preprocessor.transformers_:

        if name == "num":
            num_features = list(columns)

        elif name == "cat":
            cat_features = list(columns)

    # -------------------------------------
    # Booking Input Form
    # -------------------------------------
    with st.form("booking_prediction_form"):

        st.subheader("Booking Information")

        input_data = {}

        st.markdown("**Categorical Booking Details**")

        col1, col2 = st.columns(2)

        with col1:

            for feature in cat_features[:5]:

                options = sorted(
                    df[feature].dropna().unique().tolist()
                )

                input_data[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options=options
                )

        with col2:

            for feature in cat_features[5:]:

                options = sorted(
                    df[feature].dropna().unique().tolist()
                )

                input_data[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options=options
                )

        st.divider()

        st.markdown("**Numerical Booking Details**")

        col1, col2 = st.columns(2)

        for i, feature in enumerate(num_features):

            median_value = float(df[feature].median())
            min_value = float(df[feature].min())
            max_value = float(df[feature].max())

            with col1 if i % 2 == 0 else col2:

                if feature == "adr":

                    input_data[feature] = st.number_input(
                        "Average Daily Rate (ADR)",
                        min_value=min_value,
                        max_value=max_value,
                        value=median_value,
                        step=1.0
                    )

                else:

                    input_data[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=int(min_value),
                        max_value=int(max_value),
                        value=int(median_value),
                        step=1
                    )

        submitted = st.form_submit_button(
            "Predict Cancellation",
            use_container_width=True
        )

    # -------------------------------------
    # Generate Prediction
    # -------------------------------------
    if submitted:

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(input_df)[0][1]



        # Store the latest prediction for the AI Assistant
        st.session_state["last_prediction_context"] = {
    "booking_details": input_df.iloc[0].to_dict(),
    "prediction": (
        "Cancellation predicted"
        if prediction == 1
        else "No cancellation predicted"
        ),
    "cancellation_probability": f"{probability * 100:.2f}%"
        }


        # ---------------------------------
        # Prediction Result
        # ---------------------------------
        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Cancellation Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:

            result = (
                "Likely to be Cancelled"
                if prediction == 1
                else "Likely to be Confirmed"
            )

            st.metric(
                "Prediction",
                result
            )

        st.progress(float(probability))

        st.caption(
            "This probability is a model estimate, not a guarantee "
            "that the reservation will be cancelled."
        )

        # ---------------------------------
        # AI-Powered Booking Analysis
        # ---------------------------------
        st.divider()
        st.subheader("AI-Powered Booking Analysis")

        prediction_label = (
            "Cancellation predicted"
            if prediction == 1
            else "No cancellation predicted"
        )

        booking_details = input_df.iloc[0].to_dict()

        with st.spinner(
            "Hotel Booking AI Assistant is analyzing the booking..."
        ):

            ai_response = generate_booking_explanation(
                booking_details=booking_details,
                cancellation_probability=probability,
                prediction=prediction_label
            )

        st.markdown(ai_response)


# =========================================
# PAGE 3: AI ASSISTANT
# =========================================

elif page == "AI Assistant":

    from llm_assistant import chat_with_gemma

    st.title("Hotel AI Assistant")

    st.caption(
        "Ask questions about hotel bookings, cancellation risks, "
        "and practical hotel management strategies."
    )

    # Initialize conversation history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display latest prediction context
    booking_context = st.session_state.get(
        "last_prediction_context"
    )

    if booking_context:
        st.success(
            "Latest booking prediction is available "
            "as context for this conversation."
        )
    else:
        st.info(
            "No booking prediction is available yet. "
            "You can still ask general hotel management questions."
        )

    # Clear conversation button
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()

    # Display previous messages
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    user_prompt = st.chat_input(
        "Ask something about hotel bookings..."
    )

    if user_prompt:

        # Add user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_prompt
        })

        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Generate assistant response
        with st.chat_message("assistant"):

            with st.spinner("Hotel AI Asistant is thinking..."):

                response = chat_with_gemma(
                    messages=st.session_state.chat_history,
                    booking_context=booking_context
                )

            st.markdown(response)

        # Save assistant response
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response
        })


# =========================================
# PAGE 4: MODEL PERFORMANCE
# =========================================
elif page == "Model Performance":

    st.title("Machine Learning Model Performance")

    st.info(
        "Model evaluation metrics and feature importance "
        "visualizations will be avaliable soon."
    )
