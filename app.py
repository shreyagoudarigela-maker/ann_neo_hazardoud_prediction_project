
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NEO Hazard Intelligence | ANN",
    page_icon="🛰️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_neo_ann_model.keras"
PREPROCESSOR_PATH = BASE_DIR / "ann_preprocessor.pkl"

FEATURES = [
    "est_diameter_min",
    "est_diameter_max",
    "relative_velocity",
    "miss_distance",
    "orbiting_body",
    "avg_diameter",
    "proximity_score",
    "size_velocity",
    "diameter_ratio",
    "size_miss_distance"
]

# --------------------------------------------------
# LOAD MODEL AND PREPROCESSOR
# --------------------------------------------------

@st.cache_resource
def load_files():
    model = tf.keras.models.load_model(MODEL_PATH)
    preprocessing = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessing


try:
    model, preprocessing = load_files()
    transformer = preprocessing["transformer"]
    original_columns = preprocessing["columns"]

except Exception as e:
    st.error(f"Unable to load model or preprocessing files: {e}")
    st.stop()


# --------------------------------------------------
# PREPROCESSING FUNCTION
# --------------------------------------------------

def prepare_data(data):

    required_columns = [
        "est_diameter_min",
        "est_diameter_max",
        "relative_velocity",
        "miss_distance",
        "absolute_magnitude"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing CSV columns: " + ", ".join(missing)
        )

    data = data.copy()

    for col in required_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if data[required_columns].isnull().any().any():
        raise ValueError(
            "Some input values are missing or non-numeric."
        )

    if (data["est_diameter_min"] < 0).any():
        raise ValueError("Minimum diameter cannot be negative.")

    if (data["est_diameter_max"] < 0).any():
        raise ValueError("Maximum diameter cannot be negative.")

    if (data["est_diameter_min"] > data["est_diameter_max"]).any():
        raise ValueError(
            "Minimum diameter cannot be greater than maximum diameter."
        )

    if (data["miss_distance"] < 0).any():
        raise ValueError("Miss distance cannot be negative.")

    # Use valid category values from the fitted encoder
    categories = transformer.named_transformers_["t2"].categories_

    input_data = pd.DataFrame({
        "est_diameter_min": data["est_diameter_min"],
        "est_diameter_max": data["est_diameter_max"],
        "relative_velocity": data["relative_velocity"],
        "miss_distance": data["miss_distance"],
        "orbiting_body": [categories[0][0]] * len(data),
        "sentry_object": [categories[1][0]] * len(data),
        "absolute_magnitude": data["absolute_magnitude"]
    })

    input_data = input_data[original_columns]

    # Apply the same fitted transformer used during training
    transformed = transformer.transform(input_data)

    # Preserve the original notebook's column assignment
    transformed = pd.DataFrame(
        transformed,
        columns=original_columns,
        index=data.index
    )

    # Feature engineering
    transformed["avg_diameter"] = (
        transformed["est_diameter_min"] +
        transformed["est_diameter_max"]
    ) / 2

    transformed["diameter_range"] = (
        transformed["est_diameter_max"] -
        transformed["est_diameter_min"]
    )

    transformed["proximity_score"] = (
        1 / (transformed["miss_distance"] + 1)
    )

    transformed["size_velocity"] = (
        transformed["avg_diameter"] *
        transformed["relative_velocity"]
    )

    transformed["diameter_ratio"] = (
        transformed["est_diameter_max"] /
        (transformed["est_diameter_min"] + 1e-10)
    )

    transformed["size_miss_distance"] = (
        transformed["avg_diameter"] /
        (transformed["miss_distance"] + 1)
    )

    # Remove the same columns removed during ANN training
    transformed = transformed.drop(
        columns=[
            "sentry_object",
            "absolute_magnitude",
            "diameter_range"
        ]
    )

    # Exact ANN input feature order
    transformed = transformed[FEATURES]

    return transformed.astype(np.float32)


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def make_predictions(processed_data):

    probabilities = model.predict(
        processed_data,
        verbose=0
    ).reshape(-1)

    predictions = (probabilities >= 0.5).astype(int)

    return predictions, probabilities


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🛰️ NEO Intelligence")

st.sidebar.caption("Artificial Neural Network System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Single Prediction",
        "Batch Prediction",
        "Analytics",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Model: Artificial Neural Network\n\n"
    "Task: Binary Classification\n\n"
    "Output: Hazardous / Non-Hazardous"
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("🛰️ NEO Hazard Intelligence")
    st.subheader("Near-Earth Object Hazard Prediction")

    st.write(
        "An Artificial Neural Network-based system "
        "for predicting potentially hazardous Near-Earth Objects."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Model Type", "ANN")
    col2.metric("Input Features", "10")
    col3.metric("Classification", "Binary")

    st.divider()

    st.subheader("System Overview")

    st.write(
        """
        This application uses a trained Artificial Neural Network
        to analyze asteroid characteristics and estimate whether
        a Near-Earth Object is hazardous.

        The system supports two prediction modes:
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔍 Single Prediction")
        st.write(
            "Enter the characteristics of an individual asteroid "
            "to obtain its hazard prediction and probability."
        )

    with col2:
        st.markdown("### 📊 Batch Prediction")
        st.write(
            "Upload a CSV file containing multiple asteroid records "
            "to generate predictions and download the results."
        )

    st.divider()

    st.subheader("Model Information")

    st.write("**Model file:** best_neo_ann_model.keras")
    st.write("**Preprocessor:** ann_preprocessor.pkl")
    st.write("**Decision threshold:** 0.50")

    st.caption(
        "Predictions are model estimates, not official astronomical "
        "or collision-risk assessments."
    )


# --------------------------------------------------
# SINGLE PREDICTION
# --------------------------------------------------

elif page == "Single Prediction":

    st.title("🔍 Single Asteroid Prediction")

    st.write(
        "Enter the asteroid characteristics below."
    )

    with st.form("single_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            diameter_min = st.number_input(
                "Minimum Estimated Diameter",
                min_value=0.0,
                value=0.20,
                step=0.01,
                format="%.6f"
            )

            velocity = st.number_input(
                "Relative Velocity (km/s)",
                min_value=0.0,
                value=14.7,
                step=0.1
            )

            absolute_magnitude = st.number_input(
                "Absolute Magnitude",
                value=22.0,
                step=0.1
            )

        with col2:
            diameter_max = st.number_input(
                "Maximum Estimated Diameter",
                min_value=0.0,
                value=0.50,
                step=0.01,
                format="%.6f"
            )

            miss_distance = st.number_input(
                "Miss Distance (km)",
                min_value=0.0,
                value=1000000.0,
                step=1000.0
            )

        submitted = st.form_submit_button(
            "🚀 Predict Hazard",
            use_container_width=True
        )

    if submitted:

        if diameter_min > diameter_max:
            st.error(
                "Minimum diameter cannot exceed maximum diameter."
            )

        else:
            try:
                input_df = pd.DataFrame([{
                    "est_diameter_min": diameter_min,
                    "est_diameter_max": diameter_max,
                    "relative_velocity": velocity,
                    "miss_distance": miss_distance,
                    "absolute_magnitude": absolute_magnitude
                }])

                processed = prepare_data(input_df)

                predictions, probabilities = make_predictions(
                    processed
                )

                prediction = predictions[0]
                probability = probabilities[0]

                st.divider()
                st.subheader("Prediction Result")

                col1, col2 = st.columns(2)

                with col1:
                    if prediction == 1:
                        st.error("⚠️ Potentially Hazardous")
                    else:
                        st.success("✅ Non-Hazardous")

                with col2:
                    st.metric(
                        "Hazard Probability",
                        f"{probability * 100:.2f}%"
                    )

                st.progress(float(probability))

                st.caption(
                    "The probability represents the ANN model's "
                    "estimated hazardous-class output."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")


# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------

elif page == "Batch Prediction":

    st.title("📊 Batch Asteroid Prediction")

    st.write(
        "Upload a CSV file containing multiple asteroid records."
    )

    st.info(
        """
        Your CSV must contain these five columns:

        - est_diameter_min
        - est_diameter_max
        - relative_velocity
        - miss_distance
        - absolute_magnitude

        The column names must match exactly.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload Asteroid CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            batch_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.write(f"Total records: {len(batch_data)}")

            st.dataframe(
                batch_data.head(10),
                use_container_width=True
            )

            if st.button(
                "🚀 Generate Batch Predictions",
                use_container_width=True
            ):

                if batch_data.empty:
                    st.error("The uploaded CSV is empty.")

                else:
                    processed = prepare_data(batch_data)

                    predictions, probabilities = make_predictions(
                        processed
                    )

                    results = batch_data.copy()

                    results["Prediction"] = np.where(
                        predictions == 1,
                        "Hazardous",
                        "Non-Hazardous"
                    )

                    results["Hazard_Probability"] = (
                        probabilities * 100
                    ).round(2)

                    results["Prediction_Confidence"] = (
                        np.maximum(
                            probabilities,
                            1 - probabilities
                        ) * 100
                    ).round(2)

                    st.session_state["batch_results"] = results

        except Exception as e:
            st.error(f"Batch prediction error: {e}")

    # Display results outside the upload button condition
    if "batch_results" in st.session_state:

        results = st.session_state["batch_results"]

        st.divider()
        st.subheader("📈 Batch Prediction Results")

        total = len(results)

        hazardous = (
            results["Prediction"] == "Hazardous"
        ).sum()

        non_hazardous = total - hazardous

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Asteroids", total)
        col2.metric("Hazardous", int(hazardous))
        col3.metric("Non-Hazardous", int(non_hazardous))

        st.dataframe(
            results,
            use_container_width=True
        )

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction Results",
            data=csv_data,
            file_name="NEO_ANN_Predictions.csv",
            mime="text/csv",
            use_container_width=True
        )


# --------------------------------------------------
# ANALYTICS PAGE
# --------------------------------------------------

elif page == "Analytics":

    st.title("📊 Prediction Analytics")

    st.write(
        "Analyze the prediction results generated by the ANN model."
    )

    if "batch_results" not in st.session_state:

        st.info(
            "Please generate Batch Predictions first "
            "to view analytics."
        )

    else:

        results = st.session_state["batch_results"]

        total = len(results)

        hazardous = (
            results["Prediction"] == "Hazardous"
        ).sum()

        non_hazardous = total - hazardous

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Objects", total)
        col2.metric("Hazardous Objects", int(hazardous))
        col3.metric("Non-Hazardous Objects", int(non_hazardous))

        st.divider()

        st.subheader("Hazard Classification Distribution")

        chart_data = pd.DataFrame({
            "Classification": [
                "Hazardous",
                "Non-Hazardous"
            ],
            "Number of Objects": [
                hazardous,
                non_hazardous
            ]
        })

        st.bar_chart(
            chart_data.set_index("Classification")
        )

        st.divider()

        st.subheader("Hazard Probability Analysis")

        probability_data = results[
            "Hazard_Probability"
        ]

        col1, col2 = st.columns(2)

        col1.metric(
            "Average Hazard Probability",
            f"{probability_data.mean():.2f}%"
        )

        col2.metric(
            "Maximum Hazard Probability",
            f"{probability_data.max():.2f}%"
        )

        st.subheader("Prediction Probability Distribution")

        st.bar_chart(
            probability_data
        )

        st.divider()

        st.subheader("Prediction Summary")

        st.write(
            f"Out of {total} Near-Earth Objects, "
            f"the model classified {hazardous} as potentially "
            f"hazardous and {non_hazardous} as non-hazardous."
        )


# --------------------------------------------------
# ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.title("🛰️ About the Project")

    st.subheader(
        "Near-Earth Object Hazard Prediction Using ANN"
    )

    st.write(
        """
        Near-Earth Objects (NEOs) are asteroids and other celestial
        objects whose orbits bring them close to Earth.

        This project uses an Artificial Neural Network (ANN)
        to classify Near-Earth Objects as potentially hazardous
        or non-hazardous based on their physical and orbital
        characteristics.
        """
    )

    st.divider()

    st.subheader("🎯 Project Objectives")

    st.markdown(
        """
        - Predict potentially hazardous Near-Earth Objects.
        - Apply Artificial Neural Networks for classification.
        - Perform feature engineering and data preprocessing.
        - Generate predictions for individual and multiple objects.
        - Analyze prediction probabilities and classification results.
        """
    )

    st.divider()

    st.subheader("⚙️ Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            - Python
            - Pandas
            - NumPy
            - Scikit-learn
            """
        )

    with col2:
        st.markdown(
            """
            - TensorFlow / Keras
            - Artificial Neural Network
            - Streamlit
            - Matplotlib / Charts
            """
        )

    st.divider()

    st.subheader("🧠 Project Workflow")

    st.markdown(
        """
        1. Data Collection
        2. Data Cleaning
        3. Feature Selection
        4. Feature Engineering
        5. Data Preprocessing
        6. ANN Model Training
        7. Model Evaluation
        8. Model Deployment using Streamlit
        """
    )

    st.divider()

    st.subheader("🔬 ANN Model Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "ANN")
    col2.metric("Input Features", "10")
    col3.metric("Output Classes", "2")

    st.write(
        """
        **Input:** Processed asteroid characteristics.

        **Output:** Hazardous or Non-Hazardous classification.

        **Prediction threshold:** 0.50
        """
    )

    st.divider()

    st.subheader("🚀 Future Scope")

    st.markdown(
        """
        - Integrate updated astronomical datasets.
        - Improve model performance through experimentation.
        - Add interactive visualizations.
        - Explore real-time NEO data integration.
        """
    )

    st.caption(
        "This project is developed for educational and "
        "machine learning research purposes."
    )
