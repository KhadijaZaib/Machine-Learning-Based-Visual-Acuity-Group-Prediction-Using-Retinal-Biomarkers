
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="AMD Visual Acuity Predictor",
    page_icon="👁️",
    layout="wide"
)

# Load the trained model checkpoint
@st.cache_resource
def load_checkpoint():
    checkpoint_path = (
        Path(__file__).resolve().parent
        / "Best_Model_Checkpoint.joblib"
    )
    return joblib.load(checkpoint_path)

try:
    checkpoint = load_checkpoint()
    model = checkpoint["model"]
    feature_names = checkpoint["feature_names"]

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

# Custom dashboard styling
st.markdown("""
<style>


.stApp {
    background-color: #F5F4EC;
    color: #26332E;
}

.block-container {
    max-width: 100% !important;
    width: 100% !important;
    padding-left: 24px !important;
    padding-right: 24px !important;
    padding-top: 4rem !important;
    padding-bottom: 2rem !important;
}

h1, h2, h3 {
    color: #123C35 !important;
}

.dashboard-header {
    background: linear-gradient(
        120deg, #123C35, #245C4B
    );
    padding: 30px;
    border-radius: 15px;
    margin-bottom: 25px;
    color: white;
}

.dashboard-header h1 {
    color: #FFFFFF !important;
    font-size: 34px;
}

.dashboard-header p {
    color: #DCE9DF;
    font-size: 16px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border-radius: 14px;
    border: 1px solid #D8E3D9;
}

label, [data-testid="stWidgetLabel"] p {
    color: #26332E !important;
    font-weight: 600;
}

.stButton > button[kind="primary"] {
    background-color: #123C35;
    color: white;
    border: 1px solid #123C35;
    border-radius: 9px;
    min-height: 48px;
    font-weight: 600;
}

.stButton > button[kind="primary"]:hover {
    background-color: #245C4B;
    color: white;
}

.result-card {
    background-color: #E4EDE5;
    border: 2px solid #245C4B;
    border-radius: 15px;
    padding: 28px;
    text-align: center;
    margin-top: 15px;
    margin-bottom: 20px;
}

.result-label {
    color: #52665B;
    font-size: 19px;
}

.result-value {
    color: #123C35;
    font-size: 48px;
    font-weight: bold;
}

[data-baseweb="input"] input {
    color: #26332E !important;
}

.stProgress > div > div > div > div {
    background-color: #245C4B;
}

.info-banner {
    background-color: #E4EDE5;
    color: #123C35 !important;
    border-left: 5px solid #245C4B;
    border-radius: 8px;
    padding: 14px 18px;
    font-size: 15px;
    font-weight: 600;
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)

# Dashboard header
st.markdown("""
<div class="dashboard-header">
    <h1>👁️ AMD Visual Acuity Predictor</h1>
    <p>Machine Learning Based Retinal Biomarker Analysis</p>
    <p>Random Forest Classification | Research Application</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-banner">
    Enter patient information and retinal biomarker
    measurements to predict the visual acuity group.
</div>
""", unsafe_allow_html=True)

# Default input values
defaults = {
    "DaysSinceBaseline": 0,
    "Eye": "Left",
    "FirstTreatedEye": "Left",
    "Gender": "Female",
    "grouped_ethnicity": "White",
    "grouped_age": "50-59",
    "Neurosensory": 0.0,
    "RPE": 0.0,
    "IRF": 0.0,
    "SRF": 0.0,
    "SHRM": 0.0,
    "Drusenoid_PED": 0.0,
    "Serous_PED": 0.0,
    "Fibrovascular_PED": 0.0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Reset all inputs
def reset_inputs():
    for key, value in defaults.items():
        st.session_state[key] = value

# Patient information section
with st.container(border=True):

    st.subheader("01 | Patient Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        days_since_baseline = st.number_input(
            "Days Since Baseline",
            step=1,
            key="DaysSinceBaseline",
            help="Number of days relative to baseline."
        )

        eye = st.selectbox(
            "Eye",
            ["Left", "Right"],
            key="Eye"
        )

    with col2:

        first_treated_eye = st.selectbox(
            "First Treated Eye",
            ["Left", "Right", "Both"],
            key="FirstTreatedEye"
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"],
            key="Gender"
        )

    with col3:

        ethnicity = st.selectbox(
            "Ethnicity",
            ["Asian", "Black", "White", "Other or unknown"],
            key="grouped_ethnicity"
        )

        age_group = st.selectbox(
            "Age Group",
            ["50-59", "60-69", "70-79", "ge80"],
            format_func=lambda x: "80+" if x == "ge80" else x,
            key="grouped_age"
        )

# Retinal biomarker section
with st.container(border=True):

    st.subheader("02 | Retinal Biomarker Measurements")

    st.caption(
        "Enter measurements using the same units "
        "as the original dataset."
    )

    col1, col2 = st.columns(2)

    with col1:

        neurosensory = st.number_input(
            "Neurosensory",
            min_value=0.0,
            format="%.6f",
            key="Neurosensory"
        )

        rpe = st.number_input(
            "Retinal Pigment Epithelium (RPE)",
            min_value=0.0,
            format="%.6f",
            key="RPE"
        )

        irf = st.number_input(
            "Intraretinal Fluid (IRF)",
            min_value=0.0,
            format="%.6f",
            key="IRF"
        )

        srf = st.number_input(
            "Subretinal Fluid (SRF)",
            min_value=0.0,
            format="%.6f",
            key="SRF"
        )

    with col2:

        shrm = st.number_input(
            "Subretinal Hyperreflective Material (SHRM)",
            min_value=0.0,
            format="%.6f",
            key="SHRM"
        )

        drusenoid_ped = st.number_input(
            "Drusenoid Pigment Epithelial Detachment",
            min_value=0.0,
            format="%.6f",
            key="Drusenoid_PED"
        )

        serous_ped = st.number_input(
            "Serous Pigment Epithelial Detachment",
            min_value=0.0,
            format="%.6f",
            key="Serous_PED"
        )

        fibrovascular_ped = st.number_input(
            "Fibrovascular Pigment Epithelial Detachment",
            min_value=0.0,
            format="%.6f",
            key="Fibrovascular_PED"
        )

# Prediction and reset buttons
button_col1, button_col2 = st.columns([4, 1])

with button_col1:

    predict_button = st.button(
        "Predict Visual Acuity Group",
        type="primary",
        use_container_width=True
    )

with button_col2:

    st.button(
        "Reset Inputs",
        on_click=reset_inputs,
        use_container_width=True
    )

# Prepare input data and generate prediction
if predict_button:

    input_data = {
        "DaysSinceBaseline": days_since_baseline,
        "Eye": eye,
        "FirstTreatedEye": first_treated_eye,
        "Gender": gender,
        "Neurosensory": neurosensory,
        "RPE": rpe,
        "IRF": irf,
        "SRF": srf,
        "SHRM": shrm,
        "Drusenoid_PED": drusenoid_ped,
        "Serous_PED": serous_ped,
        "Fibrovascular_PED": fibrovascular_ped,
        "grouped_ethnicity": ethnicity,
        "grouped_age": age_group
    }

    biomarker_values = [
        neurosensory, rpe, irf, srf,
        shrm, drusenoid_ped, serous_ped,
        fibrovascular_ped
    ]

    if all(value == 0 for value in biomarker_values):

        st.warning(
            "All retinal biomarker values are zero. "
            "Please verify the measurements."
        )

    try:

        input_df = pd.DataFrame([input_data])

        # Maintain the original training feature order
        input_df = input_df[feature_names]

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        display_prediction = (
            "≥70" if prediction == "ge70"
            else str(prediction)
        )

        st.success("Prediction generated successfully!")

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">
                Predicted Visual Acuity Group
            </div>
            <div class="result-value">
                {display_prediction}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Display class-wise prediction probabilities
        with st.container(border=True):

            st.subheader("03 | Prediction Probabilities")

            for class_name, probability in zip(
                model.classes_, probabilities
            ):

                label = (
                    "≥70" if class_name == "ge70"
                    else str(class_name)
                )

                st.write(
                    f"**Visual Acuity Group {label}:** "
                    f"{probability * 100:.2f}%"
                )

                st.progress(float(probability))

            st.caption(
                "These are model-estimated class probabilities, "
                "not clinically validated confidence scores."
            )

    except Exception as error:

        st.error(f"Prediction failed: {error}")

# Model information
with st.expander("About the Machine Learning Model"):

    st.write("**Selected Model:** Random Forest Classifier")
    st.write("**Number of Input Features:** 14")
    st.write("**Number of Target Classes:** 4")
    st.write("**Validation Method:** 5-Fold Grouped Cross-Validation")
    st.write("**Held-out Test Accuracy:** 55.66%")
    st.write("**Test Macro F1-Score:** 43.43%")

    st.write(
        "The model predicts visual acuity groups using "
        "patient information and retinal biomarker measurements."
    )

# Research disclaimer
st.divider()

st.caption(
    "AMD Visual Acuity Predictor | Machine Learning Lab Project"
)

st.caption(
    "For academic and research purposes only. "
    "This application is not a clinical diagnostic tool."
)
