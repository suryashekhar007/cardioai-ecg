# ============================================================
# CARDIOAI - AI BASED ECG ABNORMALITY DETECTION SYSTEM
# Complete Streamlit Application
# ============================================================

import os
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import wfdb

from scipy.signal import butter, sosfiltfilt, find_peaks


# ============================================================
# LOCAL MODULE IMPORT FIX
# ============================================================

APP_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from report_genrator import generate_pdf_report

from database import (
    create_table,
    save_analysis,
    get_history
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

FEATURE_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "features.csv"
)

SIGNAL_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "signals"
)

MODEL_FILE = os.path.join(
    PROJECT_ROOT,
    "models",
    "logistic_regression.pkl"
)

SCALER_FILE = os.path.join(
    PROJECT_ROOT,
    "models",
    "scaler.pkl"
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CardioAI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM UI / CSS
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1350px;
    }

    h1 {
        font-weight: 800;
        letter-spacing: -1px;
    }

    h2, h3 {
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E6EAF0;
        padding: 18px;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.05);
    }

    div[data-testid="stMetricLabel"] {
        font-weight: 600;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid #E6EAF0;
    }

    .stButton > button {
        width: 100%;
        border-radius: 10px;
        min-height: 42px;
        font-weight: 600;
    }

    .stDownloadButton > button {
        width: 100%;
        border-radius: 10px;
        min-height: 42px;
        font-weight: 600;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #E6EAF0;
        border-radius: 12px;
        overflow: hidden;
    }

    .hero-card {
        padding: 24px 28px;
        border-radius: 18px;
        background: linear-gradient(
            135deg,
            #fff5f5 0%,
            #ffffff 55%,
            #f5f8ff 100%
        );
        border: 1px solid #ECEFF4;
        margin-bottom: 20px;
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 4px;
    }

    .hero-subtitle {
        font-size: 1rem;
        color: #606A78;
        margin-bottom: 0;
    }

    .section-card {
        background: white;
        border: 1px solid #E6EAF0;
        border-radius: 14px;
        padding: 18px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">
            ❤️ CardioAI
        </div>
        <div class="hero-subtitle">
            AI-Based ECG Abnormality Detection &amp;
            Explainable ECG Analysis System
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    "12-lead ECG analysis using signal processing, "
    "machine learning, deep learning and Explainable AI."
)


# ============================================================
# FEATURE LIST
# ============================================================

FEATURE_COLUMNS = [
    "heart_rate",
    "mean_rr",
    "std_rr",
    "rmssd",
    "r_peak_count",
    "max_amplitude",
    "min_amplitude",
    "peak_to_peak",
    "mean_absolute_amplitude"
]


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_ml_model():

    model = joblib.load(
        MODEL_FILE
    )

    scaler = joblib.load(
        SCALER_FILE
    )

    return model, scaler


try:

    model, scaler = load_ml_model()

except Exception as error:

    st.error(
        f"Unable to load ML model: {error}"
    )

    st.stop()


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

try:

    create_table()

except Exception as error:

    st.error(
        f"Database initialization failed: {error}"
    )

    st.stop()


# ============================================================
# LOAD FEATURE DATA
# ============================================================

@st.cache_data
def load_feature_data():

    return pd.read_csv(
        FEATURE_FILE
    )


try:

    df = load_feature_data()

except Exception as error:

    st.error(
        f"Unable to load feature dataset: {error}"
    )

    st.stop()


# ============================================================
# ECG PREPROCESSING
# ============================================================

def preprocess_ecg(signal, fs):

    signal = np.asarray(
        signal,
        dtype=np.float64
    )

    if signal.ndim != 2:

        raise ValueError(
            "ECG signal must be two-dimensional."
        )

    if signal.shape[1] != 12:

        raise ValueError(
            f"Expected 12 ECG leads but found "
            f"{signal.shape[1]}."
        )

    if fs != 100:

        raise ValueError(
            f"This prototype expects a 100 Hz ECG. "
            f"Uploaded ECG is {fs} Hz."
        )

    if signal.shape[0] != 1000:

        raise ValueError(
            f"This prototype expects 1000 samples. "
            f"Found {signal.shape[0]} samples."
        )

    if np.isnan(signal).any():

        raise ValueError(
            "ECG contains missing values."
        )

    if np.isinf(signal).any():

        raise ValueError(
            "ECG contains infinite values."
        )

    # Bandpass filtering
    sos = butter(
        4,
        [0.5, 40],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    filtered = sosfiltfilt(
        sos,
        signal,
        axis=0
    )

    # Lead-wise normalization
    mean = np.mean(
        filtered,
        axis=0
    )

    std = np.std(
        filtered,
        axis=0
    )

    std[std == 0] = 1

    normalized = (
        filtered - mean
    ) / std

    return normalized


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(signal, fs=100):

    # Lead II
    lead = signal[:, 1]

    peaks, _ = find_peaks(
        lead,
        distance=int(0.4 * fs),
        prominence=0.5
    )

    rr = np.diff(peaks) / fs

    if len(rr) > 0:

        mean_rr = float(
            np.mean(rr)
        )

        std_rr = float(
            np.std(rr)
        )

        if mean_rr > 0:

            heart_rate = float(
                60 / mean_rr
            )

        else:

            heart_rate = 0.0

    else:

        mean_rr = 0.0
        std_rr = 0.0
        heart_rate = 0.0

    if len(rr) > 1:

        rmssd = float(
            np.sqrt(
                np.mean(
                    np.diff(rr) ** 2
                )
            )
        )

    else:

        rmssd = 0.0

    return {

        "heart_rate":
            heart_rate,

        "mean_rr":
            mean_rr,

        "std_rr":
            std_rr,

        "rmssd":
            rmssd,

        "r_peak_count":
            int(len(peaks)),

        "max_amplitude":
            float(np.max(lead)),

        "min_amplitude":
            float(np.min(lead)),

        "peak_to_peak":
            float(
                np.max(lead)
                - np.min(lead)
            ),

        "mean_absolute_amplitude":
            float(
                np.mean(
                    np.abs(lead)
                )
            )
    }


# ============================================================
# SIGNAL QUALITY
# ============================================================

def assess_signal_quality(signal):

    issues = []

    if (
        np.isnan(signal).any()
        or np.isinf(signal).any()
    ):

        issues.append(
            "Invalid values detected."
        )

    lead_std = np.std(
        signal,
        axis=0
    )

    flat_leads = int(
        np.sum(
            lead_std < 0.05
        )
    )

    if flat_leads > 0:

        issues.append(
            f"{flat_leads} lead(s) appear nearly flat."
        )

    extreme_ratio = float(
        np.mean(
            np.abs(signal) > 8
        )
    )

    if extreme_ratio > 0.01:

        issues.append(
            "Unusually large amplitude values detected."
        )

    if len(issues) == 0:

        quality = "Good"

    elif len(issues) == 1:

        quality = "Warning"

    else:

        quality = "Poor"

    return quality, issues


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    "## ❤️ CardioAI"
)

st.sidebar.caption(
    "ECG Analysis Control Panel"
)

st.sidebar.divider()


analysis_mode = st.sidebar.radio(
    "Analysis Mode",
    [
        "Demo ECG",
        "Upload ECG"
    ],
    key="analysis_mode"
)


st.sidebar.divider()


show_history = st.sidebar.checkbox(
    "Show Analysis History",
    key="show_history"
)


# ============================================================
# COMMON VARIABLES
# ============================================================

signal = None
sample = None
record_name = None
actual_label = None
fs = 100

lead_names = [
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6"
]


# ============================================================
# DEMO ECG MODE
# ============================================================

if analysis_mode == "Demo ECG":

    st.sidebar.markdown(
        "### Demo Record"
    )

    ecg_id = st.sidebar.selectbox(
        "Select ECG ID",
        df["ecg_id"].tolist(),
        key="demo_ecg_id"
    )

    selected = df[
        df["ecg_id"] == ecg_id
    ].iloc[0]

    signal_path = os.path.join(
        SIGNAL_DIR,
        f"{int(ecg_id)}.npy"
    )

    if not os.path.exists(
        signal_path
    ):

        st.error(
            f"Processed ECG signal for "
            f"ECG {ecg_id} was not found."
        )

        st.stop()

    signal = np.load(
        signal_path
    )

    record_name = (
        f"ECG_{int(ecg_id)}"
    )

    actual_label = int(
        selected["label"]
    )

    sample = pd.DataFrame(
        [
            selected[
                FEATURE_COLUMNS
            ].values
        ],
        columns=FEATURE_COLUMNS
    )


# ============================================================
# UPLOAD ECG MODE
# ============================================================

else:

    st.sidebar.markdown(
        "### Upload ECG"
    )

    hea_file = st.sidebar.file_uploader(
        "Upload .hea file",
        type=["hea"],
        key="hea_upload"
    )

    dat_file = st.sidebar.file_uploader(
        "Upload .dat file",
        type=["dat"],
        key="dat_upload"
    )

    if (
        hea_file is None
        or dat_file is None
    ):

        st.info(
            "Upload both the `.hea` and `.dat` "
            "files of the same ECG record."
        )

        st.stop()


    hea_base = os.path.splitext(
        hea_file.name
    )[0]

    dat_base = os.path.splitext(
        dat_file.name
    )[0]


    if hea_base != dat_base:

        st.error(
            "The .hea and .dat filenames do not match."
        )

        st.stop()


    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            hea_path = os.path.join(
                temp_dir,
                hea_file.name
            )

            dat_path = os.path.join(
                temp_dir,
                dat_file.name
            )


            with open(
                hea_path,
                "wb"
            ) as file:

                file.write(
                    hea_file.getbuffer()
                )


            with open(
                dat_path,
                "wb"
            ) as file:

                file.write(
                    dat_file.getbuffer()
                )


            record_path = os.path.join(
                temp_dir,
                hea_base
            )


            record = wfdb.rdrecord(
                record_path
            )


            raw_signal = record.p_signal

            fs = record.fs


            if (
                record.sig_name
                and len(record.sig_name) == 12
            ):

                lead_names = list(
                    record.sig_name
                )


            signal = preprocess_ecg(
                raw_signal,
                fs
            )


            uploaded_features = (
                extract_features(
                    signal,
                    fs
                )
            )


            sample = pd.DataFrame(
                [uploaded_features],
                columns=FEATURE_COLUMNS
            )


            record_name = hea_base


    except Exception as error:

        st.error(
            f"Unable to process ECG: {error}"
        )

        st.stop()


# ============================================================
# BASIC VALIDATION
# ============================================================

if signal is None or sample is None:

    st.error(
        "ECG could not be prepared."
    )

    st.stop()


# ============================================================
# SIGNAL QUALITY
# ============================================================

quality, quality_issues = (
    assess_signal_quality(
        signal
    )
)


if quality == "Poor":

    st.error(
        "Poor ECG signal quality detected."
    )

    for issue in quality_issues:

        st.write(
            f"• {issue}"
        )

    st.stop()


# ============================================================
# MODEL PREDICTION
# ============================================================

try:

    sample_scaled = scaler.transform(
        sample
    )

except Exception as error:

    st.error(
        f"Feature scaling failed: {error}"
    )

    st.stop()


prediction = int(
    model.predict(
        sample_scaled
    )[0]
)


probability = model.predict_proba(
    sample_scaled
)[0]


normal_probability = float(
    probability[0] * 100
)

abnormal_probability = float(
    probability[1] * 100
)


prediction_text = (
    "Abnormal"
    if prediction == 1
    else "Normal"
)


confidence = max(
    normal_probability,
    abnormal_probability
)


# ============================================================
# ANALYSIS OVERVIEW
# ============================================================

st.subheader(
    "Analysis Overview"
)


overview1, overview2, overview3, overview4 = (
    st.columns(4)
)


with overview1:

    st.metric(
        "ECG Record",
        record_name
    )


with overview2:

    st.metric(
        "Signal Quality",
        quality
    )


with overview3:

    if prediction == 0:

        st.success(
            "NORMAL"
        )

    else:

        st.error(
            "ABNORMAL"
        )


with overview4:

    st.metric(
        "Model Confidence",
        f"{confidence:.1f}%"
    )


# Signal quality information

if quality == "Good":

    st.success(
        "ECG signal passed the basic quality checks."
    )

else:

    st.warning(
        "ECG passed with signal-quality warnings."
    )


if quality_issues:

    with st.expander(
        "View Signal Quality Details"
    ):

        for issue in quality_issues:

            st.write(
                f"• {issue}"
            )


# ============================================================
# ECG WAVEFORM
# ============================================================

st.divider()

st.subheader(
    "ECG Waveform"
)


wave_col1, wave_col2 = st.columns(
    [3, 1]
)


with wave_col2:

    selected_lead = st.selectbox(
        "ECG Lead",
        lead_names,
        index=1,
        key="waveform_lead"
    )


lead_index = lead_names.index(
    selected_lead
)


time = np.arange(
    signal.shape[0]
) / float(fs)


fig_waveform, ax_waveform = plt.subplots(
    figsize=(12, 4)
)


ax_waveform.plot(
    time,
    signal[:, lead_index]
)


ax_waveform.set_title(
    f"{record_name} — Lead {selected_lead}"
)

ax_waveform.set_xlabel(
    "Time (seconds)"
)

ax_waveform.set_ylabel(
    "Normalized amplitude"
)

ax_waveform.grid(
    True,
    alpha=0.25
)


plt.tight_layout()


with wave_col1:

    st.pyplot(
        fig_waveform,
        use_container_width=True
    )


plt.close(
    fig_waveform
)


# ============================================================
# PROBABILITY CARDS
# ============================================================

prob1, prob2 = st.columns(2)


with prob1:

    st.metric(
        "Normal Probability",
        f"{normal_probability:.2f}%"
    )


with prob2:

    st.metric(
        "Abnormal Probability",
        f"{abnormal_probability:.2f}%"
    )


# ============================================================
# ACTUAL LABEL FOR DEMO MODE
# ============================================================

if actual_label is not None:

    actual_text = (
        "Abnormal"
        if actual_label == 1
        else "Normal"
    )


    if actual_label == prediction:

        st.success(
            f"Dataset Label: {actual_text} | "
            f"Model Prediction: {prediction_text}"
        )

    else:

        st.warning(
            f"Dataset Label: {actual_text} | "
            f"Model Prediction: {prediction_text} | "
            f"Prediction differs from dataset label."
        )


# ============================================================
# FEATURE TABLE
# ============================================================

feature_display = pd.DataFrame({

    "Feature":
        FEATURE_COLUMNS,

    "Value":
        sample.iloc[0].values
})


# ============================================================
# EXPLAINABLE AI
# ============================================================

coefficients = model.coef_[0]


contributions = (
    coefficients
    * sample_scaled[0]
)


explanation = pd.DataFrame({

    "Feature":
        FEATURE_COLUMNS,

    "Contribution":
        contributions
})


explanation[
    "Absolute Contribution"
] = np.abs(
    explanation[
        "Contribution"
    ]
)


explanation = explanation.sort_values(
    "Absolute Contribution",
    ascending=False
)


top_features = explanation.head(8)


fig_xai, ax_xai = plt.subplots(
    figsize=(8, 5)
)


ax_xai.barh(
    top_features["Feature"],
    top_features["Contribution"]
)


ax_xai.axvline(
    x=0,
    linewidth=1
)


ax_xai.set_xlabel(
    "Contribution to Abnormal Prediction"
)


ax_xai.set_title(
    "Feature Contribution Analysis"
)


ax_xai.invert_yaxis()


plt.tight_layout()


# ============================================================
# FEATURES + XAI TWO COLUMN LAYOUT
# ============================================================

st.divider()


feature_col, xai_col = st.columns(
    [1, 1.3]
)


with feature_col:

    st.subheader(
        "Extracted ECG Features"
    )

    st.dataframe(
        feature_display,
        use_container_width=True,
        hide_index=True
    )


with xai_col:

    st.subheader(
        "Explainable AI"
    )

    st.pyplot(
        fig_xai,
        use_container_width=True
    )


plt.close(
    fig_xai
)


st.caption(
    "Positive contribution values push the model toward "
    "the Abnormal class. Negative values push the model "
    "toward the Normal class. These values explain model "
    "behavior and do not represent clinical causation."
)


# ============================================================
# TOP FEATURES
# ============================================================

with st.expander(
    "View Most Influential Features"
):

    st.dataframe(
        explanation[
            [
                "Feature",
                "Contribution"
            ]
        ].head(5),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# FEATURE DICTIONARY
# ============================================================

feature_dict = {

    feature:
        sample.iloc[0][feature]

    for feature
    in FEATURE_COLUMNS
}


# ============================================================
# REPORT TEXT
# ============================================================

report_lines = [

    "CARDIOAI - ECG ANALYSIS REPORT",

    "=" * 45,

    "",

    f"ECG Record: {record_name}",

    f"Signal Quality: {quality}",

    "",

    "AI ANALYSIS",

    "-" * 30,

    f"Prediction: {prediction_text}",

    f"Model Confidence: {confidence:.2f}%",

    f"Normal Probability: {normal_probability:.2f}%",

    f"Abnormal Probability: {abnormal_probability:.2f}%",

    "",

    "EXTRACTED FEATURES",

    "-" * 30
]


for feature in FEATURE_COLUMNS:

    value = float(
        sample.iloc[0][feature]
    )

    report_lines.append(
        f"{feature}: {value:.4f}"
    )


report_lines.extend([

    "",

    "MOST INFLUENTIAL FEATURES",

    "-" * 30
])


for _, row in explanation.head(5).iterrows():

    report_lines.append(

        f"{row['Feature']}: "
        f"{float(row['Contribution']):.4f}"

    )


report_lines.extend([

    "",

    "DISCLAIMER",

    "-" * 30,

    "Academic prototype only.",

    "This report is not a clinical diagnosis.",

    "It must not replace professional medical evaluation."
])


report_text = "\n".join(
    report_lines
)


# ============================================================
# PDF REPORT
# ============================================================

pdf_bytes = None


try:

    pdf_bytes = generate_pdf_report(

        record_name=record_name,

        quality=quality,

        prediction_text=prediction_text,

        normal_probability=normal_probability,

        abnormal_probability=abnormal_probability,

        feature_data=feature_dict,

        explanation_data=explanation
    )

except Exception as error:

    st.warning(
        f"PDF report unavailable: {error}"
    )


# ============================================================
# REPORTS AND ACTIONS
# ============================================================

st.divider()

st.subheader(
    "Reports & Actions"
)


action1, action2, action3 = st.columns(3)


with action1:

    st.download_button(

        label="📄 Download TXT Report",

        data=report_text,

        file_name=(
            f"{record_name}_ECG_report.txt"
        ),

        mime="text/plain",

        key="download_txt_report"
    )


with action2:

    if pdf_bytes is not None:

        st.download_button(

            label="📕 Download PDF Report",

            data=pdf_bytes,

            file_name=(
                f"{record_name}_ECG_report.pdf"
            ),

            mime="application/pdf",

            key="download_pdf_report"
        )

    else:

        st.button(
            "📕 PDF unavailable",
            disabled=True,
            key="pdf_unavailable"
        )


with action3:

    if st.button(

        "💾 Save Analysis",

        key="save_analysis_button"
    ):

        try:

            save_analysis(

                record_name=record_name,

                signal_quality=quality,

                prediction=prediction_text,

                normal_probability=
                    normal_probability,

                abnormal_probability=
                    abnormal_probability,

                features=feature_dict
            )


            st.success(
                "Analysis saved successfully."
            )


        except Exception as error:

            st.error(
                f"Unable to save analysis: {error}"
            )


# ============================================================
# ANALYSIS HISTORY
# ============================================================

if show_history:

    st.divider()

    st.subheader(
        "Previous ECG Analyses"
    )


    try:

        rows, columns = get_history()


        if len(rows) == 0:

            st.info(
                "No saved analyses yet."
            )


        else:

            history_df = pd.DataFrame(
                rows,
                columns=columns
            )


            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True
            )


    except Exception as error:

        st.error(
            f"Unable to load history: {error}"
        )


# ============================================================
# MODEL PERFORMANCE DATA
# ============================================================

model_results = pd.DataFrame({

    "Model": [

        "Logistic Regression",

        "SVM",

        "Random Forest",

        "1D CNN",

        "Weighted CNN",

        "CNN-LSTM"
    ],


    "Accuracy": [

        0.725,

        0.800,

        0.700,

        0.725,

        0.700,

        0.500
    ],


    "Precision": [

        0.5882,

        0.7143,

        0.6000,

        0.6667,

        1.0000,

        0.3125
    ],


    "Recall": [

        0.7143,

        0.7143,

        0.4286,

        0.4286,

        0.1429,

        0.3571
    ],


    "F1 Score": [

        0.6452,

        0.7143,

        0.5000,

        0.5217,

        0.2500,

        0.3333
    ]
})


display_results = (
    model_results.copy()
)


metric_columns = [

    "Accuracy",

    "Precision",

    "Recall",

    "F1 Score"
]


for column in metric_columns:

    display_results[column] = (

        display_results[column]

        * 100

    ).round(2)


# ============================================================
# MODEL COMPARISON GRAPH
# ============================================================

fig_model, ax_model = plt.subplots(
    figsize=(10, 5)
)


ax_model.bar(

    model_results["Model"],

    model_results["Accuracy"]
    * 100
)


ax_model.set_title(
    "ML and Deep Learning Model Accuracy Comparison"
)


ax_model.set_ylabel(
    "Accuracy (%)"
)


ax_model.set_ylim(
    0,
    100
)


ax_model.tick_params(
    axis="x",
    rotation=30
)


ax_model.grid(
    axis="y",
    alpha=0.25
)


plt.tight_layout()


# ============================================================
# MODEL COMPARISON EXPANDER
# ============================================================

st.divider()


with st.expander(
    "📊 View Model Performance Comparison"
):

    st.dataframe(

        display_results,

        use_container_width=True,

        hide_index=True
    )


    st.pyplot(

        fig_model,

        use_container_width=True
    )


    st.success(
        "Best Overall Accuracy: SVM — 80.00%"
    )


    st.info(
        "Traditional machine-learning models performed "
        "better than the deep-learning models in the "
        "current prototype. The limited dataset of "
        "200 ECG records restricts deep-learning "
        "generalization."
    )


plt.close(
    fig_model
)


# ============================================================
# MODEL INFORMATION
# ============================================================

with st.expander(
    "ℹ️ System Information"
):

    st.write(
        "**Prediction model:** Logistic Regression"
    )

    st.write(
        "**Input features:** 9"
    )

    st.write(
        "**ECG format:** 12-lead, 100 Hz, 10 seconds"
    )

    st.write(
        "**Explainability:** Logistic Regression "
        "feature contribution"
    )

    st.write(
        "**Dataset used in prototype:** 200 ECG records"
    )

    st.write(
        "**Best comparison accuracy:** SVM — 80%"
    )


# ============================================================
# DISCLAIMER
# ============================================================

st.divider()


st.warning(
    "⚠️ Academic Prototype: CardioAI is developed for "
    "educational and research demonstration purposes. "
    "Predictions, confidence values and feature explanations "
    "are not clinical diagnoses and must not replace "
    "evaluation by a qualified healthcare professional."
)