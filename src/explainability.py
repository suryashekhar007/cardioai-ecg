import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ==================================
# PATHS
# ==================================

FEATURE_FILE = "data/processed/features.csv"

MODEL_FILE = "models/logistic_regression.pkl"

SCALER_FILE = "models/scaler.pkl"

REPORT_DIR = "reports"

os.makedirs(REPORT_DIR, exist_ok=True)


# ==================================
# LOAD DATA
# ==================================

df = pd.read_csv(FEATURE_FILE)

model = joblib.load(MODEL_FILE)

scaler = joblib.load(SCALER_FILE)


# Same features used during ML training
feature_columns = [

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


X = df[feature_columns]

y = df["label"]


# ==================================
# SELECT ONE ECG
# ==================================

sample_index = 0

sample = X.iloc[[sample_index]]

actual_label = int(
    y.iloc[sample_index]
)

ecg_id = int(
    df.iloc[sample_index]["ecg_id"]
)


# ==================================
# SCALE SAMPLE
# ==================================

sample_scaled = scaler.transform(
    sample
)


# ==================================
# PREDICTION
# ==================================

prediction = model.predict(
    sample_scaled
)[0]

probability = model.predict_proba(
    sample_scaled
)[0]


normal_probability = probability[0]

abnormal_probability = probability[1]


print("\n==============================")
print("ECG EXPLAINABILITY")
print("==============================")

print("ECG ID:", ecg_id)

print(
    "Actual:",
    "Abnormal" if actual_label == 1 else "Normal"
)

print(
    "Prediction:",
    "Abnormal" if prediction == 1 else "Normal"
)

print(
    "Normal Probability:",
    round(normal_probability * 100, 2),
    "%"
)

print(
    "Abnormal Probability:",
    round(abnormal_probability * 100, 2),
    "%"
)


# ==================================
# FEATURE CONTRIBUTION
# ==================================

coefficients = model.coef_[0]

scaled_values = sample_scaled[0]

contributions = (
    coefficients * scaled_values
)


explanation = pd.DataFrame({

    "Feature":
        feature_columns,

    "Value":
        sample.iloc[0].values,

    "Contribution":
        contributions

})


explanation["Absolute Contribution"] = (
    np.abs(
        explanation["Contribution"]
    )
)


explanation = explanation.sort_values(
    "Absolute Contribution",
    ascending=False
)


print("\nMost Important Features:")

print(
    explanation[
        [
            "Feature",
            "Value",
            "Contribution"
        ]
    ].head(5)
)


# ==================================
# SAVE EXPLANATION
# ==================================

output_csv = (
    f"{REPORT_DIR}/"
    f"explanation_ecg_{ecg_id}.csv"
)

explanation.to_csv(
    output_csv,
    index=False
)


# ==================================
# PLOT CONTRIBUTIONS
# ==================================

plot_data = explanation.head(8)

plt.figure(
    figsize=(10, 6)
)

plt.barh(
    plot_data["Feature"],
    plot_data["Contribution"]
)

plt.axvline(
    0,
    linewidth=1
)

plt.xlabel(
    "Contribution to Abnormal Prediction"
)

plt.ylabel(
    "ECG Feature"
)

plt.title(
    f"ECG {ecg_id} - Model Explanation"
)

plt.gca().invert_yaxis()

plt.tight_layout()


output_plot = (
    f"{REPORT_DIR}/"
    f"explanation_ecg_{ecg_id}.png"
)

plt.savefig(
    output_plot,
    dpi=300
)

plt.show()


print(
    "\nExplanation CSV saved to:",
    output_csv
)

print(
    "Explanation graph saved to:",
    output_plot
)