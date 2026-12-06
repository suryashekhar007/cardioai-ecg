import os
import csv
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

LABELS_FILE = "data/processed/labels.csv"
SIGNAL_DIR = "data/processed/signals"
OUTPUT_FILE = "data/processed/features.csv"

FS = 100


def extract_features(signal):

    # Lead II
    lead = signal[:, 1]

    # R peak detection
    peaks, _ = find_peaks(
        lead,
        distance=int(0.4 * FS),
        prominence=0.5
    )

    rr = np.diff(peaks) / FS

    if len(rr) > 0:

        mean_rr = np.mean(rr)
        std_rr = np.std(rr)

        heart_rate = 60 / mean_rr

        if len(rr) > 1:
            rmssd = np.sqrt(
                np.mean(np.diff(rr) ** 2)
            )
        else:
            rmssd = 0

    else:

        mean_rr = 0
        std_rr = 0
        heart_rate = 0
        rmssd = 0


    features = {

        "heart_rate": heart_rate,

        "mean_rr": mean_rr,

        "std_rr": std_rr,

        "rmssd": rmssd,

        "r_peak_count": len(peaks),

        "max_amplitude": np.max(lead),

        "min_amplitude": np.min(lead),

        "peak_to_peak":
            np.max(lead) - np.min(lead),

        "mean_absolute_amplitude":
            np.mean(np.abs(lead)),

        "lead1_std":
            np.std(signal[:, 0]),

        "lead2_std":
            np.std(signal[:, 1]),

        "lead3_std":
            np.std(signal[:, 2])
    }

    return features


# Load labels

with open(
    LABELS_FILE,
    encoding="utf-8",
    newline=""
) as file:

    records = list(
        csv.DictReader(file)
    )


rows = []
missing = []


for record in records:

    ecg_id = record["ecg_id"]

    signal_path = os.path.join(
        SIGNAL_DIR,
        f"{ecg_id}.npy"
    )

    if not os.path.exists(signal_path):

        missing.append(ecg_id)
        continue


    signal = np.load(signal_path)

    features = extract_features(signal)

    features["ecg_id"] = int(ecg_id)

    features["label"] = int(
        record["label"]
    )

    rows.append(features)


df = pd.DataFrame(rows)


# Put ID first and label last

columns = [

    "ecg_id",

    "heart_rate",

    "mean_rr",

    "std_rr",

    "rmssd",

    "r_peak_count",

    "max_amplitude",

    "min_amplitude",

    "peak_to_peak",

    "mean_absolute_amplitude",

    "lead1_std",

    "lead2_std",

    "lead3_std",

    "label"
]


df = df[columns]


df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nImproved feature extraction completed!")

print(
    "Records processed:",
    len(df)
)

print(
    "Missing records:",
    len(missing)
)

print("\nFeature columns:")

print(
    df.columns.tolist()
)

print("\nClass distribution:")

print(
    df["label"].value_counts()
)

print("\nFirst five rows:")

print(
    df.head()
)