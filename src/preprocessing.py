import os
import csv
import wfdb
import numpy as np
from scipy.signal import butter, filtfilt

LABELS_FILE = "data/processed/labels.csv"
BASE_DIR = "data/raw/PTB-XL"
OUTPUT_DIR = "data/processed/signals"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def preprocess_signal(signal, sampling_rate):
    # Remove baseline drift and high-frequency noise
    low = 0.5
    high = 40

    nyquist = sampling_rate / 2
    b, a = butter(4, [low / nyquist, high / nyquist],
                  btype="band")

    filtered = filtfilt(b, a, signal, axis=0)

    # Normalize each ECG lead
    mean = np.mean(filtered, axis=0)
    std = np.std(filtered, axis=0)

    normalized = (filtered - mean) / (std + 1e-8)

    return normalized


with open(LABELS_FILE, encoding="utf-8") as file:
    records = list(csv.DictReader(file))

success = 0
failed = []

for record in records:
    try:
        relative_path = record["filename_lr"]
        record_path = os.path.join(BASE_DIR, relative_path)

        ecg = wfdb.rdrecord(record_path)
        signal = ecg.p_signal

        processed = preprocess_signal(signal, ecg.fs)

        output_file = os.path.join(
            OUTPUT_DIR,
            f"{record['ecg_id']}.npy"
        )

        np.save(output_file, processed)
        success += 1

    except Exception as error:
        failed.append((record.get("ecg_id", "unknown"), str(error)))

print("Preprocessing completed!")
print("Successful records:", success)
print("Failed records:", len(failed))
print("Saved folder:", OUTPUT_DIR)

if failed:
    print("Failed record details:", failed[:5])