import os
import numpy as np
import matplotlib.pyplot as plt
import wfdb

# Load one original ECG record
record_path = "data/raw/PTB-XL/records100/00000/00001_lr"

ecg = wfdb.rdrecord(record_path)
raw_signal = ecg.p_signal
sampling_rate = ecg.fs

# Load processed ECG
processed_path = "data/processed/signals/1.npy"

if not os.path.exists(processed_path):
    print("Processed file not found:", processed_path)
    print("Check the ECG ID and preprocessing output.")
    raise SystemExit

processed_signal = np.load(processed_path)

# Plot first lead
time = np.arange(raw_signal.shape[0]) / sampling_rate

plt.figure(figsize=(14, 8))

plt.subplot(2, 1, 1)
plt.plot(time, raw_signal[:, 0])
plt.title("Original ECG Signal - Lead I")
plt.ylabel("Amplitude (mV)")
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(time, processed_signal[:, 0])
plt.title("Preprocessed ECG Signal - Lead I")
plt.xlabel("Time (seconds)")
plt.ylabel("Normalized amplitude")
plt.grid()

plt.tight_layout()
plt.savefig("data/processed/ecg_comparison.png")
plt.show()

print("ECG visualization completed!")