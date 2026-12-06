import csv
import os

labels_file = "data/processed/labels.csv"
base_dir = "data/raw/PTB-XL"

with open(labels_file, encoding="utf-8", newline="") as file:
    records = list(csv.DictReader(file))

complete = []
missing = []

for record in records:
    path = os.path.join(base_dir, record["filename_lr"])

    hea_exists = os.path.isfile(path + ".hea")
    dat_exists = os.path.isfile(path + ".dat")

    if hea_exists and dat_exists:
        complete.append(record["ecg_id"])
    else:
        missing.append({
            "ecg_id": record["ecg_id"],
            "hea": hea_exists,
            "dat": dat_exists
        })

print("Total selected records:", len(records))
print("Complete ECG records:", len(complete))
print("Incomplete ECG records:", len(missing))
print("Missing files:", missing)