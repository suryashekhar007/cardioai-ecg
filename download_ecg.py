import csv
import os
import urllib.request
from urllib.error import URLError, HTTPError

LABELS_FILE = "data/processed/labels.csv"
OUTPUT_DIR = "data/raw/PTB-XL"
BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(LABELS_FILE, "r", encoding="utf-8", newline="") as file:
    records = list(csv.DictReader(file))

success = 0
failed = []

for i, record in enumerate(records, start=1):
    relative_path = record["filename_lr"]
    local_base = os.path.join(OUTPUT_DIR, relative_path)
    os.makedirs(os.path.dirname(local_base), exist_ok=True)

    try:
        for extension in (".hea", ".dat"):
            local_file = local_base + extension
            url = BASE_URL + relative_path + extension

            if not os.path.exists(local_file):
                urllib.request.urlretrieve(url, local_file)

        success += 1
        print(f"[{i}/{len(records)}] Downloaded ECG {record['ecg_id']}")

    except (HTTPError, URLError, OSError) as error:
        failed.append(record["ecg_id"])
        print(f"[{i}/{len(records)}] Failed ECG {record['ecg_id']}: {error}")

print("\nDownload process finished.")
print("Successful records:", success)
print("Failed records:", len(failed))

if failed:
    print("Failed ECG IDs:", failed)