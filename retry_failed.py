import csv
import os
import time
import urllib.request

LABELS_FILE = "data/processed/labels.csv"
OUTPUT_DIR = "data/raw/PTB-XL"
BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"

failed_ids = {"71", "72"}

with open(LABELS_FILE, encoding="utf-8", newline="") as file:
    records = list(csv.DictReader(file))

for record in records:
    if record["ecg_id"] not in failed_ids:
        continue

    relative_path = record["filename_lr"]
    local_base = os.path.join(OUTPUT_DIR, relative_path)
    os.makedirs(os.path.dirname(local_base), exist_ok=True)

    print("Retrying ECG:", record["ecg_id"])

    for attempt in range(1, 4):
        try:
            for ext in (".hea", ".dat"):
                local_file = local_base + ext
                url = BASE_URL + relative_path + ext

                if not os.path.exists(local_file):
                    urllib.request.urlretrieve(url, local_file)

            print("Successfully downloaded:", record["ecg_id"])
            break

        except Exception as error:
            print("Attempt", attempt, "failed:", error)
            time.sleep(2)

    else:
        print("Still failed:", record["ecg_id"])

print("Retry process completed.")