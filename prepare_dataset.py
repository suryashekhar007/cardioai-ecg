import ast
import csv
import os

metadata_path = "data/raw/PTB-XL/ptbxl_database.csv"
output_path = "data/processed/labels.csv"

os.makedirs("data/processed", exist_ok=True)

selected = []
seen = set()

with open(metadata_path, "r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        codes = ast.literal_eval(row["scp_codes"])

        if not codes:
            continue

        has_normal = "NORM" in codes
        has_other = any(
            code != "NORM" and score > 0
            for code, score in codes.items()
        )

        if has_normal and not has_other:
            label = 0
        elif has_other and not has_normal:
            label = 1
        else:
            continue

        selected.append({
            "ecg_id": row["ecg_id"],
            "filename_lr": row["filename_lr"],
            "label": label
        })

        seen.add(row["filename_lr"])

        if len(selected) >= 200:
            break

with open(output_path, "w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["ecg_id", "filename_lr", "label"]
    )
    writer.writeheader()
    writer.writerows(selected)

print("Dataset label preparation complete.")
print("Selected records:", len(selected))
print("Normal records:", sum(x["label"] == 0 for x in selected))
print("Non-normal records:", sum(x["label"] == 1 for x in selected))
print("Saved to:", output_path)