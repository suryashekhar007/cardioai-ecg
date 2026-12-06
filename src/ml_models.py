import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==============================
# LOAD DATASET
# ==============================

DATA_FILE = "data/processed/features.csv"

df = pd.read_csv(DATA_FILE)

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nClass distribution:")
print(df["label"].value_counts())


# ==============================
# FEATURES AND TARGET
# ==============================
X = df.drop(
    columns=[
        "ecg_id",
        "label",
        "lead1_std",
        "lead2_std",
        "lead3_std"
    ]
)

y = df["label"]

print("Final ML features:")
print(X.columns.tolist())
print("Number of features:", X.shape[1])


# IMPORTANT: SPLIT MUST COME AFTER X
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# IMPORTANT: SCALER AFTER SPLIT
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print(
    "Scaler trained on:",
    scaler.n_features_in_,
    "features"
)

# -----------------------------
# 5. DEFINE MODELS
# -----------------------------

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

    "SVM":
        SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced"
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        )
}


results = []


# -----------------------------
# 6. TRAIN MODELS
# -----------------------------

for name, model in models.items():

    print("\n")
    print("=" * 50)
    print(name)
    print("=" * 50)

    # Random Forest does not require scaling
    if name == "Random Forest":

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(
            X_test
        )

    else:

        model.fit(
            X_train_scaled,
            y_train
        )

        predictions = model.predict(
            X_test_scaled
        )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    results.append({

        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1

    })


# -----------------------------
# 7. MODEL COMPARISON
# -----------------------------

results_df = pd.DataFrame(results)

print("\n")
print("=" * 50)
print("MODEL COMPARISON")
print("=" * 50)

print(results_df)


# Save results

results_df.to_csv(
    "data/processed/ml_results.csv",
    index=False
)


# -----------------------------
# 8. SAVE SCALER
# -----------------------------

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("\nResults saved successfully!")


import os
import joblib

os.makedirs("models", exist_ok=True)

joblib.dump(
    models["Logistic Regression"],
    "models/logistic_regression.pkl"
)

joblib.dump(
    models["SVM"],
    "models/svm_model.pkl"
)

joblib.dump(
    models["Random Forest"],
    "models/random_forest.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)
joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print(
    "Scaler saved with",
    scaler.n_features_in_,
    "features"
)
print("Models saved successfully!")