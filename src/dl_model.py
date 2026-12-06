import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    BatchNormalization,
    GlobalAveragePooling1D,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)


# ----------------------------------
# SETTINGS
# ----------------------------------

LABEL_FILE = "data/processed/labels.csv"
SIGNAL_DIR = "data/processed/signals"

MODEL_PATH = "models/cnn_weighted_model.keras"

os.makedirs("models", exist_ok=True)


# ----------------------------------
# LOAD LABELS
# ----------------------------------

labels = pd.read_csv(LABEL_FILE)

X = []
y = []


for _, row in labels.iterrows():

    ecg_id = int(row["ecg_id"])

    signal_path = os.path.join(
        SIGNAL_DIR,
        f"{ecg_id}.npy"
    )

    if not os.path.exists(signal_path):
        print("Missing:", ecg_id)
        continue

    signal = np.load(signal_path)

    # Safety check
    if signal.shape != (1000, 12):
        print(
            "Skipping unexpected shape:",
            ecg_id,
            signal.shape
        )
        continue

    X.append(signal)

    y.append(
        int(row["label"])
    )


X = np.array(
    X,
    dtype=np.float32
)

y = np.array(
    y,
    dtype=np.int32
)


print("\nDataset prepared")

print("X shape:", X.shape)
print("y shape:", y.shape)

print(
    "Normal:",
    np.sum(y == 0)
)

print(
    "Abnormal:",
    np.sum(y == 1)
)


# ----------------------------------
# TRAIN / TEST SPLIT
# ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
# ==================================
# CLASS WEIGHTS
# ==================================

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = {
    0: class_weights_array[0],
    1: class_weights_array[1]
}

print("\nClass Weights:")
print(class_weights)


print(
    "\nTraining ECGs:",
    len(X_train)
)

print(
    "Testing ECGs:",
    len(X_test)
)


# ----------------------------------
# BUILD 1D CNN
# ----------------------------------

model = Sequential([

    tf.keras.Input(
        shape=(1000, 12)
    ),

    Conv1D(
        32,
        kernel_size=7,
        activation="relu",
        padding="same"
    ),

    BatchNormalization(),

    MaxPooling1D(
        pool_size=2
    ),


    Conv1D(
        64,
        kernel_size=5,
        activation="relu",
        padding="same"
    ),

    BatchNormalization(),

    MaxPooling1D(
        pool_size=2
    ),


    Conv1D(
        128,
        kernel_size=3,
        activation="relu",
        padding="same"
    ),

    BatchNormalization(),

    GlobalAveragePooling1D(),


    Dense(
        64,
        activation="relu"
    ),

    Dropout(0.4),


    Dense(
        1,
        activation="sigmoid"
    )
])


# ----------------------------------
# COMPILE
# ----------------------------------

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(
            name="precision"
        ),
        tf.keras.metrics.Recall(
            name="recall"
        )
    ]
)


model.summary()


# ----------------------------------
# CALLBACKS
# ----------------------------------

early_stop = EarlyStopping(

    monitor="val_loss",

    patience=8,

    restore_best_weights=True
)


checkpoint = ModelCheckpoint(

    MODEL_PATH,

    monitor="val_loss",

    save_best_only=True
)


# ----------------------------------
# TRAIN
# ----------------------------------

history = model.fit(

    X_train,
    y_train,

    validation_split=0.20,

    epochs=50,

    batch_size=16,

    callbacks=[
        early_stop,
        checkpoint
    ],

    verbose=1
)
history = model.fit(
    X_train,
    y_train,
    validation_split=0.20,
    epochs=50,
    batch_size=16,
    class_weight=class_weights,

    callbacks=[
        early_stop,
        checkpoint
    ],
    verbose=1
)


# ==================================
# SAVE TRAINING GRAPHS
# ==================================

os.makedirs("reports", exist_ok=True)


# Accuracy graph

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("1D CNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "reports/cnn_weighted_accuracy.png",
    dpi=300
)

plt.close()


# Loss graph

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("1D CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "reports/cnn_weighted_loss.png",
    dpi=300
)

plt.close()

print("CNN training graphs saved successfully!")


# ----------------------------------
# TEST
# ----------------------------------

probabilities = model.predict(
    X_test
).ravel()


predictions = (
    probabilities >= 0.5
).astype(int)


accuracy = accuracy_score(
    y_test,
    predictions
)


print("\n==============================")
print("1D CNN TEST RESULTS")
print("==============================")


print(
    "Accuracy:",
    round(accuracy, 4)
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)
# ==================================
# SAVE CONFUSION MATRIX
# ==================================

cm = confusion_matrix(
    y_test,
    predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Normal",
        "Abnormal"
    ]
)

disp.plot()

plt.title(
    "1D CNN Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "reports/cnn_weighted_confusion_matrix.png",
    dpi=300
)

plt.close()

print(
    "CNN confusion matrix saved successfully!"
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        digits=4,
        zero_division=0
    )
)


print(
    "\nCNN model saved to:",
    MODEL_PATH
)
