import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    BatchNormalization,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)


# ==================================
# SETTINGS
# ==================================

LABEL_FILE = "data/processed/labels.csv"

SIGNAL_DIR = "data/processed/signals"

MODEL_PATH = "models/cnn_lstm_model.keras"

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)


# ==================================
# LOAD ECG DATA
# ==================================

labels = pd.read_csv(LABEL_FILE)

X = []
y = []


for _, row in labels.iterrows():

    ecg_id = int(row["ecg_id"])

    path = os.path.join(
        SIGNAL_DIR,
        f"{ecg_id}.npy"
    )

    if not os.path.exists(path):
        continue

    signal = np.load(path)

    if signal.shape != (1000, 12):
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


print("Dataset loaded")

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


# ==================================
# TRAIN TEST SPLIT
# ==================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print(
    "Training:",
    len(X_train)
)

print(
    "Testing:",
    len(X_test)
)


# ==================================
# CNN-LSTM MODEL
# ==================================

model = Sequential([

    tf.keras.Input(
        shape=(1000, 12)
    ),


    Conv1D(
        32,
        7,
        activation="relu",
        padding="same"
    ),

    BatchNormalization(),

    MaxPooling1D(2),


    Conv1D(
        64,
        5,
        activation="relu",
        padding="same"
    ),

    BatchNormalization(),

    MaxPooling1D(2),


    Conv1D(
        64,
        3,
        activation="relu",
        padding="same"
    ),

    BatchNormalization(),

    MaxPooling1D(2),


    # Temporal modelling
    LSTM(
        64,
        return_sequences=False
    ),


    Dense(
        32,
        activation="relu"
    ),

    Dropout(0.4),


    Dense(
        1,
        activation="sigmoid"
    )
])


# ==================================
# COMPILE
# ==================================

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


# ==================================
# CALLBACKS
# ==================================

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


# ==================================
# TRAIN
# ==================================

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


# ==================================
# PREDICTION
# ==================================

probabilities = model.predict(
    X_test
).ravel()


predictions = (
    probabilities >= 0.5
).astype(int)


# ==================================
# RESULTS
# ==================================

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


print("\n==============================")
print("CNN-LSTM TEST RESULTS")
print("==============================")


print(
    "Accuracy:",
    round(accuracy, 4)
)

print(
    "Precision:",
    round(precision, 4)
)

print(
    "Recall:",
    round(recall, 4)
)

print(
    "F1:",
    round(f1, 4)
)


cm = confusion_matrix(
    y_test,
    predictions
)


print("\nConfusion Matrix:")

print(cm)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        digits=4,
        zero_division=0
    )
)


# ==================================
# ACCURACY GRAPH
# ==================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title(
    "CNN-LSTM Training and Validation Accuracy"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "reports/cnn_lstm_accuracy.png",
    dpi=300
)

plt.close()


# ==================================
# LOSS GRAPH
# ==================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "CNN-LSTM Training and Validation Loss"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "reports/cnn_lstm_loss.png",
    dpi=300
)

plt.close()


# ==================================
# CONFUSION MATRIX IMAGE
# ==================================

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=[
        "Normal",
        "Abnormal"
    ]
)

disp.plot()

plt.title(
    "CNN-LSTM Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "reports/cnn_lstm_confusion_matrix.png",
    dpi=300
)

plt.close()


print(
    "\nCNN-LSTM model saved to:",
    MODEL_PATH
)

print(
    "CNN-LSTM graphs saved to reports/"
)