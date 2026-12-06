import sqlite3
import os
from datetime import datetime


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATABASE_DIR = os.path.join(
    PROJECT_ROOT,
    "database"
)

os.makedirs(
    DATABASE_DIR,
    exist_ok=True
)

DATABASE_FILE = os.path.join(
    DATABASE_DIR,
    "ecg_history.db"
)


def get_connection():

    return sqlite3.connect(
        DATABASE_FILE
    )


def create_table():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analyses (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            record_name TEXT,

            analysis_time TEXT,

            signal_quality TEXT,

            prediction TEXT,

            normal_probability REAL,

            abnormal_probability REAL,

            heart_rate REAL,

            mean_rr REAL,

            std_rr REAL,

            rmssd REAL,

            r_peak_count INTEGER,

            peak_to_peak REAL
        )
    """)

    conn.commit()

    conn.close()


def save_analysis(
    record_name,
    signal_quality,
    prediction,
    normal_probability,
    abnormal_probability,
    features
):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO analyses (

            record_name,
            analysis_time,
            signal_quality,
            prediction,
            normal_probability,
            abnormal_probability,
            heart_rate,
            mean_rr,
            std_rr,
            rmssd,
            r_peak_count,
            peak_to_peak

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

    """, (

        record_name,

        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        signal_quality,

        prediction,

        normal_probability,

        abnormal_probability,

        float(
            features["heart_rate"]
        ),

        float(
            features["mean_rr"]
        ),

        float(
            features["std_rr"]
        ),

        float(
            features["rmssd"]
        ),

        int(
            features["r_peak_count"]
        ),

        float(
            features["peak_to_peak"]
        )
    ))

    conn.commit()

    conn.close()


def get_history():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *

        FROM analyses

        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    columns = [
        "ID",
        "ECG Record",
        "Analysis Time",
        "Signal Quality",
        "Prediction",
        "Normal Probability",
        "Abnormal Probability",
        "Heart Rate",
        "Mean RR",
        "STD RR",
        "RMSSD",
        "R Peak Count",
        "Peak-to-Peak"
    ]

    conn.close()

    return rows, columns