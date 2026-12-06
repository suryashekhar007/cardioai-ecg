from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


def generate_pdf_report(
    record_name,
    quality,
    prediction_text,
    normal_probability,
    abnormal_probability,
    feature_data,
    explanation_data
):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm
    )

    styles = getSampleStyleSheet()

    story = []

    # Title
    story.append(
        Paragraph(
            "AI-Based ECG Abnormality Detection",
            styles["Title"]
        )
    )

    story.append(
        Spacer(1, 12)
    )

    story.append(
        Paragraph(
            "ECG Analysis Report",
            styles["Heading2"]
        )
    )

    story.append(
        Spacer(1, 12)
    )

    # Basic information
    info_data = [
        ["ECG Record", str(record_name)],
        ["Signal Quality", str(quality)],
        ["Prediction", str(prediction_text)],
        [
            "Normal Probability",
            f"{normal_probability:.2f}%"
        ],
        [
            "Abnormal Probability",
            f"{abnormal_probability:.2f}%"
        ]
    ]

    info_table = Table(
        info_data,
        colWidths=[
            6 * cm,
            10 * cm
        ]
    )

    info_table.setStyle(
        TableStyle([
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.lightgrey
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                6
            )
        ])
    )

    story.append(info_table)

    story.append(
        Spacer(1, 20)
    )

    # Features
    story.append(
        Paragraph(
            "Extracted ECG Features",
            styles["Heading2"]
        )
    )

    story.append(
        Spacer(1, 8)
    )

    feature_rows = [
        ["Feature", "Value"]
    ]

    for feature, value in feature_data.items():

        feature_rows.append([
            str(feature),
            f"{float(value):.4f}"
        ])

    feature_table = Table(
        feature_rows,
        colWidths=[
            10 * cm,
            6 * cm
        ]
    )

    feature_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightgrey
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                5
            )
        ])
    )

    story.append(feature_table)

    story.append(
        Spacer(1, 20)
    )

    # XAI
    story.append(
        Paragraph(
            "Explainable AI - Most Influential Features",
            styles["Heading2"]
        )
    )

    story.append(
        Spacer(1, 8)
    )

    explanation_rows = [
        [
            "Feature",
            "Contribution"
        ]
    ]

    for _, row in explanation_data.head(5).iterrows():

        explanation_rows.append([
            str(row["Feature"]),
            f"{float(row['Contribution']):.4f}"
        ])

    explanation_table = Table(
        explanation_rows,
        colWidths=[
            10 * cm,
            6 * cm
        ]
    )

    explanation_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightgrey
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                5
            )
        ])
    )

    story.append(
        explanation_table
    )

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "<b>Interpretation note:</b> "
            "Positive contribution values push the "
            "machine-learning model toward the Abnormal "
            "class, while negative values push it toward "
            "the Normal class.",
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "<b>Disclaimer:</b> This report was generated "
            "by an academic prototype. The prediction and "
            "feature-contribution values are not a clinical "
            "diagnosis and must not replace evaluation by "
            "a qualified healthcare professional.",
            styles["BodyText"]
        )
    )

    document.build(
        story
    )

    buffer.seek(0)

    return buffer.getvalue()