"""
This module provides functions for assessing the performance of baseline error detection algorithms.
"""

import raha
import os
import pandas as pd

from agentic_error_detection.evaluation import evaluate_predictions, get_ground_truth
from agentic_error_detection.toolbox import (
    detect_iqr_outliers,
    detect_missing_values,
    detect_rare_values,
    detect_string_similarity,
    detect_type_violations,
)


def raha_baseline(
    name: str, path: str, clean_path: str, labeling_budget: int = 20
) -> dict:
    """
    Runs the Raha baseline on a given dataset and returns the evaluation metrics:
    - precision, recall, and F1 score.
    """

    dataset_dictionary = {
        "name": name,
        "path": path,
        "clean_path": clean_path,
    }

    detector = raha.detection.Detection()

    detector.LABELING_BUDGET = labeling_budget

    detector.SAVE_RESULTS = False

    previous_utf8 = os.environ.get("PYTHONUTF8")
    os.environ["PYTHONUTF8"] = "1"
    try:
        detections = detector.run(dataset_dictionary)
    finally:
        if previous_utf8 is None:
            os.environ.pop("PYTHONUTF8", None)
        else:
            os.environ["PYTHONUTF8"] = previous_utf8

    data = raha.dataset.Dataset(dataset_dictionary)

    precision, recall, f1 = data.get_data_cleaning_evaluation(detections)[:3]

    return {"precision": precision, "recall": recall, "f1": f1}


def _static_pipeline(df):
    detections = detect_missing_values(df)

    for column in df.columns:
        values = df[column].astype(str).str.strip()
        values = values[values != ""]

        if len(values) < 10:
            continue

        numeric = pd.to_numeric(values, errors="coerce")
        numeric_ratio = numeric.notna().mean()
        unique_count = values.nunique()
        unique_ratio = unique_count / len(values)

        identifier = (
            numeric_ratio >= 0.95
            and unique_ratio >= 0.95
            and numeric.dropna().mod(1).eq(0).mean() >= 0.95
        )

        if numeric_ratio >= 0.95:
            detections |= detect_type_violations(
                df,
                columns=[column],
                expected_type="numeric",
            )

            iqr = numeric.quantile(0.75) - numeric.quantile(0.25)

            if not identifier and numeric.nunique() >= 10 and iqr > 0:
                detections |= detect_iqr_outliers(
                    df,
                    columns=[column],
                    multiplier=1.5,
                )

        elif unique_count <= 50 and unique_ratio <= 0.1 and not identifier:
            detections |= detect_rare_values(
                df,
                columns=[column],
                threshold=0.01,
            )

            if values.str.len().median() <= 50:
                detections |= detect_string_similarity(
                    df,
                    columns=[column],
                    similarity_threshold=0.85,
                    max_frequency=0.01,
                )

    return detections


def static_baseline(dirty: pd.DataFrame, clean: pd.DataFrame) -> dict:
    detections = _static_pipeline(dirty)
    ground_truth = get_ground_truth(dirty, clean)
    return evaluate_predictions(detections, ground_truth)
