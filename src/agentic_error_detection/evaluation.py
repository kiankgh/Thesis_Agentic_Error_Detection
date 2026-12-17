"""
This module provides functions for assessing the performance of error detection algorithms.
"""

from collections import defaultdict
import re
import numpy as np
import pandas as pd
import warnings

import re
import pandas as pd


def _normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def align_clean_to_dirty(
    dirty: pd.DataFrame,
    clean: pd.DataFrame,
) -> pd.DataFrame:

    if dirty.shape != clean.shape:
        raise ValueError("Dirty and clean datasets must have the same shape.")

    dirty_normalized = [_normalize_column_name(c) for c in dirty.columns]
    clean_normalized = [_normalize_column_name(c) for c in clean.columns]

    if (
        len(set(dirty_normalized)) == len(dirty.columns)
        and len(set(clean_normalized)) == len(clean.columns)
        and set(dirty_normalized) == set(clean_normalized)
    ):
        clean_lookup = dict(zip(clean_normalized, clean.columns))
        ordered_columns = [clean_lookup[name] for name in dirty_normalized]
        clean_aligned = clean[ordered_columns].copy()

    else:
        warnings.warn(
            f"Column name alignment failed. on {dirty.columns.tolist()} "
            "Assuming identical column order. "
            "Verify this manually.",
            UserWarning,
        )
        clean_aligned = clean.copy()

    clean_aligned.columns = dirty.columns
    clean_aligned.index = dirty.index

    return clean_aligned


def get_ground_truth(dirty: pd.DataFrame, clean: pd.DataFrame) -> set:
    """
    Compares the dirty and clean datasets and returns a set of tuples indicating the locations of errors.
    """

    clean = align_clean_to_dirty(dirty, clean)

    if dirty.shape != clean.shape:
        raise ValueError("Dirty and clean datasets must have the same shape.")

    dirty_values = dirty.to_numpy()
    clean_values = clean.to_numpy()

    equal = (dirty_values == clean_values) | (
        pd.isna(dirty_values) & pd.isna(clean_values)
    )

    error_rows, error_cols = np.where(~equal)

    return {
        (dirty.index[row], dirty.columns[col])
        for row, col in zip(error_rows, error_cols)
    }


def evaluate_predictions(detections: set, ground_truth: set) -> dict:
    """
    Evaluates the predicted errors against the ground truth.
    Returns a dictionary with the evaluation metrics.
    """
    tp = len(detections & ground_truth)
    fp = len(detections - ground_truth)
    fn = len(ground_truth - detections)

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _preview_value(value, max_length: int = 160) -> str | None:
    """Return a compact, JSON-safe representation of one scalar cell value."""
    if value is None or value is pd.NA:
        return None
    try:
        if bool(pd.isna(value)):
            return None
    except (ValueError, TypeError):
        pass
    text = str(value)
    return text if len(text) <= max_length else text[: max_length - 1] + "…"


def _error_overview(
    cells: set,
    *,
    dirty: pd.DataFrame | None,
    clean: pd.DataFrame | None,
    step_results: list[dict] | None,
    max_examples: int,
    top_columns: int,
) -> dict:
    """Summarize erroneous cell locations without storing every individual cell."""
    if max_examples < 0 or top_columns < 0:
        raise ValueError("max_examples and top_columns must be non-negative.")
    if clean is not None and dirty is None:
        raise ValueError("A dirty DataFrame is required when clean is provided.")
    if dirty is not None and not dirty.index.is_unique:
        raise ValueError("Dirty DataFrame index must be unique for cell examples.")

    by_column = defaultdict(list)
    for row_index, column in cells:
        by_column[column].append(row_index)

    ordered_columns = sorted(
        by_column, key=lambda col: (-len(by_column[col]), str(col))
    )
    total = len(cells)
    breakdown = [
        {
            "column": str(col),
            "count": len(by_column[col]),
            "percentage": round(100 * len(by_column[col]) / total, 2),
        }
        for col in ordered_columns[:top_columns]
    ]

    for col in ordered_columns:
        by_column[col].sort(key=lambda idx: (type(idx).__name__, str(idx)))

    sample_cells = []
    position = 0
    while len(sample_cells) < min(total, max_examples):
        added = False
        for col in ordered_columns:
            if position < len(by_column[col]):
                sample_cells.append((by_column[col][position], col))
                added = True
                if len(sample_cells) >= max_examples:
                    break
        if not added:
            break
        position += 1

    examples = []
    for row_index, column in sample_cells:
        example = {
            "row_index": row_index.item() if hasattr(row_index, "item") else row_index,
            "column": str(column),
        }
        if dirty is not None:
            example["dirty_value"] = _preview_value(dirty.at[row_index, column])
        if clean is not None:
            example["reference_value"] = _preview_value(clean.at[row_index, column])
        if step_results is not None:
            example["flagged_by"] = sorted(
                {
                    step["detector"]
                    for step in step_results
                    if (row_index, column) in step["detections"]
                }
            )
        examples.append(example)

    return {
        "total": total,
        "by_column": breakdown,
        "examples": examples,
        "example_limit": max_examples,
        "columns_shown": len(breakdown),
        "total_affected_columns": len(by_column),
    }


def analyze_false_positives(
    detections: set,
    ground_truth: set,
    dirty: pd.DataFrame | None = None,
    *,
    step_results: list[dict] | None = None,
    max_examples: int = 10,
    top_columns: int = 10,
) -> dict:
    """Analyze falsely flagged cells, grouped by column, with example values.

    Optionally attribute example false positives to the detectors that flagged
    them. A flagged cell may appear in multiple detector steps but is counted
    only once in the overall analysis.
    """
    return _error_overview(
        detections - ground_truth,
        dirty=dirty,
        clean=None,
        step_results=step_results,
        max_examples=max_examples,
        top_columns=top_columns,
    )


def analyze_false_negatives(
    detections: set,
    ground_truth: set,
    dirty: pd.DataFrame | None = None,
    clean: pd.DataFrame | None = None,
    *,
    max_examples: int = 10,
    top_columns: int = 10,
) -> dict:
    """Analyze missed cells and optionally show dirty vs. clean cell values.

    Column alignment follows get_ground_truth: match normalized names when
    possible, otherwise assume a manually verified positional alignment.
    """
    aligned_clean = (
        align_clean_to_dirty(dirty, clean)
        if clean is not None and dirty is not None
        else clean
    )
    return _error_overview(
        ground_truth - detections,
        dirty=dirty,
        clean=aligned_clean,
        step_results=None,
        max_examples=max_examples,
        top_columns=top_columns,
    )
