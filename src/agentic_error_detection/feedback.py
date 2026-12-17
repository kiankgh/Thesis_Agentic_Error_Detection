"""
This module contains functionalities for selecting rows for user feedback,
labeling the selected rows based on ground truth, and summarizing the
feedback for further refinement of the detection plan.
"""

import random
import json
import math
from collections import defaultdict

import pandas as pd

from agentic_error_detection.evaluation import align_clean_to_dirty


def select_feedback_cells(
    df: pd.DataFrame,
    step_results: list[dict],
    sample_size: int = 50,
    random_state: int = 2026,
    excluded_cells: set[tuple] | None = None,
) -> list[tuple]:
    """
    Select diverse detected cells and random undetected cells.

    Sampling strategy:
    - 50% detected cells, prioritizing detector and column diversity.
    - 50% undetected cells, distributed across columns.
    - Redistribute the budget if either group is too small.
    - Exclude previously labeled cells when provided.
    """

    if sample_size < 0:
        raise ValueError("sample_size must be non-negative")

    if not df.index.is_unique or not df.columns.is_unique:
        raise ValueError("DataFrame indices and columns must be unique.")

    rng = random.Random(random_state)
    excluded = set() if excluded_cells is None else set(excluded_cells)

    row_positions = {row: i for i, row in enumerate(df.index)}
    column_positions = {col: i for i, col in enumerate(df.columns)}

    cell_coverage = defaultdict(set)

    for step in step_results:
        detector = step["detector"]

        for row, column in step["detections"]:
            if row not in row_positions or column not in column_positions:
                raise ValueError("step_results contains unknown cells.")

            cell = (row, column)

            if cell not in excluded:
                cell_coverage[cell].add((detector, column))

    marked_cells = sorted(
        cell_coverage,
        key=lambda cell: (
            row_positions[cell[0]],
            column_positions[cell[1]],
        ),
    )

    unmarked_by_column = defaultdict(list)

    for row in df.index:
        for column in df.columns:
            cell = (row, column)

            if cell not in cell_coverage and cell not in excluded:
                unmarked_by_column[column].append(cell)

    n_available_unmarked = sum(len(cells) for cells in unmarked_by_column.values())

    n_total = min(
        sample_size,
        len(marked_cells) + n_available_unmarked,
    )

    n_marked = min(n_total // 2, len(marked_cells))
    n_unmarked = min(n_total - n_total // 2, n_available_unmarked)

    remaining = n_total - n_marked - n_unmarked

    additional_marked = min(
        remaining,
        len(marked_cells) - n_marked,
    )

    n_marked += additional_marked
    remaining -= additional_marked

    n_unmarked += min(
        remaining,
        n_available_unmarked - n_unmarked,
    )

    candidates = marked_cells.copy()
    rng.shuffle(candidates)

    selected_marked = []
    covered = set()

    for _ in range(n_marked):
        best_cell = max(
            candidates,
            key=lambda cell: len(cell_coverage[cell] - covered),
        )

        selected_marked.append(best_cell)
        covered.update(cell_coverage[best_cell])
        candidates.remove(best_cell)

    for cells in unmarked_by_column.values():
        rng.shuffle(cells)

    columns = [column for column, cells in unmarked_by_column.items() if cells]
    rng.shuffle(columns)

    selected_unmarked = []

    while len(selected_unmarked) < n_unmarked:
        for column in columns:
            if unmarked_by_column[column]:
                selected_unmarked.append(unmarked_by_column[column].pop())

                if len(selected_unmarked) == n_unmarked:
                    break

    return selected_marked + selected_unmarked


def label_feedback_cells(
    dirty: pd.DataFrame,
    clean: pd.DataFrame,
    feedback_cells: list[tuple],
    detections: set,
    ground_truth: set,
    step_results: list[dict],
) -> pd.DataFrame:
    """Label selected cells using the ground truth."""

    if not dirty.index.is_unique or not dirty.columns.is_unique:
        raise ValueError("DataFrame indices and columns must be unique.")

    if len(feedback_cells) != len(set(feedback_cells)):
        raise ValueError("feedback_cells contains duplicates.")

    for row, column in feedback_cells:
        if row not in dirty.index or column not in dirty.columns:
            raise ValueError(f"Unknown cell: {(row, column)}")

    aligned_clean = align_clean_to_dirty(dirty, clean)

    selected_cells = set(feedback_cells)
    detectors_by_cell = defaultdict(set)

    for step in step_results:
        for cell in step["detections"]:
            if cell in selected_cells:
                detectors_by_cell[cell].add(step["detector"])

    records = []

    for row, column in feedback_cells:
        cell = (row, column)

        predicted_error = cell in detections
        actual_error = cell in ground_truth

        if predicted_error and actual_error:
            label = "TP"
        elif predicted_error and not actual_error:
            label = "FP"
        elif not predicted_error and actual_error:
            label = "FN"
        else:
            label = "TN"

        records.append(
            {
                "row": row,
                "column": column,
                "dirty_value": dirty.at[row, column],
                "clean_value": (
                    aligned_clean.at[row, column] if actual_error else None
                ),
                "is_error": actual_error,
                "label": label,
                "detectors": sorted(detectors_by_cell[cell]),
            }
        )

    return pd.DataFrame(
        records,
        columns=[
            "row",
            "column",
            "dirty_value",
            "clean_value",
            "is_error",
            "label",
            "detectors",
        ],
    )


def format_feedback_cells(
    feedback_labels: pd.DataFrame,
    dirty: pd.DataFrame,
    include_row_context: bool = False,
) -> str:
    """Format all labeled cells as compact JSON for the agent."""

    required_columns = {
        "row",
        "column",
        "dirty_value",
        "clean_value",
        "is_error",
        "label",
        "detectors",
    }

    if not required_columns.issubset(feedback_labels.columns):
        raise ValueError("feedback_labels is missing required columns.")

    def json_safe(value):
        """Convert pandas and numpy scalar values to JSON-safe values."""

        if value is None:
            return None

        try:
            if bool(pd.isna(value)):
                return None
        except (TypeError, ValueError):
            pass

        if hasattr(value, "item"):
            try:
                value = value.item()
            except (TypeError, ValueError):
                pass

        if isinstance(value, float) and not math.isfinite(value):
            return str(value)

        if isinstance(value, (str, int, float, bool)):
            return value

        if hasattr(value, "isoformat"):
            return value.isoformat()

        return str(value)

    labeled_cells = []

    for cell in feedback_labels.to_dict("records"):
        record = {
            "row": json_safe(cell["row"]),
            "column": str(cell["column"]),
            "dirty_value": json_safe(cell["dirty_value"]),
            "label": cell["label"],
            "detectors": cell["detectors"],
        }

        if cell["is_error"]:
            record["correct_value"] = json_safe(cell["clean_value"])

        labeled_cells.append(record)

    feedback = {
        "labeled_cell_count": len(labeled_cells),
        "labeled_cells": labeled_cells,
    }

    if include_row_context:
        sampled_rows = feedback_labels["row"].drop_duplicates()

        feedback["row_context"] = [
            {
                "row": json_safe(row),
                "values": {
                    str(column): json_safe(dirty.at[row, column])
                    for column in dirty.columns
                },
            }
            for row in sampled_rows
        ]

    return json.dumps(
        feedback,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
