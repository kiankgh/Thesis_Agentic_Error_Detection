"""
This module contains the toolbox of error detection functions for the agent.
"""

import logging
import re

import numpy as np
import pandas as pd
from rapidfuzz.distance import (
    DamerauLevenshtein,
    JaroWinkler,
    Levenshtein,
)
from sklearn.ensemble import IsolationForest

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RANDOM_STATE = 2026


# ============================================================================
# ### MISSINGNESS / COMPLETENESS
# ============================================================================


def detect_missing_values(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    missing_tokens: list[str] | None = None,
) -> set:
    """
    Detects missing values in a DataFrame and returns their locations.
    """

    detections = set()

    if columns is None:
        columns = df.columns

    if missing_tokens is None:
        missing_tokens = set()

    normalized_tokens = {token.strip().lower() for token in missing_tokens}

    for column in columns:

        normalized_column = df[column].astype(str).str.strip().str.lower()

        mask = (
            df[column].isna()
            | (normalized_column == "")
            | normalized_column.isin(normalized_tokens)
        )

        for row_idx in df.index[mask]:
            detections.add((row_idx, column))

    logger.info(f"Detected {len(detections)} missing values on columns {columns}.")

    return detections


# ============================================================================
# ### FREQUENCY-BASED ANOMALIES
# ============================================================================


def detect_rare_values(
    df: pd.DataFrame, columns: list[str] | None = None, threshold: float = 0.01
) -> set:
    """
    Detects rare values in a DataFrame based on a specified frequency threshold.
    Returns the locations of these rare values.
    """

    detections = set()

    if not 0 <= threshold <= 1:
        raise ValueError("threshold mus be between 0 and 1")

    if columns is None:
        columns = df.columns

    for column in columns:
        value_counts = df[column].value_counts(normalize=True)
        rare_values = value_counts[value_counts < threshold].index

        mask = df[column].isin(rare_values)

        for row_idx in df.index[mask]:
            detections.add((row_idx, column))

    logger.info(
        f"Detected {len(detections)} rare values on columns {columns} using threshold {threshold}."
    )

    return detections


# ============================================================================
# ### NUMERICAL ANOMALY DETECTION
# ============================================================================


def detect_iqr_outliers(
    df: pd.DataFrame, columns: list[str] | None = None, multiplier: float = 1.5
) -> set:
    """
    Detects outliers in a DataFrame using the IQR method.
    Returns the locations of these outliers.
    """

    detections = set()

    if multiplier <= 0:
        raise ValueError("multiplier must be greater than 0.")

    if columns is None:
        columns = df.columns

    for column in columns:
        numeric = pd.to_numeric(df[column], errors="coerce")

        if numeric.isna().all():
            logger.warning(
                f"Column '{column}' has no numeric values. Skipping IQR outlier detection."
            )
            continue

        Q1 = numeric.quantile(0.25)
        Q3 = numeric.quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR

        mask = (numeric < lower_bound) | (numeric > upper_bound)

        for row_idx in df.index[mask]:
            detections.add((row_idx, column))

    logger.info(
        f"Detected {len(detections)} outliers on columns {columns} using IQR method with multiplier {multiplier}."
    )

    return detections


# def detect_isolation_forest(
#     df: pd.DataFrame,
#     columns: list[str] | None = None,
#     contamination: float = 0.01,
#     n_estimators: int = 100,
# ) -> set:
#     """
#     Detects numerical outliers using Isolation Forest.

#     The model is applied independently to each selected column.
#     Missing and non-numeric values are ignored.

#     Returns a set of (row_index, column_name) tuples.
#     """

#     detections = set()

#     if columns is None:
#         columns = df.columns

#     if not 0 < contamination <= 0.5:
#         raise ValueError("contamination must be greater than 0 and at most 0.5.")

#     if n_estimators <= 0:
#         raise ValueError("n_estimators must be greater than 0.")

#     for column in columns:
#         numeric = pd.to_numeric(df[column], errors="coerce")

#         valid_values = numeric.dropna()

#         if len(valid_values) < 2:
#             logger.warning(
#                 f"Column '{column}' has too few numeric values. "
#                 "Skipping Isolation Forest."
#             )
#             continue

#         X = valid_values.to_numpy().reshape(-1, 1)

#         model = IsolationForest(
#             contamination=contamination,
#             n_estimators=n_estimators,
#             random_state=RANDOM_STATE,
#         )

#         predictions = model.fit_predict(X)

#         outlier_rows = valid_values.index[predictions == -1]

#         for row_idx in outlier_rows:
#             detections.add((row_idx, column))

#     logger.info(
#         f"Detected {len(detections)} Isolation Forest outliers "
#         f"with contamination={contamination} "
#         f"and {n_estimators} estimators on columns {columns}."
#     )

#     return detections


# ============================================================================
# ### FUNCTIONAL DEPENDENCY VIOLATIONS / CROSS-RECORD CONSISTENCY
# ============================================================================


def detect_fd_violations(
    df: pd.DataFrame, fds: list[dict[str, list[str] | str]]
) -> set:
    """
    Detects likely errors caused by violations of functional dependencies.
    For conflicting RHS values, minority values are flagged.

    Example of functional dependencies:
    fds = [
    {"lhs": ["zip_code"], "rhs": "city"},
    {"lhs": ["zip_code"], "rhs": "state"},
    {"lhs": ["measure_code"], "rhs": "measure_name"},
    {"lhs": ["measure_code", "state"], "rhs": "stateavg"},
    ]
    - B is functionally dependent on A
    - D is functionally dependent on C
    - G is functionally dependent on the combination of E and F

    Returns a set of tuples indicating the locations of detected errors.
    """

    detections = set()

    for fd in fds:
        lhs = fd["lhs"]
        rhs = fd["rhs"]

        grouped = df.groupby(lhs)

        for _, group in grouped:
            if group[rhs].nunique() <= 1:
                continue

            counts = group[rhs].value_counts()
            majority_value = counts.idxmax()

            violating_rows = group.index[group[rhs] != majority_value]

            for row_idx in violating_rows:
                detections.add((row_idx, rhs))

    logger.info(
        f"Detected {len(detections)} functional dependency violations. "
        f"\nFunctional dependencies checked: {fds}"
    )

    return detections


# ============================================================================
# ### TYPE / PARSEABILITY VIOLATIONS
# ============================================================================


def detect_type_violations(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    expected_type: str = "numeric",
    date_format: str = "mixed",
) -> set:
    """
    Detects type violations in a DataFrame based on the expected data type.

    Missing values are ignored.

    Supported types:
    - "numeric": Checks if the values can be converted to numeric types.
    - "integer": Checks if the values can be converted to integer types.
    - "boolean": Checks if the values can be converted to boolean types.
    - "date" : Checks if the values can be converted to datetime types.

    Returns a set of tuples indicating the locations of detected type violations.
    """

    detections = set()

    if columns is None:
        columns = df.columns

    expected_type = expected_type.lower()

    for column in columns:
        values = df[column].astype("string").str.strip()

        # Missing values are handled by the missing value detector
        valid_mask = values.notna() & (values != "")
        valid_values = values[valid_mask]

        if expected_type == "numeric":
            parsed = pd.to_numeric(valid_values, errors="coerce")
            violation_mask = parsed.isna()

        elif expected_type == "integer":
            parsed = pd.to_numeric(valid_values, errors="coerce")

            violation_mask = parsed.isna() | ~np.isclose(parsed % 1, 0)

        elif expected_type == "boolean":
            allowed = {"true", "false", "0", "1"}
            violation_mask = ~valid_values.str.lower().isin(allowed)

        elif expected_type == "date":
            parsed = pd.to_datetime(valid_values, format=date_format, errors="coerce")
            violation_mask = parsed.isna()

        else:
            raise ValueError(f"Unsupported expected_type: '{expected_type}'")

        for row_idx in valid_values.index[violation_mask]:
            detections.add((row_idx, column))

    logger.info(
        f"Detected {len(detections)} type violations "
        f"for expected type '{expected_type}' on columns {columns}."
    )
    return detections


# ============================================================================
# ### FORMAT / PATTERN VIOLATIONS
# ============================================================================


def detect_pattern_violations(
    df: pd.DataFrame,
    pattern: str,
    columns: list[str] | None = None,
) -> set:
    """
    Detects pattern violations in a DataFrame based on a specified regex pattern.

    Missing values are ignored.

    Returns a set of tuples indicating the locations of detected pattern violations.
    """

    detections = set()

    if columns is None:
        columns = df.columns

    try:
        re.compile(pattern)
    except re.error as e:
        raise ValueError(f"Invalid regex pattern: `{pattern}`: {e}")

    for column in columns:
        values = df[column].astype("string").str.strip()
        valid_mask = values.notna() & (values != "")
        valid_values = values[valid_mask]

        violation_mask = ~valid_values.str.fullmatch(pattern, na=False)

        for row_idx in valid_values.index[violation_mask]:
            detections.add((row_idx, column))

    logger.info(
        f"Detected {len(detections)} pattern violations on columns {columns} "
        f"for pattern '{pattern}'."
    )
    return detections


# ============================================================================
# ### DOMAIN / RANGE CONSTRAINT VIOLATIONS
# ============================================================================


def detect_range_violations(
    df: pd.DataFrame,
    min_value: float | None = None,
    max_value: float | None = None,
    columns: list[str] | None = None,
) -> set:
    """
    Detects range violations in a DataFrame based on specified minimum and/or maximum values.

    Missing values are ignored.

    Returns a set of tuples indicating the locations of detected range violations.
    """

    detections = set()

    if columns is None:
        columns = df.columns

    if min_value is None and max_value is None:
        raise ValueError("At least one of min_value or max_value must be specified.")

    if min_value is not None and max_value is not None and min_value > max_value:
        raise ValueError("min_value cannot be greater than max_value.")

    for column in columns:
        numeric = pd.to_numeric(df[column], errors="coerce")

        valid_mask = numeric.notna()
        valid_values = numeric[valid_mask]

        violation_mask = pd.Series(False, index=valid_values.index)

        if min_value is not None:
            violation_mask |= valid_values < min_value

        if max_value is not None:
            violation_mask |= valid_values > max_value

        for row_idx in valid_values.index[violation_mask]:
            detections.add((row_idx, column))

    logger.info(
        f"Detected {len(detections)} range violations on columns {columns} "
        f"for min_value '{min_value}' and max_value '{max_value}'."
    )
    return detections


def detect_unallowed_values(
    df: pd.DataFrame, allowed_values: list[str], columns: list[str] | None = None
) -> set:
    """
    Detects non-missing values in specified columns that are not contained
    in the allowed value set for that column.

    Returns a set of (row_index, column_name) tuples.
    """

    detections = set()
    allowed_set = set(allowed_values)

    if columns is None:
        columns = df.columns

    for column in columns:
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found in DataFrame.")

        values = df[column]

        missing_mask = values.isna() | values.astype("string").str.strip().eq("")

        violation_mask = ~missing_mask & ~values.isin(allowed_set)

        detections.update((row_idx, column) for row_idx in df.index[violation_mask])

    logger.info(
        "Detected %d unallowed values in columns %s.",
        len(detections),
        columns,
    )

    return detections


# ============================================================================
# ### UNIQUENESS / DUPLICATE-KEY VIOLATIONS
# ============================================================================


def detect_uniqueness_violations(
    df: pd.DataFrame, columns: list[str], keep: str | bool = False
) -> set:
    """
    Detects violations of a uniqueness constraint across specified columns.

    All rows participating in a duplicated value or duplicated column
    combination are flagged.

    Returns a set of (row_index, column_name) tuples.
    """

    detections = set()

    if not columns:
        raise ValueError("At least one column must be specified.")

    if keep not in ("first", "last", False):
        raise ValueError("Parameter 'keep' must be 'first', 'last', or False.")

    duplicate_mask = df.duplicated(subset=columns, keep=keep)

    violating_rows = df.index[duplicate_mask]

    for row_idx in violating_rows:
        for column in columns:
            detections.add((row_idx, column))

    logger.info(
        f"Detected {len(violating_rows)} rows violating "
        f"uniqueness constraint on columns {columns}."
    )

    return detections


# ============================================================================
# ### CROSS-ATTRIBUTE CONSTRAINT VIOLATIONS
# ============================================================================


def detect_cross_attribute_violations(
    df: pd.DataFrame,
    left_column: str,
    operator: str,
    right_column: str,
    value_type: str = "numeric",
) -> set:
    """
    Detects violations of a constraint between two columns.

    Supported operators:
    <, <=, >, >=, ==, !=

    Supported value types:
    numeric, date, string

    Missing or non-parseable values are ignored.

    Returns a set of (row_index, column_name) tuples.
    """

    detections = set()

    if left_column not in df.columns or right_column not in df.columns:
        raise ValueError("Specified columns do not exist in the DataFrame.")

    if operator not in {"<", "<=", ">", ">=", "==", "!="}:
        raise ValueError(f"Unsupported operator: '{operator}'.")

    if value_type == "numeric":
        left = pd.to_numeric(df[left_column], errors="coerce")
        right = pd.to_numeric(df[right_column], errors="coerce")

    elif value_type == "date":
        left = pd.to_datetime(df[left_column], errors="coerce")
        right = pd.to_datetime(df[right_column], errors="coerce")

    elif value_type == "string":
        left = df[left_column].astype("string").str.strip()
        right = df[right_column].astype("string").str.strip()

    else:
        raise ValueError("value_type must be 'numeric', 'date', or 'string'.")

    valid_mask = left.notna() & right.notna() & (left != "") & (right != "")

    left_valid = left[valid_mask]
    right_valid = right[valid_mask]

    if operator == "<":
        violation_mask = ~(left_valid < right_valid)

    elif operator == "<=":
        violation_mask = ~(left_valid <= right_valid)

    elif operator == ">":
        violation_mask = ~(left_valid > right_valid)

    elif operator == ">=":
        violation_mask = ~(left_valid >= right_valid)

    elif operator == "==":
        violation_mask = ~(left_valid == right_valid)

    elif operator == "!=":
        violation_mask = ~(left_valid != right_valid)

    for row_idx in left_valid.index[violation_mask]:
        detections.add((row_idx, left_column))
        detections.add((row_idx, right_column))

    logger.info(
        f"Detected {len(detections)} cells involved in "
        f"cross-attribute violations: "
        f"{left_column} {operator} {right_column}."
    )

    return detections


# ============================================================================
# ### SIMILARITY-BASED ANOMALIES / POTENTIAL TYPOS
# ============================================================================


def detect_string_similarity(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    similarity_threshold: float = 0.85,
    max_frequency: float = 0.01,
    metric: str = "levenshtein",
) -> set:
    """
    Detects rare string values that are highly similar to more frequent
    values in the same column.

    Missing values are ignored.

    Returns a set of (row_index, column_name) tuples.
    """

    detections = set()

    if columns is None:
        columns = list(df.columns)

    if not 0 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be between 0 and 1.")

    if not 0 <= max_frequency <= 1:
        raise ValueError("max_frequency must be between 0 and 1.")

    similarity_functions = {
        "levenshtein": Levenshtein.normalized_similarity,
        "damerau_levenshtein": DamerauLevenshtein.normalized_similarity,
        "jaro_winkler": JaroWinkler.normalized_similarity,
    }

    if metric not in similarity_functions:
        raise ValueError(
            f"Unsupported metric: '{metric}'. "
            f"Supported metrics: {list(similarity_functions.keys())}"
        )

    similarity_function = similarity_functions[metric]

    for column in columns:
        values = df[column].astype("string").str.strip().str.lower()

        valid_values = values[values.notna() & (values != "")]

        counts = valid_values.value_counts()
        frequencies = valid_values.value_counts(normalize=True)

        candidate_values = frequencies[frequencies <= max_frequency].index

        for candidate in candidate_values:

            # Only compare against values occurring more often
            reference_values = counts[counts > counts[candidate]].index

            for reference in reference_values:
                similarity = similarity_function(candidate, reference)

                if similarity >= similarity_threshold:
                    violating_rows = valid_values.index[valid_values == candidate]

                    for row_idx in violating_rows:
                        detections.add((row_idx, column))

                    break

    logger.info(f"Detected {len(detections)} string similarity violations.")

    return detections
