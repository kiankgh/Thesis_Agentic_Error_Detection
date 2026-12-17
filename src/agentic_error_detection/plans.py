"""
Define named, reusable sequences of error-detection steps.

A plan is a dictionary with two fields:

* ``name`` (str): A descriptive identifier for the plan.
* ``steps`` (list[dict]): The detectors to run. Each step contains:

  * ``detector`` (str): A key from :data:`DETECTORS`.
    * ``params`` (dict, optional): Keyword arguments passed to the detector.
        This can contain ``columns`` plus detector-specific options such as
        ``threshold`` for ``rare_values`` or ``multiplier`` for ``iqr_outliers``.
"""

import pandas as pd
from time import perf_counter

from agentic_error_detection.plan_schema import DetectionPlan
from agentic_error_detection.toolbox import (
    detect_cross_attribute_violations,
    detect_fd_violations,
    detect_iqr_outliers,
    # detect_isolation_forest,
    detect_missing_values,
    detect_pattern_violations,
    detect_range_violations,
    detect_rare_values,
    detect_string_similarity,
    detect_type_violations,
    detect_uniqueness_violations,
    detect_unallowed_values,
)

DETECTORS = {
    "rare_values": detect_rare_values,
    "fd_violations": detect_fd_violations,
    "missing_values": detect_missing_values,
    "iqr_outliers": detect_iqr_outliers,
    "cross_attribute_violations": detect_cross_attribute_violations,
    "pattern_violations": detect_pattern_violations,
    "range_violations": detect_range_violations,
    "type_violations": detect_type_violations,
    "uniqueness_violations": detect_uniqueness_violations,
    "string_similarity": detect_string_similarity,
    # "isolation_forest": detect_isolation_forest,
    "unallowed_values": detect_unallowed_values,
}


def execute_plan(df: pd.DataFrame, plan: DetectionPlan) -> tuple[set, list[dict]]:
    """
    Executes a plan of error-detection steps on a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to analyze.
    plan : DetectionPlan
        The plan to execute.

    Returns
    -------
    tuple[set, list[dict]]
        A tuple containing:
        1. A set of tuples (row_index, column_name) that are flagged as potentially erroneous by any
           of the steps in the plan. Each step is executed in order, and the results are
           combined into a single set.
        2. A list of dictionaries, each representing the results of a single step in the plan.
    """

    detections = set()
    step_results = []

    for index, step in enumerate(plan.steps):
        detector = DETECTORS[step.detector]
        params = step.params.model_dump(exclude_none=True)

        step_start = perf_counter()
        step_detections = detector(df, **params)
        step_runtime = perf_counter() - step_start
        detections.update(step_detections)
        step_results.append(
            {
                "step_index": index,
                "detector": step.detector,
                "params": params,
                "detections": step_detections,
                "runtime_seconds": step_runtime,
            }
        )

    return detections, step_results
