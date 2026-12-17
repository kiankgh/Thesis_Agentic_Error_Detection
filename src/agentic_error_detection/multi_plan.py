"""
Execution and analysis utilities for multiple detection plans.
"""

from time import perf_counter
from typing import Any
from itertools import combinations

import pandas as pd

from agentic_error_detection.plans import execute_plan
from agentic_error_detection.evaluation import evaluate_predictions
from agentic_error_detection.feedback import select_feedback_cells
from agentic_error_detection.planner import generate_multiple_plans


def execute_candidate_plans(df, plans) -> list[dict]:
    """Execute all candidate plans and collect their results."""

    results = []

    for plan_id, plan in enumerate(plans, start=1):
        try:
            detections, step_results = execute_plan(df, plan)

            results.append(
                {
                    "plan_id": plan_id,
                    "plan": plan,
                    "detections": detections,
                    "step_results": step_results,
                    "error": None,
                }
            )

        except Exception as exc:
            results.append(
                {
                    "plan_id": plan_id,
                    "plan": plan,
                    "detections": None,
                    "step_results": None,
                    "error": str(exc),
                }
            )

    return results


def evaluate_candidate_plans(
    plan_results: list[dict],
    ground_truth: set,
) -> pd.DataFrame:
    """Evaluate all candidate plans against the full ground truth."""

    rows = []

    for result in plan_results:
        detections = result["detections"]

        metrics = (
            evaluate_predictions(detections, ground_truth)
            if detections is not None
            else None
        )

        rows.append(
            {
                "plan": result["plan_id"],
                "steps": len(result["plan"].steps),
                "detections": len(detections) if detections is not None else None,
                "precision": metrics["precision"] if metrics else None,
                "recall": metrics["recall"] if metrics else None,
                "f1": metrics["f1"] if metrics else None,
                "error": result["error"],
            }
        )

    return pd.DataFrame(rows)


def get_structural_features(plan, df) -> set:
    """Extract detector-column and constraint combinations."""

    features = set()

    for step in plan.steps:
        if hasattr(step.params, "columns"):
            columns = step.params.columns

            if columns is None:
                columns = list(df.columns)

            for column in columns:
                features.add((step.detector, column))

        elif step.detector == "fd_violations":
            for fd in step.params.fds:
                features.add(
                    (
                        step.detector,
                        tuple(sorted(fd.lhs)),
                        fd.rhs,
                    )
                )

        elif step.detector == "cross_attribute_violations":
            features.add(
                (
                    step.detector,
                    step.params.left_column,
                    step.params.right_column,
                )
            )

    return features


def jaccard_distance(a: set, b: set) -> float:
    """Calculate Jaccard distance between two sets."""

    union = a | b

    if not union:
        return 0.0

    return 1 - len(a & b) / len(union)


def calculate_plan_diversity(
    plan_results: list[dict],
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate pairwise structural and behavioral plan diversity."""

    rows = []

    for a, b in combinations(plan_results, 2):
        structural_a = get_structural_features(a["plan"], df)
        structural_b = get_structural_features(b["plan"], df)

        structural_diversity = jaccard_distance(
            structural_a,
            structural_b,
        )

        if a["detections"] is not None and b["detections"] is not None:
            behavioral_diversity = jaccard_distance(
                a["detections"],
                b["detections"],
            )
        else:
            behavioral_diversity = None

        rows.append(
            {
                "plan_a": a["plan_id"],
                "plan_b": b["plan_id"],
                "structural_diversity": structural_diversity,
                "behavioral_diversity": behavioral_diversity,
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "plan_a",
            "plan_b",
            "structural_diversity",
            "behavioral_diversity",
        ],
    )


def select_best_plan(
    dirty: pd.DataFrame,
    plan_results: list[dict],
    ground_truth: set,
    sample_size: int = 50,
    random_state: int = 2026,
) -> dict:
    """Select the candidate with the highest F1 on a shared labeled sample."""

    successful = [result for result in plan_results if result["error"] is None]

    if not successful:
        raise ValueError("No successfully executed candidate plans.")

    combined_step_results = [
        step for result in successful for step in result["step_results"]
    ]

    sample_cells = select_feedback_cells(
        df=dirty,
        step_results=combined_step_results,
        sample_size=sample_size,
        random_state=random_state,
    )

    if not sample_cells:
        raise ValueError("Feedback sample is empty.")

    sample_set = set(sample_cells)

    sample_ground_truth = ground_truth & sample_set

    sample_evaluations = []

    for result in successful:

        sample_detections = result["detections"] & sample_set

        metrics = evaluate_predictions(
            sample_detections,
            sample_ground_truth,
        )

        sample_evaluations.append(
            {
                "plan_id": result["plan_id"],
                "true_negatives": len(
                    sample_set - (sample_detections | sample_ground_truth)
                ),
                **metrics,
            }
        )

    best = max(
        sample_evaluations,
        key=lambda result: (
            result["f1"],
            result["precision"],
            -result["plan_id"],
        ),
    )

    selected_result = next(
        result for result in successful if result["plan_id"] == best["plan_id"]
    )

    return {
        "selected_plan_id": best["plan_id"],
        "selected_plan": selected_result["plan"],
        "selected_result": selected_result,
        "sample_cells": sample_cells,
        "sample_ground_truth": sample_ground_truth,
        "sample_evaluations": sample_evaluations,
        "sampling_config": {
            "sample_size": sample_size,
            "random_state": random_state,
        },
    }


def run_multi_plan(
    *,
    profile: dict,
    dirty: pd.DataFrame,
    ground_truth: set,
    instructions: str,
    model: str,
    model_kwargs: dict[str, Any] | None = None,
    sample_size: int = 50,
    random_state: int = 2026,
) -> tuple:
    """Generate, execute, evaluate and select among multiple plans."""

    start = perf_counter()

    plans, llm_metadata = generate_multiple_plans(
        profile=profile,
        instructions=instructions,
        model=model,
        model_kwargs=model_kwargs,
    )

    plan_results = execute_candidate_plans(
        df=dirty,
        plans=plans,
    )

    diversity_df = calculate_plan_diversity(
        plan_results=plan_results,
        df=dirty,
    )

    selection = select_best_plan(
        dirty=dirty,
        plan_results=plan_results,
        ground_truth=ground_truth,
        sample_size=sample_size,
        random_state=random_state,
    )

    evaluation_df = evaluate_candidate_plans(
        plan_results=plan_results,
        ground_truth=ground_truth,
    )

    runtime_seconds = perf_counter() - start

    selected_plan = selection["selected_plan"]

    metadata = {
        "llm_metadata": llm_metadata,
        "plans": plans,
        "plan_results": plan_results,
        "diversity_df": diversity_df,
        "selection": selection,
        "evaluation_df": evaluation_df,
        "runtime_seconds": runtime_seconds,
    }

    return selected_plan, metadata
