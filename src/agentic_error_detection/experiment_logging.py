"""
This plan contains functionalities for logging and saving experiment runs, including plan iterations and feedback rounds.
"""

import csv
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import Literal
import re

import pandas as pd
from pydantic import BaseModel, Field
from agentic_error_detection.evaluation import (
    analyze_false_negatives,
    analyze_false_positives,
    evaluate_predictions,
)
from agentic_error_detection.run_report import (
    render_run_markdown,
    render_plan_iteration_markdown,
    render_feedback_round_markdown,
    render_multi_plan_markdown,
)
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUN_DIR = PROJECT_ROOT / "results" / "runs"
RUNS_CSV = RUN_DIR / "runs.csv"
ITERATIONS_CSV = RUN_DIR / "iterations.csv"


@dataclass(frozen=True)
class RunContext:
    run_id: str
    run_path: Path
    dataset_name: str
    created_at: datetime


def start_run(
    dataset_name: str,
    *,
    strategy: str = "unspecified",
    data_source: str = "unspecified",
) -> RunContext:
    """Initialize a new experiment run and create its directory."""

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    created_at = datetime.now().astimezone()
    timestamp = created_at.strftime("%Y%m%d_%H%M%S_%f")

    dataset_slug = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        dataset_name,
    ).strip("_")

    run_id = f"run_{strategy}_{data_source}_{dataset_slug}_{timestamp}"
    run_path = RUN_DIR / run_id

    run_path.mkdir(parents=True, exist_ok=False)

    return RunContext(
        run_id=run_id,
        run_path=run_path,
        dataset_name=dataset_name,
        created_at=created_at,
    )


class LLMCallRecord(BaseModel):
    purpose: str
    model_requested: str
    model_returned: str | None = None
    response_id: str | None = None

    runtime_seconds: float | None = None

    instructions_hash: str | None = None
    input_prompt: str | None = None

    usage: dict[str, Any] | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    source: Literal["direct", "agent"] = "direct"
    call_index: int | None = None
    plan_iteration: int | None = None
    message_id: str | None = None
    tool_calls: list[str] = Field(default_factory=list)


def _get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _is_git_dirty() -> bool | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return bool(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _hash_data(data) -> str:
    serialized = json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:12]


def create_llm_call_record(
    *,
    purpose: str,
    model_requested: str,
    model_returned: str | None = None,
    response_id: str | None = None,
    runtime_seconds: float | None = None,
    instructions: str | None = None,
    input_prompt: str | None = None,
    usage: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> LLMCallRecord:
    return LLMCallRecord(
        purpose=purpose,
        model_requested=model_requested,
        model_returned=model_returned,
        response_id=response_id,
        runtime_seconds=runtime_seconds,
        instructions_hash=(
            _hash_text(instructions) if instructions is not None else None
        ),
        input_prompt=input_prompt,
        usage=usage,
        metadata=metadata or {},
    )


def _sum_complete(values):
    values = list(values)

    if not values:
        return 0

    if any(value is None for value in values):
        return None

    return sum(values)


def save_run(
    *,
    dataset_name: str,
    profile: dict,
    plan: BaseModel,
    planner_model: str,
    llm_calls: list[LLMCallRecord],
    detections: set,
    step_results: list[dict],
    ground_truth: set,
    profile_runtime_seconds: float | None = None,
    total_runtime_seconds: float | None = None,
    notes: str | None = None,
    dirty_df: pd.DataFrame | None = None,
    clean_df: pd.DataFrame | None = None,
    run_context: RunContext | None = None,
    refinement_summary: dict | None = None,
    labeled_cells: int | None = None,
    analysis_max_examples: int = 10,
    strategy: str | None = None,
) -> Path:
    """
    Save a complete experiment run as JSON + Markdown and append a CSV summary.
    Pass dirty_df and clean_df to include cell values in FP/FN examples.
    """

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # Run metadata
    # -----------------------------

    context = run_context or start_run(dataset_name)

    if context.dataset_name != dataset_name:
        raise ValueError("Dataset name does not match the run context.")

    if not context.run_path.is_dir():
        raise FileNotFoundError("Run directory does not exist.")

    run_id = context.run_id
    run_path = context.run_path
    created_at = context.created_at

    git_commit = _get_git_commit()
    git_dirty = _is_git_dirty()

    profile_hash = _hash_data(profile)

    plan_result = build_plan_result(
        plan=plan,
        detections=detections,
        step_results=step_results,
        ground_truth=ground_truth,
        dirty_df=dirty_df,
        clean_df=clean_df,
        analysis_max_examples=analysis_max_examples,
    )

    overall_metrics = plan_result["evaluation"]

    # -----------------------------
    # LLM call aggregates
    # -----------------------------

    total_llm_runtime_seconds = _sum_complete(
        call.runtime_seconds for call in llm_calls
    )

    total_input_tokens = _sum_complete(
        (call.usage or {}).get("input_tokens") for call in llm_calls
    )

    total_output_tokens = _sum_complete(
        (call.usage or {}).get("output_tokens") for call in llm_calls
    )

    total_tokens = _sum_complete(
        (call.usage or {}).get("total_tokens") for call in llm_calls
    )

    # -----------------------------
    # Detailed run
    # -----------------------------

    run = {
        "run": {
            "run_id": run_id,
            "created_at": created_at.isoformat(),
            "dataset": dataset_name,
            "planner_model": planner_model,
            "strategy": strategy,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
        },
        "input": {
            "profile_hash": profile_hash,
        },
        "llm": {
            "number_of_calls": len(llm_calls),
            "total_runtime_seconds": total_llm_runtime_seconds,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tokens": total_tokens,
            "calls": [call.model_dump() for call in llm_calls],
        },
        "output": plan_result["output"],
        "evaluation": plan_result["evaluation"],
        "runtime": {
            "total_runtime_seconds": total_runtime_seconds,
            "profile_runtime_seconds": profile_runtime_seconds,
            "llm_runtime_seconds": total_llm_runtime_seconds,
        },
        "notes": notes,
    }

    if refinement_summary is not None:
        run["refinement_summary"] = refinement_summary

    # -----------------------------
    # Save detailed JSON
    # -----------------------------

    json_path = run_path / "run.json"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            run,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Save a human-readable report alongside the canonical JSON.
    markdown_path = json_path.with_suffix(".md")
    markdown_path.write_text(render_run_markdown(run), encoding="utf-8")

    # -----------------------------
    # Append summary CSV
    # -----------------------------

    summary = refinement_summary or {}
    comparison = summary.get("initial_to_final", {})
    feedback_rounds = summary.get("feedback_rounds", [])

    csv_row = {
        "run_id": run_id,
        # "created_at": created_at.isoformat(),
        "dataset": dataset_name,
        "planner_model": planner_model,
        "strategy": strategy,
        # "profile_hash": profile_hash,
        "llm_calls": len(llm_calls),
        "llm_runtime_seconds": total_llm_runtime_seconds,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "total_runtime_seconds": total_runtime_seconds,
        "plan_name": plan.name,
        "labeled_cells": (
            sum(round_["labeled_cells"] for round_ in feedback_rounds)
            if refinement_summary is not None
            else labeled_cells
        ),
        "steps": len(plan.steps),
        "detections": len(detections),
        "ground_truth_errors": len(ground_truth),
        "tp": overall_metrics["true_positives"],
        "fp": overall_metrics["false_positives"],
        "fn": overall_metrics["false_negatives"],
        "precision": overall_metrics["precision"],
        "recall": overall_metrics["recall"],
        "f1": overall_metrics["f1"],
        # "git_commit": git_commit,
        # "git_dirty": git_dirty,
        "feedback_rounds": len(feedback_rounds),
        "labeled_cells": (
            sum(round_["labeled_cells"] for round_ in feedback_rounds)
            if refinement_summary is not None
            else None
        ),
        "delta_precision": comparison.get("delta_precision"),
        "delta_recall": comparison.get("delta_recall"),
        "delta_f1": comparison.get("delta_f1"),
    }

    file_exists = RUNS_CSV.exists()

    with RUNS_CSV.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=csv_row.keys(),
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(csv_row)

    if refinement_summary is not None:
        iterations = refinement_summary["iterations"]
        iteration_rows = []

        for iteration in iterations:
            iteration_rows.append(
                {
                    "run_id": run_id,
                    "dataset": dataset_name,
                    "planner_model": planner_model,
                    "iteration": iteration["iteration"],
                    "is_final": iteration["iteration"] == iterations[-1]["iteration"],
                    "steps": iteration["number_of_steps"],
                    "detections": iteration["number_of_detections"],
                    "tp": iteration["true_positives"],
                    "fp": iteration["false_positives"],
                    "fn": iteration["false_negatives"],
                    "precision": iteration["precision"],
                    "recall": iteration["recall"],
                    "f1": iteration["f1"],
                    "delta_f1": iteration["delta_f1_previous"],
                    "labeled_cells_cumulative": iteration["labeled_cells_cumulative"],
                }
            )

        file_exists = ITERATIONS_CSV.exists()

        with ITERATIONS_CSV.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=iteration_rows[0].keys(),
            )

            if not file_exists:
                writer.writeheader()

            writer.writerows(iteration_rows)

    return json_path


def build_plan_result(
    *,
    plan: BaseModel,
    detections: set,
    step_results: list[dict],
    ground_truth: set,
    dirty_df: pd.DataFrame | None = None,
    clean_df: pd.DataFrame | None = None,
    analysis_max_examples: int = 10,
) -> dict:
    """Build the execution and evaluation record for one detection plan."""

    overall_metrics = evaluate_predictions(
        detections,
        ground_truth,
    )

    evaluated_steps = []

    for step in step_results:
        step_metrics = evaluate_predictions(
            step["detections"],
            ground_truth,
        )

        evaluated_steps.append(
            {
                "step_index": step["step_index"],
                "detector": step["detector"],
                "params": step["params"],
                "number_of_detections": len(step["detections"]),
                "runtime_seconds": step["runtime_seconds"],
                **step_metrics,
            }
        )

    return {
        "output": {
            "plan": plan.model_dump(),
            "number_of_detections": len(detections),
            "steps": evaluated_steps,
        },
        "evaluation": {
            "ground_truth_errors": len(ground_truth),
            **overall_metrics,
            "false_positive_analysis": analyze_false_positives(
                detections,
                ground_truth,
                dirty=dirty_df,
                step_results=step_results,
                max_examples=analysis_max_examples,
            ),
            "false_negative_analysis": analyze_false_negatives(
                detections,
                ground_truth,
                dirty=dirty_df,
                clean=clean_df,
                max_examples=analysis_max_examples,
            ),
        },
    }


def save_plan_iteration(
    *,
    run_path: Path,
    iteration: int,
    plan: BaseModel,
    detections: set,
    step_results: list[dict],
    ground_truth: set,
    dirty_df: pd.DataFrame | None = None,
    clean_df: pd.DataFrame | None = None,
    execution_runtime_seconds: float | None = None,
    analysis_max_examples: int = 10,
) -> Path:
    """Save one plan iteration with its execution and evaluation results."""

    if iteration < 0:
        raise ValueError("Iteration must be non-negative.")

    if not run_path.is_dir():
        raise ValueError("The run directory must already exist.")

    plan_result = build_plan_result(
        plan=plan,
        detections=detections,
        step_results=step_results,
        ground_truth=ground_truth,
        dirty_df=dirty_df,
        clean_df=clean_df,
        analysis_max_examples=analysis_max_examples,
    )

    record = {
        "iteration": iteration,
        "created_at": datetime.now().astimezone().isoformat(),
        "execution_runtime_seconds": execution_runtime_seconds,
        **plan_result,
    }

    iteration_dir = run_path / "iterations"
    iteration_dir.mkdir(parents=True, exist_ok=True)

    json_path = iteration_dir / f"iteration_{iteration}.json"
    markdown_path = iteration_dir / f"iteration_{iteration}.md"

    if json_path.exists() or markdown_path.exists():
        raise FileExistsError(f"Iteration {iteration} has already been saved.")

    json_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    # Save Markdown
    markdown_path.write_text(
        render_plan_iteration_markdown(record),
        encoding="utf-8",
    )

    return json_path


def save_feedback_round(
    *,
    run_path: Path,
    round_index: int,
    after_plan_iteration: int,
    feedback_cells: list[tuple],
    feedback_labels: pd.DataFrame,
    feedback_payload: str,
    sampling_config: dict,
) -> Path:
    """Save a complete cell-based oracle feedback round."""

    if round_index < 0 or after_plan_iteration < 0:
        raise ValueError("Round and iteration indices must be non-negative.")

    if not run_path.is_dir():
        raise ValueError("The run directory must already exist.")

    if feedback_labels.empty:
        raise ValueError("feedback_labels must not be empty.")

    if len(feedback_cells) != len(set(feedback_cells)):
        raise ValueError("Duplicate selected cells found.")

    if feedback_labels.duplicated(subset=["row", "column"]).any():
        raise ValueError("Duplicate cell labels found.")

    labeled_positions = set(zip(feedback_labels["row"], feedback_labels["column"]))

    if labeled_positions != set(feedback_cells):
        raise ValueError("Selected cells and labeled cells do not match.")

    payload = json.loads(feedback_payload)

    if len(payload["labeled_cells"]) != len(feedback_cells):
        raise ValueError("Feedback payload contains an incorrect cell count.")

    counts = feedback_labels["label"].value_counts()

    label_counts = {
        label: int(counts.get(label, 0)) for label in ("TP", "FP", "FN", "TN")
    }

    record = {
        "feedback_format_version": 2,
        "round_index": round_index,
        "after_plan_iteration": after_plan_iteration,
        "created_at": datetime.now().astimezone().isoformat(),
        "sampling": sampling_config,
        "selected_cells": [
            {
                "row": row.item() if hasattr(row, "item") else row,
                "column": str(column),
            }
            for row, column in feedback_cells
        ],
        "sampled_rows": feedback_labels["row"].nunique(),
        "sampled_detected_cells": (label_counts["TP"] + label_counts["FP"]),
        "sampled_undetected_cells": (label_counts["FN"] + label_counts["TN"]),
        "labeled_cells": len(feedback_labels),
        "label_counts": label_counts,
    }

    feedback_dir = run_path / "feedback"
    feedback_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"round_{round_index}"

    json_path = feedback_dir / f"{prefix}.json"
    labels_path = feedback_dir / f"{prefix}_labels.json"
    feedback_path = feedback_dir / f"{prefix}_feedback.json"
    markdown_path = feedback_dir / f"{prefix}.md"

    paths = (json_path, labels_path, feedback_path, markdown_path)

    if any(path.exists() for path in paths):
        raise FileExistsError(f"Feedback round {round_index} already exists.")

    labels_path.write_text(
        feedback_labels.to_json(
            orient="records",
            indent=2,
            force_ascii=False,
        ),
        encoding="utf-8",
    )

    feedback_path.write_text(
        feedback_payload,
        encoding="utf-8",
    )

    json_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    markdown_path.write_text(
        render_feedback_round_markdown(record, feedback_payload),
        encoding="utf-8",
    )

    return json_path


def build_refinement_summary(run_path: Path) -> dict:
    """Summarize all plan iterations and feedback rounds of a run."""

    iteration_dir = run_path / "iterations"
    feedback_dir = run_path / "feedback"

    # --------------------------------------------------
    # Plan iterations
    # --------------------------------------------------

    iteration_paths = sorted(
        iteration_dir.glob("iteration_*.json"),
        key=lambda path: int(path.stem.split("_")[1]),
    )

    if not iteration_paths:
        raise ValueError("No plan iterations found.")

    iterations = []

    for path in iteration_paths:
        record = json.loads(path.read_text(encoding="utf-8"))

        output = record["output"]
        evaluation = record["evaluation"]

        previous_f1 = iterations[-1]["f1"] if iterations else None

        iterations.append(
            {
                "iteration": record["iteration"],
                "plan_name": output["plan"]["name"],
                "number_of_steps": len(output["steps"]),
                "number_of_detections": output["number_of_detections"],
                "true_positives": evaluation["true_positives"],
                "false_positives": evaluation["false_positives"],
                "false_negatives": evaluation["false_negatives"],
                "precision": evaluation["precision"],
                "recall": evaluation["recall"],
                "f1": evaluation["f1"],
                "delta_f1_previous": (
                    evaluation["f1"] - previous_f1 if previous_f1 is not None else None
                ),
                "json_path": str(path.relative_to(run_path)),
                "markdown_path": str(path.with_suffix(".md").relative_to(run_path)),
            }
        )

    # --------------------------------------------------
    # Feedback rounds
    # --------------------------------------------------

    feedback_paths = sorted(
        [
            path
            for path in feedback_dir.glob("round_*.json")
            if re.fullmatch(r"round_\d+", path.stem)
        ],
        key=lambda path: int(path.stem.split("_")[1]),
    )

    feedback_rounds = []

    for path in feedback_paths:
        record = json.loads(path.read_text(encoding="utf-8"))

        feedback_rounds.append(
            {
                "round_index": record["round_index"],
                "after_plan_iteration": record["after_plan_iteration"],
                "sampled_rows": record.get(
                    "sampled_rows",
                    len(record.get("selected_rows", [])),
                ),
                "labeled_cells": record["labeled_cells"],
                "label_counts": record["label_counts"],
                "json_path": str(path.relative_to(run_path)),
                "markdown_path": str(path.with_suffix(".md").relative_to(run_path)),
            }
        )

    for iteration in iterations:
        iteration["labeled_cells_cumulative"] = sum(
            feedback["labeled_cells"]
            for feedback in feedback_rounds
            if feedback["after_plan_iteration"] < iteration["iteration"]
        )

    # --------------------------------------------------
    # Initial vs. final comparison
    # --------------------------------------------------

    initial = iterations[0]
    final = iterations[-1]

    comparison = {
        "delta_precision": final["precision"] - initial["precision"],
        "delta_recall": final["recall"] - initial["recall"],
        "delta_f1": final["f1"] - initial["f1"],
        "delta_tp": final["true_positives"] - initial["true_positives"],
        "delta_fp": final["false_positives"] - initial["false_positives"],
        "delta_fn": final["false_negatives"] - initial["false_negatives"],
    }

    return {
        "number_of_plan_versions": len(iterations),
        "number_of_refinement_iterations": len(iterations) - 1,
        "number_of_feedback_rounds": len(feedback_rounds),
        "iterations": iterations,
        "feedback_rounds": feedback_rounds,
        "initial_to_final": comparison,
    }


def collect_agent_llm_calls(
    messages: list,
    *,
    model_requested: str,
    instructions: str,
    model_call_runtimes: list[float],
    feedback_tool_name: str = "request_oracle_feedback",
) -> list[LLMCallRecord]:
    """Extract LLM call records from a completed agent run."""

    from langchain_core.messages import AIMessage, ToolMessage

    if len(model_call_runtimes) != sum(
        isinstance(message, AIMessage) for message in messages
    ):
        raise ValueError("Mismatch between model call runtimes and messages")

    llm_calls = []
    plan_iteration = 0
    feedback_call_ids = set()

    for message in messages:

        if isinstance(message, AIMessage):

            response_metadata = message.response_metadata or {}

            tool_calls = message.tool_calls or []
            tool_names = [call["name"] for call in tool_calls]

            # Remember which tool calls request feedback
            for call in tool_calls:
                if call["name"] == feedback_tool_name:
                    feedback_call_ids.add(call["id"])

            llm_calls.append(
                LLMCallRecord(
                    purpose=f"plan_iteration_{plan_iteration}",
                    model_requested=model_requested,
                    model_returned=(
                        response_metadata.get("model_name")
                        or response_metadata.get("model")
                    ),
                    response_id=(
                        response_metadata.get("response_id")
                        or response_metadata.get("id")
                    ),
                    runtime_seconds=model_call_runtimes[len(llm_calls)],
                    instructions_hash=_hash_text(instructions),
                    input_prompt=None,
                    usage=(
                        dict(message.usage_metadata)
                        if message.usage_metadata is not None
                        else None
                    ),
                    source="agent",
                    call_index=len(llm_calls),
                    plan_iteration=plan_iteration,
                    message_id=message.id,
                    tool_calls=tool_names,
                )
            )

        elif isinstance(message, ToolMessage):

            # A completed feedback call starts the next plan iteration
            if message.tool_call_id in feedback_call_ids:
                if getattr(message, "status", "success") == "success":
                    plan_iteration += 1

                feedback_call_ids.remove(message.tool_call_id)

    return llm_calls


def save_multi_plan_report(
    *,
    run_context: RunContext,
    planner_model: str,
    llm_metadata: dict,
    plan_results: list[dict],
    diversity_df: pd.DataFrame,
    selection: dict,
    ground_truth: set,
) -> Path:
    """Save a complete multi-plan experiment record as JSON."""

    run_path = run_context.run_path

    if not run_path.is_dir():
        raise FileNotFoundError("Run directory does not exist.")

    report_dir = run_path / "multi_plan"
    report_dir.mkdir(parents=True, exist_ok=True)

    json_path = report_dir / "multi_plan.json"
    markdown_path = report_dir / "multi_plan.md"

    if json_path.exists() or markdown_path.exists():
        raise FileExistsError("Multi-plan report already exists.")

    # ---------------------------------
    # 1. Candidate plans and evaluations
    # ---------------------------------

    sample_metrics_by_id = {
        entry["plan_id"]: entry for entry in selection["sample_evaluations"]
    }

    candidates = []

    for result in plan_results:
        detections = result["detections"]
        step_results = result["step_results"]

        full_evaluation = (
            evaluate_predictions(detections, ground_truth)
            if detections is not None
            else None
        )

        candidates.append(
            {
                "plan_id": result["plan_id"],
                "plan": result["plan"].model_dump(),
                "execution_error": result["error"],
                "number_of_detections": (
                    len(detections) if detections is not None else None
                ),
                "step_results": [
                    {
                        "step_index": step["step_index"],
                        "detector": step["detector"],
                        "params": step["params"],
                        "number_of_detections": len(step["detections"]),
                        "runtime_seconds": step["runtime_seconds"],
                    }
                    for step in (step_results or [])
                ],
                "sample_evaluation": sample_metrics_by_id.get(result["plan_id"]),
                "full_evaluation": full_evaluation,
            }
        )

    # ---------------------------------
    # 2. Diversity
    # ---------------------------------

    diversity = [
        {key: None if pd.isna(value) else value for key, value in row.items()}
        for row in diversity_df.to_dict(orient="records")
    ]

    # ---------------------------------
    # 3. Sampled cells
    # ---------------------------------

    sample_cells = []

    for row, column in selection["sample_cells"]:
        cell = (row, column)

        sample_cells.append(
            {
                "row": row.item() if hasattr(row, "item") else row,
                "column": str(column),
                "actual_error": cell in selection["sample_ground_truth"],
                "detected_by_plans": [
                    result["plan_id"]
                    for result in plan_results
                    if result["detections"] is not None and cell in result["detections"]
                ],
            }
        )

    # ---------------------------------
    # 4. Complete record
    # ---------------------------------

    record = {
        "run": {
            "run_id": run_context.run_id,
            "created_at": run_context.created_at.isoformat(),
            "dataset": run_context.dataset_name,
            "planner_model": planner_model,
        },
        "generation": {
            "model_returned": llm_metadata.get("model_returned"),
            "response_id": llm_metadata.get("response_id"),
            "runtime_seconds": llm_metadata.get("runtime_seconds"),
            "usage": llm_metadata.get("usage"),
        },
        "candidates": candidates,
        "diversity": diversity,
        "sampling": {
            **selection["sampling_config"],
            "labeled_cells": len(sample_cells),
            "actual_errors": len(selection["sample_ground_truth"]),
            "cells": sample_cells,
        },
        "selection": {
            "method": "highest_sample_f1",
            "selected_plan_id": selection["selected_plan_id"],
            "sample_evaluations": selection["sample_evaluations"],
        },
    }

    # ---------------------------------
    # 5. Save JSON
    # ---------------------------------

    json_path.write_text(
        json.dumps(
            record,
            indent=2,
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    markdown_path.write_text(
        render_multi_plan_markdown(record),
        encoding="utf-8",
    )

    return json_path
