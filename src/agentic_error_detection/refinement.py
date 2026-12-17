"""
This module contains functionalities for refining the detection plan based on user feedback.
It provides tools to execute a detection plan, sample rows for feedback, label the sampled rows, and summarize
the feedback for further refinement of the detection plan.
"""

from time import perf_counter
from pathlib import Path
from typing import Any, Literal
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ToolCallLimitMiddleware,
    ModelCallLimitMiddleware,
    ModelResponse,
    wrap_model_call,
    ModelRequest,
)
from langchain_core.tools import BaseTool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain.agents.structured_output import ProviderStrategy

import pandas as pd
from langchain.tools import tool

from agentic_error_detection.plan_schema import DetectionPlan
from agentic_error_detection.plans import execute_plan
from agentic_error_detection.feedback import (
    select_feedback_cells,
    label_feedback_cells,
    format_feedback_cells,
)
from agentic_error_detection.experiment_logging import (
    RunContext,
    save_plan_iteration,
    save_feedback_round,
)


import json
import re


def make_feedback_tool(
    *,
    dirty: pd.DataFrame,
    clean: pd.DataFrame,
    ground_truth: set,
    run_context: RunContext,
    sample_size: int = 50,
    random_state: int = 2026,
    include_row_context: bool = False,
):
    """Create a cell-based feedback tool for one refinement run."""

    round_index = 0
    excluded_cells = set()

    @tool
    def request_user_feedback(plan: DetectionPlan) -> str:
        """Execute a detection plan and return labeled cell feedback."""

        nonlocal round_index

        plan = DetectionPlan.model_validate(plan)

        start_time = perf_counter()
        detections, step_results = execute_plan(dirty, plan)
        execution_runtime = perf_counter() - start_time

        save_plan_iteration(
            run_path=run_context.run_path,
            iteration=round_index,
            plan=plan,
            detections=detections,
            step_results=step_results,
            ground_truth=ground_truth,
            dirty_df=dirty,
            clean_df=clean,
            execution_runtime_seconds=execution_runtime,
        )

        feedback_cells = select_feedback_cells(
            df=dirty,
            step_results=step_results,
            sample_size=sample_size,
            random_state=random_state + round_index,
            excluded_cells=excluded_cells,
        )

        if not feedback_cells:
            raise RuntimeError("No unlabeled cells available for feedback.")

        feedback_labels = label_feedback_cells(
            dirty=dirty,
            clean=clean,
            feedback_cells=feedback_cells,
            detections=detections,
            ground_truth=ground_truth,
            step_results=step_results,
        )

        # Format complete feedback for the agent
        feedback_payload = format_feedback_cells(
            feedback_labels=feedback_labels,
            dirty=dirty,
            include_row_context=include_row_context,
        )

        save_feedback_round(
            run_path=run_context.run_path,
            round_index=round_index,
            after_plan_iteration=round_index,
            feedback_cells=feedback_cells,
            feedback_labels=feedback_labels,
            feedback_payload=feedback_payload,
            sampling_config={
                "strategy": "cell_based_diversity_sampling",
                "sample_size": sample_size,
                "random_state": random_state + round_index,
                "include_row_context": include_row_context,
                "previously_labeled_cells": len(excluded_cells),
            },
        )

        excluded_cells.update(feedback_cells)
        round_index += 1

        return feedback_payload

    return request_user_feedback


def create_refinement_agent(
    *,
    model: str,
    feedback_tool: BaseTool,
    instructions_dir: Path,
    strategy: Literal["fixed", "adaptive"],
    feedback_budget: int,
    model_kwargs: dict[str, Any] | None = None,
):
    """Create a refinement agent with the selected feedback strategy."""

    if feedback_budget < 1:
        raise ValueError("feedback_budget must be at least 1")

    strategy_files = {
        "fixed": "refinement_fixed_instructions.md",
        "adaptive": "refinement_adaptive_instructions.md",
    }

    base_instructions = (instructions_dir / "single_plan_instructions.md").read_text(
        encoding="utf-8"
    )

    refinement_instructions = (
        instructions_dir / "refinement_instructions.md"
    ).read_text(encoding="utf-8")

    strategy_instructions = (instructions_dir / strategy_files[strategy]).read_text(
        encoding="utf-8"
    )

    strategy_instructions = strategy_instructions.replace(
        "{feedback_budget}",
        str(feedback_budget),
    )

    instructions = "\n\n".join(
        [
            base_instructions,
            refinement_instructions,
            strategy_instructions,
        ]
    )

    llm = init_chat_model(
        model,
        **(model_kwargs or {}),
    )

    model_call_runtimes: list[float] = []

    @wrap_model_call
    def enforce_feedback_order(
        request: ModelRequest,
        handler,
    ) -> ModelResponse:

        feedback_count = sum(
            isinstance(message, ToolMessage) and message.name == feedback_tool.name
            for message in request.state["messages"]
        )

        must_request_feedback = (
            strategy == "fixed" and feedback_count < feedback_budget
        ) or (strategy == "adaptive" and feedback_count == 0)

        if must_request_feedback:
            request = request.override(
                tools=[feedback_tool],
                response_format=None,
                tool_choice=feedback_tool.name,
            )

        elif strategy == "fixed":
            request = request.override(
                tools=[],
                tool_choice=None,
            )

        start = perf_counter()
        response = handler(request)
        model_call_runtimes.append(perf_counter() - start)

        return response

    agent = create_agent(
        model=llm,
        tools=[feedback_tool],
        system_prompt=instructions,
        response_format=ProviderStrategy(
            schema=DetectionPlan,
            strict=True,
        ),
        middleware=[
            enforce_feedback_order,
            ToolCallLimitMiddleware(
                tool_name=feedback_tool.name,
                run_limit=feedback_budget,
                exit_behavior="error",
            ),
            ModelCallLimitMiddleware(
                run_limit=3 * feedback_budget + 3,
                exit_behavior="error",
            ),
        ],
    )

    return agent, instructions, model_call_runtimes


def generate_refined_plan(
    *,
    profile: dict,
    dirty: pd.DataFrame,
    clean: pd.DataFrame,
    ground_truth: set,
    run_context: RunContext,
    instructions_dir: Path,
    model: str,
    strategy: Literal["fixed", "adaptive"],
    feedback_budget: int,
    model_kwargs: dict[str, Any] | None = None,
    sample_size: int = 50,
    random_state: int = 2026,
    include_row_context: bool = False,
) -> tuple[DetectionPlan, dict]:
    """Generate a refined detection plan using an agent and user feedback."""

    feedback_tool = make_feedback_tool(
        dirty=dirty,
        clean=clean,
        ground_truth=ground_truth,
        run_context=run_context,
        sample_size=sample_size,
        random_state=random_state,
        include_row_context=include_row_context,
    )

    agent, instructions, model_call_runtimes = create_refinement_agent(
        model=model,
        feedback_tool=feedback_tool,
        instructions_dir=instructions_dir,
        strategy=strategy,
        feedback_budget=feedback_budget,
        model_kwargs=model_kwargs,
    )

    profile_json = json.dumps(
        profile,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    user_prompt = f"""
Create an error-detection plan for the following dataset profile.

<DATASET_PROFILE>
{profile_json}
</DATASET_PROFILE>
"""

    start = perf_counter()

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(content=user_prompt),
            ]
        },
        config={
            "run_name": run_context.run_id,
            "tags": ["refinement", strategy],
            "metadata": {
                "run_id": run_context.run_id,
                "dataset": run_context.dataset_name,
                "refinement_strategy": strategy,
                "feedback_budget": feedback_budget,
                "cell_budget_per_round": sample_size,
                "include_row_context": include_row_context,
            },
        },
    )

    agent_runtime = perf_counter() - start

    plan = result["structured_response"]

    if not isinstance(plan, DetectionPlan):
        raise ValueError("Agent did not return a valid DetectionPlan")

    feedback_dir = run_context.run_path / "feedback"

    feedback_calls_used = sum(
        1
        for path in feedback_dir.glob("round_*.json")
        if re.fullmatch(r"round_\d+", path.stem)
    )

    if strategy == "fixed":
        valid = feedback_calls_used == feedback_budget
    else:
        valid = 1 <= feedback_calls_used <= feedback_budget

    if not valid:
        raise RuntimeError(
            f"Invalid feedback count: {feedback_calls_used} "
            f"for strategy '{strategy}' with budget {feedback_budget}."
        )

    metadata = {
        "messages": result["messages"],
        "instructions": instructions,
        "user_prompt": user_prompt,
        "runtime_seconds": agent_runtime,
        "feedback_calls_used": feedback_calls_used,
        "feedback_tool_name": feedback_tool.name,
        "model_call_runtimes": model_call_runtimes,
    }

    return plan, metadata
