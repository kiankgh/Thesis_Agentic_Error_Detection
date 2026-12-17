"""
This module contains functionalities for generating a structured error detection plan using a language model.
"""

import json
from time import perf_counter
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage

from agentic_error_detection.plan_schema import DetectionPlan, MultiPlanResponse


def generate_plan(
    profile: dict,
    instructions: str,
    model: str,
    model_kwargs: dict[str, Any] | None = None,
) -> tuple[DetectionPlan, dict]:
    """Generate a structured error detection plan."""

    profile_json = json.dumps(
        profile,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    user_prompt = f"""
Create one error-detection plan for the following dataset profile.

<DATASET_PROFILE>
{profile_json}
</DATASET_PROFILE>
"""

    llm = init_chat_model(
        model,
        **(model_kwargs or {}),
    )

    structured_llm = llm.with_structured_output(
        DetectionPlan,
        method="json_schema",
        include_raw=True,
    )

    start = perf_counter()

    response = structured_llm.invoke(
        [
            SystemMessage(content=instructions),
            HumanMessage(content=user_prompt),
        ]
    )

    llm_runtime = perf_counter() - start

    if response["parsing_error"] is not None:
        raise ValueError("Failed to generate a valid DetectionPlan") from response[
            "parsing_error"
        ]

    plan = response["parsed"]

    if not isinstance(plan, DetectionPlan):
        raise ValueError("Model returned no valid DetectionPlan")

    raw = response["raw"]
    response_metadata = raw.response_metadata or {}

    metadata = {
        "model_returned": (
            response_metadata.get("model_name") or response_metadata.get("model")
        ),
        "response_id": raw.id,
        "usage": raw.usage_metadata,
        "runtime_seconds": llm_runtime,
        "user_prompt": user_prompt,
    }

    return plan, metadata


def generate_multiple_plans(
    profile: dict,
    instructions: str,
    model: str,
    model_kwargs: dict[str, Any] | None = None,
) -> tuple[list[DetectionPlan], dict]:
    """Generate three distinct detection plans in a single LLM call."""

    profile_json = json.dumps(
        profile,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    user_prompt = f"""
Generate exactly three distinct error-detection plans for the following dataset profile.

<DATASET_PROFILE>
{profile_json}
</DATASET_PROFILE>
"""

    llm = init_chat_model(
        model,
        **(model_kwargs or {}),
    )

    structured_llm = llm.with_structured_output(
        MultiPlanResponse,
        include_raw=True,
    )

    start = perf_counter()

    response = structured_llm.invoke(
        [
            SystemMessage(content=instructions),
            HumanMessage(content=user_prompt),
        ]
    )

    llm_runtime = perf_counter() - start

    if response["parsing_error"] is not None:
        raise ValueError("Failed to generate valid candidate plans") from response[
            "parsing_error"
        ]

    result = response["parsed"]

    if not isinstance(result, MultiPlanResponse):
        raise ValueError("Model returned no valid MultiPlanResponse")

    if len(result.plans) != 3:
        raise ValueError(f"Expected exactly 3 plans, received {len(result.plans)}")

    raw = response["raw"]
    response_metadata = raw.response_metadata or {}

    metadata = {
        "model_returned": (
            response_metadata.get("model_name") or response_metadata.get("model")
        ),
        "response_id": raw.id,
        "usage": raw.usage_metadata,
        "runtime_seconds": llm_runtime,
        "user_prompt": user_prompt,
    }

    return result.plans, metadata
