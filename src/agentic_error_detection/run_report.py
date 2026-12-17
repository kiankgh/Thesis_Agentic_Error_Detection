"""Readable Markdown reports for saved detection runs.

The JSON record remains the canonical machine-readable experiment artifact.
"""

import json
from pathlib import Path
from typing import Any


def _text(value: Any) -> str:
    """Keep free-text values on one line and safe inside Markdown tables."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return " ".join(str(value).split()).replace("|", "\\|")


def _number(value: Any, decimals: int = 0) -> str:
    if value is None:
        return "—"
    return f"{value:,.{decimals}f}" if decimals else f"{value:,}"


def _metric_table(evaluation: dict) -> list[str]:
    rows = [
        ("Ground-truth errors", _number(evaluation.get("ground_truth_errors"))),
        ("True positives", _number(evaluation.get("true_positives"))),
        ("False positives", _number(evaluation.get("false_positives"))),
        ("False negatives", _number(evaluation.get("false_negatives"))),
        ("Precision", _number(evaluation.get("precision"), 4)),
        ("Recall", _number(evaluation.get("recall"), 4)),
        ("F1", _number(evaluation.get("f1"), 4)),
    ]
    return ["| Metric | Value |", "| --- | ---: |"] + [
        f"| {metric} | {value} |" for metric, value in rows
    ]


def _parameters(params: dict) -> list[str]:
    if not params:
        return ["- None"]

    lines = []
    for key, value in params.items():
        if (
            isinstance(value, list)
            and value
            and all(isinstance(x, dict) for x in value)
        ):
            lines.append(f"- **`{_text(key)}`:**")
            for item in value:
                if "lhs" in item and "rhs" in item:
                    left = ", ".join(map(str, item["lhs"]))
                    lines.append(f"  - `{_text(left)}` → `{_text(item['rhs'])}`")
                else:
                    lines.append(
                        f"  - `{_text(json.dumps(item, ensure_ascii=False, default=str))}`"
                    )
        elif isinstance(value, (dict, list)):
            rendered = json.dumps(value, ensure_ascii=False, default=str)
            lines.append(f"- **`{_text(key)}`:** `{_text(rendered)}`")
        else:
            lines.append(f"- **`{_text(key)}`:** `{_text(value)}`")
    return lines


def _bullet_values(values: list) -> list[str]:
    return [f"- {_text(value)}" for value in values] if values else ["- None"]


def _analysis_section(
    title: str, analysis: dict | None, *, false_positive: bool
) -> list[str]:
    """Render an optional capped error breakdown for a run report."""
    if analysis is None:
        return []  # Compatibility with older JSON runs.

    lines = [f"### {title}", "", f"**Total:** {_number(analysis.get('total'))}", ""]
    columns = analysis.get("by_column") or []
    if columns:
        lines += [
            "**Most affected columns**",
            "",
            "| Column | Count | Share of errors |",
            "| --- | ---: | ---: |",
        ]
        for entry in columns:
            lines.append(
                f"| `{_text(entry.get('column'))}` | {_number(entry.get('count'))} | "
                f"{_number(entry.get('percentage'), 2)}% |"
            )
        lines += ["", "*Only the highest-count columns are shown.*", ""]

    examples = analysis.get("examples") or []
    if examples:
        lines += [
            f"**Example cells (up to {analysis.get('example_limit', 10)})**",
            "",
        ]
        if false_positive:
            lines += [
                "| Row index | Column | Flagged value | Detectors |",
                "| --- | --- | --- | --- |",
            ]
            for example in examples:
                names = ", ".join(example.get("flagged_by") or []) or "—"
                lines.append(
                    f"| {_text(example.get('row_index'))} | "
                    f"`{_text(example.get('column'))}` | "
                    f"{_text(example.get('dirty_value'))} | {_text(names)} |"
                )
        else:
            lines += [
                "| Row index | Column | Dirty value | Clean reference |",
                "| --- | --- | --- | --- |",
            ]
            for example in examples:
                lines.append(
                    f"| {_text(example.get('row_index'))} | "
                    f"`{_text(example.get('column'))}` | "
                    f"{_text(example.get('dirty_value'))} | "
                    f"{_text(example.get('reference_value'))} |"
                )
        lines += ["", "*— indicates unavailable values or a missing value.*", ""]
    elif analysis.get("total", 0) == 0:
        lines += ["No errors in this category.", ""]
    return lines


def _refinement_section(refinement: dict | None) -> list[str]:
    """Render a summary of all refinement iterations."""

    if refinement is None:
        return []

    lines = [
        "## Refinement History",
        "",
        f"**Plan versions:** {refinement['number_of_plan_versions']}",
        f"**Refinement iterations:** "
        f"{refinement['number_of_refinement_iterations']}",
        f"**Feedback rounds:** {refinement['number_of_feedback_rounds']}",
        "",
        "### Plan Evolution",
        "",
        "| Iteration | Plan | Detections | Precision | Recall | F1 | ΔF1 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for iteration in refinement["iterations"]:

        delta = iteration["delta_f1_previous"]

        delta_text = f"{delta:+.4f}" if delta is not None else "—"

        lines.append(
            f"| [{iteration['iteration']}]({iteration['markdown_path']}) "
            f"| {_text(iteration['plan_name'])} "
            f"| {_number(iteration['number_of_detections'])} "
            f"| {_number(iteration['precision'], 4)} "
            f"| {_number(iteration['recall'], 4)} "
            f"| {_number(iteration['f1'], 4)} "
            f"| {delta_text} |"
        )

    lines.extend(
        [
            "",
            "### Feedback Rounds",
            "",
            "| Round | After Iteration | Labeled Cells | TP | FP | FN | TN |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for feedback in refinement["feedback_rounds"]:

        counts = feedback["label_counts"]

        lines.append(
            f"| [{feedback['round_index']}]({feedback['markdown_path']}) "
            f"| {feedback['after_plan_iteration']} "
            f"| {feedback['labeled_cells']} "
            f"| {counts['TP']} "
            f"| {counts['FP']} "
            f"| {counts['FN']} "
            f"| {counts['TN']} |"
        )

    comparison = refinement["initial_to_final"]

    lines.extend(
        [
            "",
            "*Feedback counts refer to a non-representative sample.*",
            "",
            "### Initial vs. Final Plan",
            "",
            "| Metric | Change |",
            "| --- | ---: |",
            f"| Precision | {comparison['delta_precision']:+.4f} |",
            f"| Recall | {comparison['delta_recall']:+.4f} |",
            f"| F1 | {comparison['delta_f1']:+.4f} |",
            f"| True Positives | {comparison['delta_tp']:+d} |",
            f"| False Positives | {comparison['delta_fp']:+d} |",
            f"| False Negatives | {comparison['delta_fn']:+d} |",
            "",
        ]
    )

    return lines


def render_run_markdown(run: dict) -> str:
    """Render one existing experiment-logging run dictionary as Markdown."""
    metadata = run.get("run", {})
    output = run.get("output", {})
    evaluation = run.get("evaluation", {})
    llm = run.get("llm", {})
    runtime = run.get("runtime", {})
    plan = output.get("plan", {})
    steps = output.get("steps", [])
    plan_steps = plan.get("steps", [])

    lines = [
        f"# Detection run: {_text(metadata.get('dataset'))}",
        "",
        "## Run metadata",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Run ID | `{_text(metadata.get('run_id'))}` |",
        f"| Created at | {_text(metadata.get('created_at'))} |",
        f"| Dataset | {_text(metadata.get('dataset'))} |",
        f"| Planner model | {_text(metadata.get('planner_model'))} |",
        f"| Plan | {_text(plan.get('name'))} |",
        f"| Profile hash | `{_text(run.get('input', {}).get('profile_hash'))}` |",
        f"| Git commit | `{_text(metadata.get('git_commit'))}` |",
        f"| Uncommitted changes | {_text(metadata.get('git_dirty'))} |",
        "",
        "## Overall evaluation",
        "",
        f"**Flagged cells:** {_number(output.get('number_of_detections'))}",
        "",
        *_metric_table(evaluation),
        "",
        *_refinement_section(run.get("refinement_summary")),
        *(
            ["## False-positive / false-negative analysis", ""]
            if (
                "false_positive_analysis" in evaluation
                or "false_negative_analysis" in evaluation
            )
            else []
        ),
        *_analysis_section(
            "False positives",
            evaluation.get("false_positive_analysis"),
            false_positive=True,
        ),
        *_analysis_section(
            "False negatives",
            evaluation.get("false_negative_analysis"),
            false_positive=False,
        ),
        "## Detector results",
        "",
        "| # | Detector | Detections | TP | FP | FN | Precision | Recall | F1 | Runtime (s) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for step in steps:
        lines.append(
            f"| {step['step_index'] + 1} | `{_text(step.get('detector'))}` | "
            f"{_number(step.get('number_of_detections'))} | "
            f"{_number(step.get('true_positives'))} | "
            f"{_number(step.get('false_positives'))} | "
            f"{_number(step.get('false_negatives'))} | "
            f"{_number(step.get('precision'), 4)} | "
            f"{_number(step.get('recall'), 4)} | "
            f"{_number(step.get('f1'), 4)} | "
            f"{_number(step.get('runtime_seconds'), 3)} |"
        )

    lines += [
        "",
        "*Individual step results can overlap. The overall result counts each "
        "detected cell only once.*",
        "",
        "## Detection plan",
        "",
    ]

    for index, step in enumerate(plan_steps, start=1):
        rationale = step.get("rationale") or {}
        lines += [
            f"### {index}. `{_text(step.get('detector'))}`",
            "",
            f"**Justification:** {_text(rationale.get('justification'))}",
            "",
            "**Profile evidence**",
            "",
            *_bullet_values(rationale.get("evidence") or []),
            "",
            "**Assumptions**",
            "",
            *_bullet_values(rationale.get("assumptions") or []),
            "",
            "**Parameters**",
            "",
            *_parameters(step.get("params") or {}),
            "",
        ]

    lines += [
        "## LLM usage",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Calls | {_number(llm.get('number_of_calls'))} |",
        f"| Input tokens | {_number(llm.get('total_input_tokens'))} |",
        f"| Output tokens | {_number(llm.get('total_output_tokens'))} |",
        f"| Total tokens | {_number(llm.get('total_tokens'))} |",
        f"| LLM runtime (s) | {_number(llm.get('total_runtime_seconds'), 3)} |",
        "",
    ]

    calls = llm.get("calls") or []
    if calls:
        lines += [
            "### Individual LLM calls",
            "",
            "| # | Purpose | Model requested | Model returned | Input tokens | Output tokens | Runtime (s) | Instructions hash |",
            "| ---: | --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
        for index, call in enumerate(calls, start=1):
            usage = call.get("usage") or {}
            lines.append(
                f"| {index} | {_text(call.get('purpose'))} | "
                f"{_text(call.get('model_requested'))} | "
                f"{_text(call.get('model_returned'))} | "
                f"{_number(usage.get('input_tokens'))} | "
                f"{_number(usage.get('output_tokens'))} | "
                f"{_number(call.get('runtime_seconds'), 3)} | "
                f"`{_text(call.get('instructions_hash'))}` |"
            )
        lines.append("")

    lines += [
        "## Runtime",
        "",
        "| Component | Seconds |",
        "| --- | ---: |",
        f"| Total | {_number(runtime.get('total_runtime_seconds'), 3)} |",
        f"| Profiling | {_number(runtime.get('profile_runtime_seconds'), 3)} |",
        f"| LLM | {_number(runtime.get('llm_runtime_seconds'), 3)} |",
        "",
        "## Notes",
        "",
        _text(run.get("notes")) if run.get("notes") else "None.",
        "",
        "*This is a human-readable summary. The matching JSON file retains "
        "the complete structured run data, including LLM call records.*",
        "",
    ]
    return "\n".join(lines)


def backfill_run_markdown(run_dir: Path | None = None) -> int:
    """Create missing Markdown reports for earlier JSON runs (without overwriting)."""
    if run_dir is None:
        run_dir = Path(__file__).resolve().parents[2] / "results" / "runs"
    count = 0

    json_files = [
        *run_dir.glob("run_*.json"),
        *run_dir.glob("run_*/run.json"),
    ]
    for json_file in sorted(json_files):
        markdown_file = json_file.with_suffix(".md")
        if markdown_file.exists():
            continue
        record = json.loads(json_file.read_text(encoding="utf-8"))
        markdown_file.write_text(render_run_markdown(record), encoding="utf-8")
        count += 1
    return count


def render_plan_iteration_markdown(record: dict) -> str:
    """Render the results of one plan iteration as Markdown."""

    output = record["output"]
    evaluation = record["evaluation"]
    plan = output["plan"]

    lines = [
        f"# Plan Iteration {record['iteration']}: {_text(plan.get('name'))}",
        "",
        "## Evaluation",
        "",
        f"**Detected cells:** {_number(output['number_of_detections'])}",
        "",
        *_metric_table(evaluation),
        "",
        "## Detector Results",
        "",
        "| # | Detector | Detections | Precision | Recall | F1 | Runtime (s) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for step in output["steps"]:
        lines.append(
            f"| {step['step_index'] + 1} "
            f"| `{_text(step['detector'])}` "
            f"| {_number(step['number_of_detections'])} "
            f"| {_number(step['precision'], 4)} "
            f"| {_number(step['recall'], 4)} "
            f"| {_number(step['f1'], 4)} "
            f"| {_number(step['runtime_seconds'], 3)} |"
        )

    lines.extend(
        [
            "",
            "## Detection Plan",
            "",
            "```json",
            json.dumps(plan, indent=2, ensure_ascii=False, default=str),
            "```",
            "",
        ]
    )

    return "\n".join(lines)


def render_feedback_round_markdown(
    record: dict,
    feedback_payload: str,
) -> str:
    """Render a cell-based feedback round as Markdown."""

    counts = record["label_counts"]

    formatted_feedback = json.dumps(
        json.loads(feedback_payload),
        indent=2,
        ensure_ascii=False,
    )

    lines = [
        f"# Feedback Round {record['round_index']}",
        "",
        f"**After plan iteration:** {record['after_plan_iteration']}",
        f"**Sampled rows:** {record['sampled_rows']}",
        f"**Labeled cells:** {record['labeled_cells']}",
        f"**Detected cells:** {record['sampled_detected_cells']}",
        f"**Undetected cells:** {record['sampled_undetected_cells']}",
        "",
        "## Label Distribution",
        "",
        "| TP | FP | FN | TN |",
        "| ---: | ---: | ---: | ---: |",
        f"| {counts['TP']} | {counts['FP']} | " f"{counts['FN']} | {counts['TN']} |",
        "",
        "## Sampling Configuration",
        "",
        "```json",
        json.dumps(record["sampling"], indent=2, ensure_ascii=False),
        "```",
        "",
        "## Feedback Returned to Agent",
        "",
        "````json",
        formatted_feedback,
        "````",
        "",
    ]

    return "\n".join(lines)


def render_multi_plan_markdown(record: dict) -> str:
    """Render a complete multi-plan experiment report."""

    run = record["run"]
    generation = record["generation"]
    usage = generation.get("usage") or {}

    candidates = record["candidates"]
    diversity = record["diversity"]
    sampling = record["sampling"]
    selection = record["selection"]

    selected_id = selection["selected_plan_id"]

    # ---------------------------------
    # 1. Metadata
    # ---------------------------------

    lines = [
        f"# Multi-Plan Report: {_text(run['dataset'])}",
        "",
        "## Run Metadata",
        "",
        f"- **Run ID:** `{_text(run['run_id'])}`",
        f"- **Created at:** {_text(run['created_at'])}",
        f"- **Planner model:** `{_text(run['planner_model'])}`",
        f"- **Generated candidates:** {len(candidates)}",
        f"- **LLM runtime:** {_number(generation.get('runtime_seconds'), 3)} s",
        f"- **Input tokens:** {_number(usage.get('input_tokens'))}",
        f"- **Output tokens:** {_number(usage.get('output_tokens'))}",
        f"- **Total tokens:** {_number(usage.get('total_tokens'))}",
        "",
    ]

    # ---------------------------------
    # 2. Diversity
    # ---------------------------------

    lines += [
        "## Plan Diversity",
        "",
        "| Plan A | Plan B | Structural Diversity | Behavioral Diversity |",
        "| ---: | ---: | ---: | ---: |",
    ]

    for entry in diversity:
        lines.append(
            f"| {entry['plan_a']} "
            f"| {entry['plan_b']} "
            f"| {_number(entry['structural_diversity'], 4)} "
            f"| {_number(entry['behavioral_diversity'], 4)} |"
        )

    lines.append("")

    # ---------------------------------
    # 3. Sampling
    # ---------------------------------

    lines += [
        "## Feedback Sample",
        "",
        f"- **Requested budget:** {sampling['sample_size']} cells",
        f"- **Labeled cells:** {sampling['labeled_cells']}",
        f"- **Actual errors in sample:** {sampling['actual_errors']}",
        f"- **Random state:** {sampling['random_state']}",
        "",
    ]

    # ---------------------------------
    # 4. Sample evaluations
    # ---------------------------------

    lines += [
        "## Sample Evaluation",
        "",
        "| Plan | TP | FP | FN | TN | Precision | Recall | F1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for candidate in candidates:
        metrics = candidate["sample_evaluation"] or {}

        plan_id = candidate["plan_id"]
        label = f"**{plan_id}**" if plan_id == selected_id else str(plan_id)

        lines.append(
            f"| {label} "
            f"| {_number(metrics.get('true_positives'))} "
            f"| {_number(metrics.get('false_positives'))} "
            f"| {_number(metrics.get('false_negatives'))} "
            f"| {_number(metrics.get('true_negatives'))} "
            f"| {_number(metrics.get('precision'), 4)} "
            f"| {_number(metrics.get('recall'), 4)} "
            f"| {_number(metrics.get('f1'), 4)} |"
        )

    lines += [
        "",
        "*The sample is detection-enriched and may not represent "
        "the overall error distribution.*",
        "",
    ]

    # ---------------------------------
    # 5. Selection
    # ---------------------------------

    selected_candidate = next(
        candidate for candidate in candidates if candidate["plan_id"] == selected_id
    )

    sample_metrics = selected_candidate["sample_evaluation"] or {}
    full_metrics = selected_candidate["full_evaluation"] or {}

    lines += [
        "## Plan Selection",
        "",
        f"**Selected plan:** {selected_id} — "
        f"{_text(selected_candidate['plan']['name'])}",
        "",
        f"**Selection method:** `{_text(selection['method'])}`",
        "",
        f"- Sample F1: {_number(sample_metrics.get('f1'), 4)}",
        f"- Full-dataset F1: {_number(full_metrics.get('f1'), 4)}",
        "",
        "*Selection uses only the labeled sample. "
        "Full-dataset metrics are calculated afterward for evaluation.*",
        "",
    ]

    # ---------------------------------
    # 6. Full evaluations
    # ---------------------------------

    lines += [
        "## Full Dataset Evaluation",
        "",
        "| Plan | Detections | TP | FP | FN | Precision | Recall | F1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for candidate in candidates:
        metrics = candidate["full_evaluation"] or {}

        plan_id = candidate["plan_id"]
        label = f"**{plan_id}**" if plan_id == selected_id else str(plan_id)

        lines.append(
            f"| {label} "
            f"| {_number(candidate['number_of_detections'])} "
            f"| {_number(metrics.get('true_positives'))} "
            f"| {_number(metrics.get('false_positives'))} "
            f"| {_number(metrics.get('false_negatives'))} "
            f"| {_number(metrics.get('precision'), 4)} "
            f"| {_number(metrics.get('recall'), 4)} "
            f"| {_number(metrics.get('f1'), 4)} |"
        )

    lines.append("")

    # ---------------------------------
    # 7. Initial detection plans
    # ---------------------------------

    lines += [
        "## Generated Detection Plans",
        "",
    ]

    for candidate in candidates:

        plan = candidate["plan"]
        plan_id = candidate["plan_id"]

        selected_marker = " (Selected)" if plan_id == selected_id else ""

        lines += [
            f"### Plan {plan_id}: {_text(plan['name'])}{selected_marker}",
            "",
            f"**Execution error:** {_text(candidate['execution_error'])}",
            "",
            f"**Detected cells:** {_number(candidate['number_of_detections'])}",
            "",
            "#### Detection Steps",
            "",
            "| # | Detector | Detections | Runtime (s) |",
            "| ---: | --- | ---: | ---: |",
        ]

        for step in candidate["step_results"]:
            lines.append(
                f"| {step['step_index'] + 1} "
                f"| `{_text(step['detector'])}` "
                f"| {_number(step['number_of_detections'])} "
                f"| {_number(step['runtime_seconds'], 3)} |"
            )

        lines += [
            "",
            "#### Complete Detection Plan",
            "",
            "```json",
            json.dumps(
                plan,
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            "```",
            "",
        ]

    lines += [
        "*The accompanying JSON file additionally contains all sampled "
        "cell locations, oracle labels, and per-plan detection attribution.*",
        "",
    ]

    return "\n".join(lines)
