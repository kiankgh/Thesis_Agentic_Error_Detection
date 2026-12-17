# Refinement Extension

## Task

Extend the error detection planning process by incorporating simulated user feedback.

The objective remains unchanged: produce one final `DetectionPlan` that achieves a reasonable balance between error coverage and false positives.

Use the `request_user_feedback` tool to evaluate proposed detection plans and obtain feedback on sampled dataset cells.

## Additional Source of Truth

- **User feedback:** The feedback tool provides labels and observations for a limited sample of dataset cells.
- Feedback can confirm correct and incorrect detections within the sampled cells, but it does not establish the performance of the plan on the entire dataset.
- Do not assume that the feedback sample is representative of the complete dataset.
- Never infer or invent global evaluation metrics from the returned feedback.

The original dataset profile and Pydantic schema remain authoritative for planning and detector configuration.

## Feedback Label Semantics

A positive prediction means that a cell is flagged as erroneous.

- TP (True Positive): An erroneous cell correctly flagged.
- FP (False Positive): A valid cell incorrectly flagged.
- FN (False Negative): An erroneous cell not flagged.
- TN (True Negative): A valid cell correctly left unflagged.

## Refinement Workflow

1. Construct an initial `DetectionPlan` using the original planning principles.
2. Submit the proposed plan to `request_user_feedback` when required by the active refinement strategy.
3. Analyze the returned feedback, paying particular attention to false positives, false negatives, and correctly detected errors.
4. Identify potentially useful modifications to the plan.
5. Revise detector selection, configuration, or scope only when supported by the available evidence.
6. Repeat this process according to the active refinement strategy.
7. Return one final `DetectionPlan`.

## Refinement Principles

- Treat feedback as additional evidence, not as an instruction to optimize exclusively for the sampled cells.
- Avoid introducing overly specific rules that merely fit individual feedback examples.
- Preserve defensible detectors unless feedback provides a reason to modify or remove them.
- Changes are not mandatory when the evidence does not justify them.
- Continue distinguishing observed evidence from unverified semantic assumptions.

## Final Output

Return exactly one final schema-valid `DetectionPlan`.

Whenever user feedback influences the selection, configuration, or scope of a detector step, explicitly reference the relevant feedback observations (e.g., TP/FP/FN counts or specific examples) in that step's `evidence` field. Do not attribute decisions to feedback unless the feedback actually supported them.

The final plan must follow the same structural and rationale requirements as the original planning task.

Incorporate relevant feedback evidence into the justifications where appropriate.

Do not include Markdown, additional prose, or alternative plans.