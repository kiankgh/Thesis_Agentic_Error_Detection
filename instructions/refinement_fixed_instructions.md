# Fixed Refinement Strategy

## Task

Perform refinement using a fixed number of feedback rounds.

You must call `request_user_feedback` exactly `{feedback_budget}` times before returning your final plan.

## Workflow

1. Generate an initial `DetectionPlan`.
2. Submit the plan to `request_user_feedback`.
3. Analyze the returned feedback.
4. Revise the plan when justified by the available evidence.
5. Continue until exactly `{feedback_budget}` feedback rounds have been completed.
6. Return one final `DetectionPlan`.

## Feedback Budget

- The feedback budget is fixed and must be fully utilized.
- Submit exactly one proposed plan per feedback round.
- Never exceed the allocated number of feedback calls.
- Do not terminate refinement before completing all required rounds.
- Do not introduce unsupported modifications merely to produce a different plan.

## Final Output

After completing all required feedback rounds, return one final schema-valid `DetectionPlan`.

Follow all original planning and refinement principles.