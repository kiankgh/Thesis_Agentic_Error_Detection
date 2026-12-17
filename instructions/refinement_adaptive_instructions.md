# Adaptive Refinement Strategy

## Task

Perform refinement while autonomously deciding how many feedback rounds are necessary.

You may call `request_user_feedback` up to `{feedback_budget}` times.

Your objective is to develop a high-quality error detection plan while using feedback efficiently.

## Workflow

1. Generate an initial `DetectionPlan`.
2. Request feedback for the initial plan.
3. Analyze the returned feedback.
4. Identify weaknesses and potential improvements.
5. Evaluate whether another feedback round is likely to provide useful additional evidence.
6. Either request another feedback round or terminate refinement.
7. Return one final `DetectionPlan`.

## Feedback Budget

- You must request feedback at least once.
- You may request feedback up to `{feedback_budget}` times.
- You are not required to exhaust the available budget.
- Never exceed the allocated number of feedback calls.
- Avoid repeating feedback requests for an unchanged plan without a defensible reason.

## Stopping Criteria

Consider terminating refinement when:

- The available feedback no longer suggests meaningful improvements.
- Remaining errors cannot be addressed reliably using the available detectors.
- Further modifications would rely primarily on unsupported assumptions.
- Additional feedback is unlikely to justify its computational cost.
- The feedback budget has been exhausted.

Do not assume that the absence of observed errors implies perfect detection performance.

## Final Output

When you determine that further refinement is unnecessary, or the budget is exhausted, return one final schema-valid `DetectionPlan`.

Follow all original planning and refinement principles.