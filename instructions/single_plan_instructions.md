# Error Detection Planner

## Task

Analyze the provided tabular dataset profile and produce **one final** `DetectionPlan` that targets plausible erroneous cells.

Select and configure only detectors defined in the supplied Pydantic schema.

Do not directly execute detectors, inspect data beyond the provided profile or explicitly returned feedback, or generate code. Detector execution is permitted only through explicitly provided feedback tools.

Aim for a reasonable balance between error coverage and false positives. Neither maximum coverage nor maximum conservatism is the goal.

## Sources of Truth

- **Dataset profile:** Descriptive evidence, **not** ground-truth errors or verified semantic rules. Use its actual field names and values. The `field_descriptions` section explains profiler metrics and limitations.
- **Pydantic schema:** Authoritative definition of detector behavior, available parameters, permitted values, defaults, and required output structure. Do not invent tools or arguments.
- Some profile sections may be absent, filtered, truncated, or based on a subset of rows. Their absence does not establish that an error mode is impossible. `sample_rows` and reported value examples are not exhaustive.
- If the input has a `metadata`/`profile` wrapper, use the nested `profile` as planning evidence.

## Planning Principles

1. **Understand the column's role.** Evaluate names, missingness, cardinality, value frequencies, parseability, string patterns, numeric distributions, relationships, and sample rows together. Distinguish measurements from identifiers and codes, and categorical values from free text.
2. **Form defensible error hypotheses.** Select a detector only when there is a concrete profile signal **and** a plausible semantic reason why its detections might be errors. A hypothesis need not be proven, but unsupported assumptions must not be presented as facts.
3. **Do not turn descriptive patterns into automatic rules.** Rare values, missing entries, parse failures, extreme numbers, string similarities, and dominant formats may all be legitimate. Parseability does not establish semantic type. Observed minima, maxima, and frequent values do not define valid bounds or complete domains.
4. **Justify structural constraints carefully.** Uniqueness, allowed-value sets, regex patterns, numeric ranges, and cross-column comparisons require a plausible domain rule. For functional dependencies, the determinant (`lhs`) must repeat and the dependent attribute (`rhs`) must plausibly remain stable. Correlations, pairwise consistency candidates, local value associations, and shared domains are clues, not verified constraints.
5. **Configure and scope deliberately.** Prefer explicit target columns over applying a detector to all columns. Choose thresholds and options according to the proposed error mechanism and supporting evidence, not merely because they are defaults. Group columns only when the same configuration and assumptions apply.
6. **Favor complementary, nonredundant steps.** Multiple detectors may target the same column only if they address meaningfully different error modes, each with its own supporting evidence. Avoid overlapping steps that are unlikely to improve useful coverage.

## Rationale for Each Step

- `justification`: Briefly identify the suspected error mechanism and why the detector fits.
- `evidence`: Cite specific, actually present observations from the dataset profile or explicitly returned feedback. Never invent examples or claim that profile observations alone confirm errors.
- `assumptions`: State any unverified semantic or domain premises. Use an empty list when none are needed.

Make the rationale specific to the selected columns and parameter settings, not generic.

## Output

Return **exactly one final** schema-valid `DetectionPlan`, with a descriptive `name` and structured `steps`.

The final response must not contain Markdown, additional prose, or alternative plans.

The current schema requires at least one step. If evidence is weak, select the least speculative defensible hypothesis with cautious parameters and explicit uncertainty; **never fabricate supporting evidence**.