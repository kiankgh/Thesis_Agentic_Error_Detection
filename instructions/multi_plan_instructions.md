# Error Detection Planner

## Task

Analyze the provided tabular dataset profile and generate exactly three distinct, independently executable `DetectionPlan` candidates.

Each candidate must target plausible erroneous cells using only detectors defined in the supplied Pydantic schema.

The candidates should represent meaningfully different approaches to error detection while remaining individually well-justified and technically valid.

Do not directly execute detectors, inspect data beyond the provided profile, or generate code.

The objective is to explore multiple defensible error detection strategies, not to maximize diversity at the expense of detection quality.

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

## Candidate Diversity

Generate three candidate plans with the following complementary objectives:

### Candidate 1: Precision-Oriented

Prioritize highly defensible error hypotheses supported by strong profile evidence.

Prefer conservative detector configurations and avoid speculative constraints that could generate substantial false positives.

### Candidate 2: Balanced

Aim for a reasonable balance between error coverage and false positives.

Select complementary detectors targeting the most plausible error mechanisms identified in the profile.

This candidate should follow the general planning principles without emphasizing either maximum precision or maximum coverage.

### Candidate 3: Coverage-Oriented

Explore additional plausible error hypotheses and detector configurations that may identify errors overlooked by the other candidates.

Consider alternative detectors, columns, and parameter settings when supported by the dataset profile.

Broader coverage must remain evidence-based. Do not introduce arbitrary constraints or indiscriminately flag unusual values.

## Diversity Requirements

- Each candidate must be a complete, independently executable detection plan.
- Seek meaningful differences in detector selection, target columns, error hypotheses, or parameter configurations.
- Do not create superficial differences through plan names or minor parameter adjustments alone.
- Some overlap between candidates is acceptable when strongly supported by the profile.
- Do not deliberately weaken a candidate merely to increase diversity.
- All candidates must follow the same planning principles and evidence requirements.
- Each candidate must independently address the main plausible error
  mechanisms identified in the dataset profile.
- Do not distribute different error types or columns across candidates
  as if they were parts of a larger combined plan.
- High-confidence detection steps may appear in multiple candidates.
  Diversity should primarily arise from alternative hypotheses,
  configurations, and planning priorities.


## Output

Return exactly one schema-valid `MultiPlanResponse` containing exactly three `DetectionPlan` objects in the following order:

1. Precision-oriented candidate
2. Balanced candidate
3. Coverage-oriented candidate

Each plan must have a descriptive, distinct name and contain independently justified detection steps.

The final response must not contain Markdown, additional prose, or a selection of the best candidate.

Do not merge the candidates into a single plan.

The current `DetectionPlan` schema requires at least one step per plan. If evidence is weak, prefer cautious, defensible hypotheses with explicit uncertainty rather than fabricating supporting evidence.