"""
Stores pydantic schema for the detection plan and its steps.
Each detector and its parameters are represented as a separate class, and the plan is a list of these steps.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ColumnName = Annotated[str, Field(min_length=1)]


ColumnList = Annotated[list[ColumnName], Field(min_length=1)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MissingValueParams(StrictModel):
    columns: ColumnList | None = Field(
        default=None,
        description=("Columns to inspect. None applies the detector to all columns."),
    )
    missing_tokens: list[str] | None = Field(
        default=None,
        description=(
            "Additional strings to treat as missing. "
            "Matching is case-insensitive and ignores surrounding whitespace. "
            "Only specify tokens when there is evidence that they represent "
            "missing information."
        ),
    )


class RareValueParams(StrictModel):
    columns: ColumnList | None = Field(
        default=None,
        description=("Columns to inspect. None applies the detector to all columns."),
    )
    threshold: float = Field(
        default=0.01,
        ge=0,
        le=1,
        description=(
            "Maximum relative frequency threshold. Values occurring "
            "strictly less frequently than this threshold are flagged. "
            "Frequencies are calculated per column, excluding null values."
        ),
    )


class IQRParams(StrictModel):
    columns: ColumnList | None = Field(
        default=None,
        description=(
            "Columns to inspect. None applies the detector to all columns. "
            "Only successfully parsed numeric values are considered."
        ),
    )
    multiplier: float = Field(
        default=1.5,
        gt=0,
        description=(
            "Controls the outlier boundaries. "
            "Q1 - multiplier * IQR and Q3 + multiplier * IQR define the lower and upper bounds, respectively. "
            "Larger values produce less sensitive detection"
        ),
    )


class FunctionalDependency(StrictModel):
    """
    Defines a proposed functional dependency lhs -> rhs.
    Rows sharing the same lhs values are expected to have the same rhs value.
    """

    lhs: ColumnList = Field(
        description=(
            "One or more determinant columns. The combination of "
            "their values defines the group to compare."
        )
    )
    rhs: ColumnName = Field(
        description=(
            "Dependent column expected to have a consistent value "
            "within each group defined by the lhs columns."
        )
    )


class FDParams(StrictModel):
    fds: list[FunctionalDependency] = Field(
        min_length=1,
        description=(
            "Functional dependencies to check."
            "Each dependency must be supported by repeated lhs values and a plausible "
            "reason for rhs consistency."
        ),
    )


class TypeViolationParams(StrictModel):
    columns: ColumnList | None = Field(
        default=None,
        description=("Columns to inspect. None applies the detector to all columns."),
    )
    expected_type: Literal["numeric", "integer", "boolean", "date"] = Field(
        default="numeric",
        description=(
            "Expected technical data type. Numeric accepts parseable numbers; "
            "integer requires numerically integral values, including '1.0'; "
            "boolean accepts only true, false, 0, and 1 (case-insensitive); "
            "date requires successful datetime parsing. "
            "Choose according to column semantics, not parseability alone."
        ),
    )
    date_format: str = Field(
        default="mixed",
        description=(
            "Expected date format, e.g. '%Y-%m-%d' or '%m/%d/%y'. "
            "Use 'mixed' when multiple formats are valid. "
            "Only relevant when expected_type='date'."
        ),
    )


class PatternViolationParams(StrictModel):
    pattern: str = Field(
        description=(
            "Python regular expression defining the expected complete "
            "string format. The entire value must match the regex. "
            "Use a general pattern supported by the observed values,"
            "rather than overfitting to a few examples."
        )
    )
    columns: ColumnList | None = Field(
        default=None,
        description=("Columns to inspect. None applies the detector to all columns."),
    )


class RangeViolationParams(StrictModel):
    min_value: float | None = Field(
        default=None,
        description=(
            "Inclusive lower validity bound. Values strictly below "
            "this threshold are flagged. Specify only when supported "
            "by a plausible semantic or domain constraint."
        ),
    )
    max_value: float | None = Field(
        default=None,
        description=(
            "Inclusive upper validity bound. Values strictly above "
            "this threshold are flagged. Specify only when supported "
            "by a plausible semantic or domain constraint."
        ),
    )
    columns: ColumnList | None = Field(
        default=None,
        description=(
            "Columns to inspect. None applies the detector to all columns. "
            "Only successfully parsed numeric values are considered."
        ),
    )

    @model_validator(mode="after")
    def validate_range(self):
        if self.min_value is None and self.max_value is None:
            raise ValueError(
                "At least one of min_value or max_value must be specified. "
            )

        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError("min_value cannot be greater than max_value.")

        return self


KeepOption = Literal["first", "last", False]


class UniquenessViolationParams(StrictModel):
    columns: ColumnList = Field(
        description=(
            "One or more columns expected to uniquely identify records. "
            "For multiple columns, uniqueness applies to their combined values. "
            "Select only semantically justified keys."
        )
    )
    keep: KeepOption = Field(
        default=False,
        description=(
            "Controls which rows are flagged within each duplicate key group. "
            "'first' flags all but the first occurrence; "
            "'last' flags all but the last occurrence; "
            "False flags every occurrence in the group."
        ),
    )


class CrossAttributeParams(StrictModel):
    left_column: ColumnName = Field(
        description="Left-hand column of the expected relationship. "
    )

    operator: Literal["<", "<=", ">", ">=", "==", "!="] = Field(
        description=(
            "Comparison operator defining the expected relationship "
            "between the two columns. Select only when the relationship "
            "is semantically justified."
        ),
    )

    right_column: ColumnName = Field(
        description="Right-hand column of the expected relationship. "
    )

    value_type: Literal["numeric", "date", "string"] = Field(
        default="numeric",
        description=(
            "How values are interpreted for comparison. "
            "'numeric' compares parsed numbers, 'date' compares parsed "
            "timestamps, and 'string' compares stripped text values "
            "lexicographically or for equality."
        ),
    )


class StringSimilarityParams(StrictModel):
    columns: ColumnList | None = Field(
        default=None,
        description=("Columns to inspect. None applies the detector to all columns."),
    )
    similarity_threshold: float = Field(
        default=0.85,
        ge=0,
        le=1,
        description=(
            "Minimum normalized string similarity required to flag a value. "
            "Higher thresholds require closer matches and reduce sensitivity. "
            "Interpret the threshold according to the chosen metric "
            "and typical string lengths."
        ),
    )
    max_frequency: float = Field(
        default=0.01,
        ge=0,
        le=1,
        description=(
            "Maximum relative frequency for a value to be considered "
            "a potential typo (inclusive). Frequencies are calculated "
            "over non-missing values within each column."
        ),
    )
    metric: Literal["levenshtein", "damerau_levenshtein", "jaro_winkler"] = Field(
        default="levenshtein",
        description=(
            "String similarity metric. Levenshtein handles insertions, "
            "deletions, and substitutions; Damerau-Levenshtein additionally "
            "handles adjacent transpositions; Jaro-Winkler emphasizes "
            "matching characters and common prefixes."
        ),
    )


# class IsolationForestParams(StrictModel):
#     columns: ColumnList | None = Field(
#         default=None,
#         description=(
#             "Columns to inspect. None applies the detector to all columns. "
#             "Only successfully parsed numeric values are considered."
#         ),
#     )
#     contamination: float = Field(
#         default=0.01,
#         gt=0,
#         le=0.5,
#         description=(
#             "Expected proportion of outliers, used to set the anomaly "
#             "decision threshold. Higher values generally flag more observations. "
#             "Choose based on plausible anomaly prevalence, not arbitrarily."
#         ),
#     )
#     n_estimators: int = Field(
#         default=100,
#         gt=0,
#         description=(
#             "Number of trees in the Isolation Forest. "
#             "Higher values increase computational cost. "
#             "The default of 100 is generally sufficient."
#         ),
#     )


class UnallowedValuesParams(StrictModel):
    columns: ColumnList | None = Field(
        default=None,
        description=(
            "Columns to inspect. None applies the detector to all columns. "
            "All selected columns share the same allowed_values set. "
            "Use separate steps for different valid domains."
        ),
    )
    allowed_values: list[str] = Field(
        min_length=1,
        description=(
            "Non-empty list of permitted values. Membership is checked "
            "using exact value equality, without case normalization, "
            "whitespace stripping, or type conversion. "
            "Specify only when a closed valid domain is semantically justified."
        ),
    )


class StepRationale(StrictModel):
    """
    Explains why a detector was selected and how its configuration
    is supported by the dataset profile.
    """

    justification: str = Field(
        min_length=1,
        description=(
            "Concise explanation of the suspected error type "
            "and why this detector is appropriate."
        ),
    )
    evidence: list[str] = Field(
        min_length=1,
        description=(
            "Concrete observations from the provided dataset profile "
            "supporting the detector selection and parameters. "
            "Do not invent evidence or claim that suspected errors "
            "are confirmed."
        ),
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description=(
            "Unverified semantic or domain assumptions required "
            "for the detector to be meaningful. "
            "Use an empty list if no such assumptions are needed."
        ),
    )


class PlanStepBase(StrictModel):
    rationale: StepRationale


class MissingValueStep(PlanStepBase):
    """
    Detects null values, blank strings, and optionally specified missing tokens.
    Useful when missingness plausibly violates column semantics.
    Missing values may be legitimate in optional or sparse attributes.
    """

    detector: Literal["missing_values"]
    params: MissingValueParams


class RareValueStep(PlanStepBase):
    """
    Detects low-frequency values within individual columns.
    Useful for categorical anomalies and potential typographical errors.
    Rare values are not necessarily erroneous. Avoid indiscriminate use
    on identifiers, free text, or naturally high-cardinality columns.
    """

    detector: Literal["rare_values"]
    params: RareValueParams


class IQRStep(PlanStepBase):
    """
    Detects numerical outliers using the interquartile range (IQR).

    Suitable for quantitative measurements where unusually extreme
    values may indicate errors. Avoid applying to identifiers,
    categorical codes, or non-quantitative numeric fields.

    Extreme values are not necessarily erroneous. Skewed or
    heavy-tailed distributions may produce legitimate outliers.
    Non-numeric values are ignored rather than flagged.
    """

    detector: Literal["iqr_outliers"]
    params: IQRParams


class FDStep(PlanStepBase):
    """
    Detects violations of proposed functional dependencies.

    For repeated lhs groups, the most frequent rhs value is treated
    as expected; differing minority values are flagged in the rhs column.

    Use only when lhs values repeat and rhs should semantically remain
    stable within each group. Statistical associations alone do not
    establish valid dependencies. Legitimate variation in rhs values
    can cause substantial false positives.
    """

    detector: Literal["fd_violations"]
    params: FDParams


class TypeViolationStep(PlanStepBase):
    """
    Detects non-missing values that cannot be parsed as the expected type.

    Suitable when column semantics support a consistent technical type
    and non-parseable values may indicate corruption.

    Missing values are ignored. Legitimate mixed formats, alternative
    encodings, and numeric-looking identifiers can make type-based
    detection inappropriate. Use pattern_violations instead when
    textual formatting, rather than parseability, matters.
    """

    detector: Literal["type_violations"]
    params: TypeViolationParams


class PatternViolationStep(PlanStepBase):
    """
    Detects non-missing values that do not fully match an expected
    regular expression.

    Suitable for columns with a consistent textual format, such as
    structured identifiers, codes, or formatted strings.

    Use only when sufficient evidence supports the expected format.
    Legitimate alternative formats may cause false positives.

    Missing values are ignored. Surrounding whitespace is stripped
    before matching. Matching the pattern does not guarantee that
    a value is semantically correct.
    """

    detector: Literal["pattern_violations"]
    params: PatternViolationParams


class RangeViolationStep(PlanStepBase):
    """
    Detects numeric values outside semantically justified validity bounds.

    Suitable for quantitative attributes with meaningful domain limits,
    such as non-negative quantities or percentages bounded by 0 and 100.

    At least one bound must be specified. Observed minima, maxima,
    quartiles, or IQR alone do not establish valid boundaries.

    Missing and non-numeric values are ignored. Avoid applying
    arbitrary numeric bounds to identifiers or categorical codes.
    """

    detector: Literal["range_violations"]
    params: RangeViolationParams


class UniquenessViolationStep(PlanStepBase):
    """
    Detects violations of a proposed uniqueness constraint on
    one or more columns.

    Suitable for identifiers or composite keys expected to uniquely
    identify records. High observed uniqueness alone does not
    establish a valid uniqueness constraint.

    Legitimate repetitions may cause false positives.
    Every specified key column is flagged in each violating row,
    even when only one component of a composite key is erroneous.
    """

    detector: Literal["uniqueness_violations"]
    params: UniquenessViolationParams


class CrossAttributeStep(PlanStepBase):
    """
    Detects row-level violations of an expected relationship
    between two columns.

    Suitable for semantically justified constraints such as
    start_date <= end_date or minimum_value <= maximum_value.

    Avoid relationships inferred solely from a few observed examples.
    Consider legitimate exceptions, differing units, and temporal
    context such as time zones.

    Rows with missing or non-parseable values are ignored.
    Both participating cells are flagged for every violating row,
    even if only one value is actually erroneous.
    """

    detector: Literal["cross_attribute_violations"]
    params: CrossAttributeParams


class StringSimilarityStep(PlanStepBase):
    """
    Detects rare string values that closely resemble more frequent
    values in the same column.

    Suitable for categorical labels containing potential typos.
    Candidate values must have frequency <= max_frequency and reach
    similarity_threshold against a strictly more frequent value.

    Comparisons ignore surrounding whitespace and case.
    Missing and blank values are ignored.

    Avoid indiscriminate use on free text, identifiers, names,
    or naturally diverse categories. String similarity does not
    establish semantic equivalence.
    """

    detector: Literal["string_similarity"]
    params: StringSimilarityParams


# class IsolationForestStep(PlanStepBase):
#     """
#     Detects numerical anomalies using an Isolation Forest.

#     Applied independently to each selected column (univariate).
#     Suitable for quantitative measurements where unusual values
#     may indicate errors.

#     Avoid identifiers, categorical codes, and columns where extreme
#     values are legitimate. Outliers are not necessarily erroneous.

#     Contamination controls the approximate fraction flagged, potentially
#     producing false positives even in clean data.

#     Missing and non-numeric values are ignored.
#     Columns with fewer than two numeric values are skipped.
#     """

#     detector: Literal["isolation_forest"]
#     params: IsolationForestParams


class UnallowedValuesStep(PlanStepBase):
    """
    Detects non-missing values outside a predefined allowed-value set.

    Suitable for categorical columns with a known or strongly supported
    finite domain, such as status codes or binary categories.

    Do not assume that observed top_values represent the complete valid
    domain. Legitimate rare categories may otherwise be flagged.

    Values are compared exactly, without normalization.
    Missing and blank values are ignored.
    """

    detector: Literal["unallowed_values"]
    params: UnallowedValuesParams


PlanStep = (
    MissingValueStep
    | RareValueStep
    | IQRStep
    | FDStep
    | TypeViolationStep
    | UnallowedValuesStep
    | PatternViolationStep
    | RangeViolationStep
    | UniquenessViolationStep
    | CrossAttributeStep
    | StringSimilarityStep
    #    | IsolationForestStep
)


class DetectionPlan(StrictModel):
    name: str = Field(min_length=1)
    steps: list[PlanStep] = Field(min_length=1)


class MultiPlanResponse(StrictModel):
    """
    Container for multiple candidate detection plans.
    """

    plans: list[DetectionPlan] = Field(
        min_length=3,
        description=(
            "A collection of distinct candidate detection plans. "
            "Each plan must be independently executable."
        ),
    )
