"""
Configuration for the agentic error detection profiler.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BasicProfileConfig:
    """Configuration for basic profile output."""

    # Maximum number of most frequent values reported per column.
    # Limits profile size and LLM token consumption.
    top_values: int = 5

    # Number of deterministic sample rows included in the profile.
    # Provides limited row-level context for the LLM planner.
    sample_size: int = 10

    def __post_init__(self):
        if self.top_values < 1:
            raise ValueError("top_values must be >= 1.")
        if self.sample_size < 0:
            raise ValueError("sample_size must be >= 0.")


@dataclass(frozen=True)
class CooccurrenceConfig:
    """Configuration for global relationships and local co-occurrences."""

    # Minimum number of rows where both columns have valid values.
    # Avoids evaluating relationships with insufficient observations.
    min_paired_rows: int = 30

    # Minimum number of occurrences for an individual value pair.
    # Filters out very infrequent co-occurrences.
    min_count: int = 5

    # Maximum number of example value pairs per column relationship.
    # Limits the amount of detail included in the LLM context.
    top_pairs: int = 3

    # Maximum number of column relationships selected by global consistency.
    # Controls the output size of global_relationships.
    max_global: int = 10

    # Maximum number of column relationships selected by local confidence.
    # Controls the output size of local_cooccurrences.
    max_local: int = 10

    def __post_init__(self):
        """Validate co-occurrence configuration."""

        if self.min_paired_rows < 2:
            raise ValueError("min_paired_rows must be >= 2.")

        if self.min_count < 1:
            raise ValueError("min_count must be >= 1.")

        if self.top_pairs < 1:
            raise ValueError("top_pairs must be >= 1.")

        if self.max_global < 0:
            raise ValueError("max_global must be >= 0.")

        if self.max_local < 0:
            raise ValueError("max_local must be >= 0.")


@dataclass(frozen=True)
class PatternConfig:
    """Configuration for pattern-based profiling."""

    # Maximum string length considered for pattern analysis.
    # Prevents excessively long patterns from being generated.
    max_length: int = 40

    # Maximum number of most frequent patterns reported per column.
    # Limits profile size and LLM token consumption.
    top_patterns: int = 3

    def __post_init__(self):
        if self.max_length < 1:
            raise ValueError("max_length must be >= 1.")
        if self.top_patterns < 1:
            raise ValueError("top_patterns must be >= 1.")


@dataclass(frozen=True)
class RareValueConfig:
    """Configuration for rare value profiling."""

    # Maximum number of rare value examples per column.
    # Limits the amount of detail included in the LLM context.
    max_examples: int = 5

    # Maximum relative frequency for a value to be considered rare.
    # A value appearing in at most 5% of non-missing rows qualifies.
    frequency_threshold: float = 0.05

    # Maximum unique-to-non-missing ratio for rare value analysis.
    # Avoids reporting arbitrary values from highly unique columns.
    max_unique_ratio: float = 0.5

    def __post_init__(self):
        if self.max_examples < 0:
            raise ValueError("max_examples must be >= 0.")
        if not 0 <= self.frequency_threshold <= 1:
            raise ValueError("frequency_threshold must be between 0 and 1.")
        if not 0 <= self.max_unique_ratio <= 1:
            raise ValueError("max_unique_ratio must be between 0 and 1.")


@dataclass(frozen=True)
class ParseConfig:
    """Configuration for parsing-related profiling."""

    # Maximum number of parse failure examples per type.
    # Limits the amount of detail included in the LLM context.
    max_failure_examples: int = 5

    # Minimum successful parse ratio required to report failures.
    # Prevents reporting arbitrary text as parsing failures
    # when there is insufficient evidence for a data type.
    min_failure_ratio: float = 0.7

    def __post_init__(self):
        if self.max_failure_examples < 0:
            raise ValueError("max_failure_examples must be >= 0.")
        if not 0 <= self.min_failure_ratio <= 1:
            raise ValueError("min_failure_ratio must be between 0 and 1.")


@dataclass(frozen=True)
class NumericConfig:
    """Configuration for numeric statistics and histograms."""

    # Minimum number of successfully parsed numeric values
    # required to calculate descriptive numeric statistics.
    # Avoids reporting statistics based on too few observations.
    min_numeric_values: int = 10

    # Minimum number of distinct numeric values required
    # to generate a histogram.
    min_unique_histograms_values: int = 11

    # Maximum number of histogram bins.
    # Limits profile size and LLM token consumption.
    max_histogram_bins: int = 40

    # Minimum parse ration to generate numeric statistics and histograms.
    # Avoids reporting statistics based on too few observations.
    min_numeric_ratio: float = 0.5

    def __post_init__(self):
        if self.min_numeric_values < 1:
            raise ValueError("min_numeric_values must be >= 1.")
        if self.min_unique_histograms_values < 2:
            raise ValueError("min_unique_histograms_values must be >= 2.")
        if self.max_histogram_bins < 1:
            raise ValueError("max_histogram_bins must be >= 1.")
        if not 0 <= self.min_numeric_ratio <= 1:
            raise ValueError("min_numeric_ratio must be between 0 and 1.")


@dataclass(frozen=True)
class CorrelationConfig:
    """Configuration for numeric correlation profiling."""

    # Minimum number of paired numeric observations
    # required to calculate a correlation.
    min_paired_rows: int = 30

    # Minimum absolute Pearson correlation to report.
    # Includes both positive and negative relationships.
    min_abs_pearson: float = 0.7

    # Maximum number of strongest correlations reported.
    # Limits profile size and LLM token consumption.
    max_results: int = 20

    def __post_init__(self):
        if self.min_paired_rows < 2:
            raise ValueError("min_paired_rows must be >= 2.")
        if not 0 <= self.min_abs_pearson <= 1:
            raise ValueError("min_abs_pearson must be between 0 and 1.")
        if self.max_results < 0:
            raise ValueError("max_results must be >= 0.")


@dataclass(frozen=True)
class SharedDomainConfig:
    """Configuration for shared value domain profiling."""

    # Minimum proportion of values covered by the shared domain
    # in both columns.
    # Higher values require stronger overlap.
    min_coverage: float = 0.8

    # Minimum number of distinct values shared by two columns.
    # Helps filter out coincidental overlaps.
    min_shared_values: int = 2

    # Maximum number of example values shared across a domain group.
    # Limits the amount of detail included in the LLM context.
    max_examples: int = 5

    # Maximum number of shared domain groups reported.
    # Limits profile size and LLM token consumption.
    max_groups: int = 10

    def __post_init__(self):
        if not 0 < self.min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1].")
        if self.min_shared_values < 1:
            raise ValueError("min_shared_values must be >= 1.")
        if self.max_examples < 0:
            raise ValueError("max_examples must be >= 0.")
        if self.max_groups < 0:
            raise ValueError("max_groups must be >= 0.")


@dataclass(frozen=True)
class ProfilerConfig:
    """Central configuration for all profiling components."""

    basic: BasicProfileConfig = field(default_factory=BasicProfileConfig)
    cooccurrence: CooccurrenceConfig = field(default_factory=CooccurrenceConfig)
    pattern: PatternConfig = field(default_factory=PatternConfig)
    rare_value: RareValueConfig = field(default_factory=RareValueConfig)
    parse: ParseConfig = field(default_factory=ParseConfig)
    numeric: NumericConfig = field(default_factory=NumericConfig)
    correlation: CorrelationConfig = field(default_factory=CorrelationConfig)
    shared_domain: SharedDomainConfig = field(default_factory=SharedDomainConfig)
