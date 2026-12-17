"""
This module contains the Profiler for the agentic error detection system.
The Profiler is responsible for extracting lightweight descriptive metadata
from a dataset for the LLM planner.
"""

from pathlib import Path
from itertools import combinations
from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from .profiler_config import ProfilerConfig, CooccurrenceConfig, SharedDomainConfig
from .profile_report import save_profile_markdown

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = PROJECT_ROOT / "results" / "profiles"


PROFILE_FIELD_DESCRIPTIONS = {
    # Column basics
    "columns.*.missing_ratio": (
        "Fraction of all rows containing null or blank/whitespace-only values. "
        "Other textual missing markers are not automatically classified as missing."
    ),
    "columns.*.most_frequent_value_ratio": (
        "Fraction of all dataset rows containing the most frequent non-missing "
        "value. Missing rows are included in the denominator."
    ),
    "columns.*.top_values_coverage": (
        "Fraction of non-missing observations represented by the reported "
        "top values. The reported values are not necessarily the complete domain."
    ),
    # Character patterns
    "columns.*.character_pattern_summary": (
        "Character patterns use A for uppercase letters, a for lowercase "
        "letters, and 9 for digits. Other characters remain unchanged. "
        "Values exceeding the configured maximum length are excluded. "
        "other_pattern_value_count counts observations assigned to patterns "
        "outside the reported top patterns."
    ),
    # Rare values
    "columns.*.rare_value_examples": (
        "Limited examples of low-frequency values from eligible columns. "
        "They are not exhaustive and are not necessarily erroneous."
    ),
    # Parsing
    "columns.*.parseability_ratios": (
        "Fractions of non-missing values successfully parsed as numeric, "
        "integer, boolean, or date. Technical parseability does not "
        "establish the semantic data type."
    ),
    "columns.*.parse_failure_examples": (
        "Limited examples of values failing otherwise well-supported "
        "parse types. Combined keys such as numeric|integer indicate "
        "that the listed values fail both parsers."
    ),
    # Numeric statistics
    "columns.*.numeric_stats": (
        "Statistics calculated only from successfully parsed finite "
        "numeric values. The analyzed subset may not represent the "
        "entire column, and numeric-looking identifiers are not "
        "necessarily quantitative measurements."
    ),
    "columns.*.numeric_histogram": (
        "Equal-width histogram of successfully parsed finite numeric "
        "values. Bin edges describe the observed distribution, "
        "not valid domain boundaries."
    ),
    # Correlations
    "strong_pearson_correlations": (
        "Selected column pairs with sufficiently strong absolute Pearson "
        "correlation and enough paired numeric observations. "
        "Correlation does not establish a functional dependency, "
        "semantic constraint, or causation."
    ),
    # Global relationships
    "column_pair_consistency_candidates": (
        "Column pairs ranked by evidence of directional value-mapping "
        "consistency. Consistency is evaluated using repeated source values. "
        "These are statistical candidates, not verified functional dependencies."
    ),
    "column_pair_consistency_candidates.*.baseline_adjusted_consistency_score": (
        "Maximum across both directions of repeated-source row coverage "
        "multiplied by the non-negative improvement in majority-mapping "
        "consistency over the target column's most frequent value ratio "
        "within the paired observations."
    ),
    # Local relationships
    "local_value_pair_associations": (
        "Selected individual value-pair associations ranked by directional "
        "confidence, occurrence count, and lift. Support is the fraction "
        "of paired rows containing the value pair; confidence measures "
        "conditional frequency, and lift compares observed co-occurrence "
        "with independence. These associations are not verified constraints."
    ),
    # Shared value domains
    "shared_domain_candidate_groups": (
        "Groups of columns with substantial overlap in observed values. "
        "min_common_value_coverage measures the lowest coverage of values "
        "shared by every column in the group. "
        "min_pairwise_shared_value_coverage measures the lowest shared-value "
        "coverage across all column pairs. Shared domains do not imply "
        "row-level equality."
    ),
    # Sample rows
    "sample_rows": (
        "Limited, deterministically selected rows spread across the dataset. "
        "Each values_in_column_order list corresponds positionally "
        "to the listed columns. This is not a random or exhaustive sample."
    ),
}


def _round_numeric(value, precision: int = 6):
    """Round numeric values to significant digits."""
    return float(f"{value:.{precision}g}") if pd.notna(value) else None


def _structural_pattern(value: str) -> str:
    """Replace letters and digits with structural placeholders."""
    return "".join(
        (
            "9"
            if char.isdigit()
            else "A" if char.isupper() else "a" if char.islower() else char
        )
        for char in value
    )


def _json_safe(value):
    """Convert pandas / numpy values into JSON-compatible Python values."""

    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def _compare_value_domains(
    a: pd.Series,
    b: pd.Series,
) -> dict:
    """
    Compute the Jaccard similarity and coverage of two value domains.
    """

    common = a.index.intersection(b.index)

    coverage_a = float(a.loc[common].sum())
    coverage_b = float(b.loc[common].sum())

    return {
        "shared_coverage_a": coverage_a,
        "shared_coverage_b": coverage_b,
        "shared_value_count": len(common),
    }


def _is_shared_domain_candidate(comparison: dict, config: SharedDomainConfig) -> bool:
    """
    Determine whether two columns are candidates for sharing a common value domain.
    """
    return (
        comparison["shared_coverage_a"] >= config.min_coverage
        and comparison["shared_coverage_b"] >= config.min_coverage
        and comparison["shared_value_count"] >= config.min_shared_values
    )


def _group_shared_domains(
    distributions: dict[str, pd.Series],
    config: SharedDomainConfig,
) -> list[dict]:
    """
    Identify groups of columns that share a common value domain.
    """
    columns = sorted(distributions)

    if len(columns) < 2:
        return []

    n = len(columns)

    distances = np.zeros((n, n))

    for i, j in combinations(range(n), 2):

        comparison = _compare_value_domains(
            distributions[columns[i]],
            distributions[columns[j]],
        )

        if _is_shared_domain_candidate(
            comparison,
            config,
        ):
            similarity = min(
                comparison["shared_coverage_a"],
                comparison["shared_coverage_b"],
            )
            distance = 1 - similarity
        else:
            distance = 1.0

        distances[i, j] = distance
        distances[j, i] = distance

    condensed = squareform(distances)

    hierarchy = linkage(condensed, method="complete")

    lables = fcluster(hierarchy, t=1 - config.min_coverage, criterion="distance")

    groups = {}
    result = []

    for column, label in zip(columns, lables):
        groups.setdefault(int(label), []).append(column)

    for members in groups.values():
        if len(members) < 2:
            continue

        # Values appearing in every column of the group.
        common = distributions[members[0]].index

        for column in members[1:]:
            common = common.intersection(distributions[column].index)

        # Coverage of the group-wide common values.
        coverages = [
            float(distributions[column].loc[common].sum()) for column in members
        ]

        # Lowest pairwise coverage within the group.
        pairwise_coverages = []

        for a, b in combinations(members, 2):
            comparison = _compare_value_domains(
                distributions[a],
                distributions[b],
            )

            pairwise_coverages.append(
                min(
                    comparison["shared_coverage_a"],
                    comparison["shared_coverage_b"],
                )
            )

        # Show only the most frequent shared values.
        examples = sorted(
            common,
            key=lambda value: (
                -sum(distributions[col].get(value, 0) for col in members),
                str(value),
            ),
        )[: config.max_examples]

        result.append(
            {
                "columns": members,
                "common_value_examples": [str(v) for v in examples],
                "common_value_count": len(common),
                "min_common_value_coverage": _round_numeric(min(coverages)),
                "min_pairwise_shared_value_coverage": _round_numeric(
                    min(pairwise_coverages)
                ),
            }
        )

    result.sort(
        key=lambda x: (
            -x["min_common_value_coverage"],
            -x["common_value_count"],
            x["columns"],
        )
    )

    return result[: config.max_groups]


def _directional_consistency(
    paired: pd.DataFrame,
    source: str,
    target: str,
) -> dict:
    counts = paired[source].value_counts()

    # Only repeated source values provide evidence.
    repeated = paired[paired[source].isin(counts.index[counts >= 2])]

    if repeated.empty:
        return {
            "majority_mapping_consistency": None,
            "repeated_source_rows": 0,
            "repeated_source_row_coverage": 0.0,
        }

    majority_counts = (
        repeated.groupby(source)[target].value_counts().groupby(level=0).max()
    )

    return {
        "majority_mapping_consistency": _round_numeric(
            float(majority_counts.sum() / len(repeated))
        ),
        "repeated_source_rows": int(len(repeated)),
        "repeated_source_row_coverage": _round_numeric(
            float(len(repeated) / len(paired))
        ),
    }


def _profile_pairwise_cooccurrences(
    df: pd.DataFrame,
    column_profiles: dict,
    config: CooccurrenceConfig,
) -> dict[str, list[dict]]:
    """
    Identify pairs of columns with co-occurring values that are
    more frequent than expected under independence.
    """
    eligible = [
        col
        for col, stats in column_profiles.items()
        if (2 <= stats["unique_count"] < stats["non_missing_count"])
    ]

    values = {}
    for col in eligible:
        s = df[col].astype("string")
        values[col] = s.mask(s.isna() | s.str.strip().eq(""))

    global_results = []
    local_results = []

    for col_a, col_b in combinations(eligible, 2):

        paired = pd.DataFrame(
            {
                "a": values[col_a],
                "b": values[col_b],
            }
        ).dropna()

        n = len(paired)
        if n < config.min_paired_rows:
            continue

        counts_a = paired["a"].value_counts()
        counts_b = paired["b"].value_counts()
        joint_counts = paired.groupby(["a", "b"], sort=False).size()

        matches = []

        for (value_a, value_b), count in joint_counts.items():
            support = count / n

            if count < config.min_count:
                continue

            p_a = counts_a[value_a] / n
            p_b = counts_b[value_b] / n
            lift = support / (p_a * p_b)

            matches.append(
                {
                    "value_pair": [str(value_a), str(value_b)],
                    "cooccurrence_count": int(count),
                    "support_ratio": _round_numeric(float(support)),
                    "confidence_a_to_b": _round_numeric(
                        float(count / counts_a[value_a])
                    ),
                    "confidence_b_to_a": _round_numeric(
                        float(count / counts_b[value_b])
                    ),
                    "lift": _round_numeric(float(lift)),
                }
            )

        matches.sort(
            key=lambda x: (
                -max(x["confidence_a_to_b"], x["confidence_b_to_a"]),
                -x["cooccurrence_count"],
                -x["lift"],
                x["value_pair"],
            )
        )

        a_to_b = _directional_consistency(paired, "a", "b")
        b_to_a = _directional_consistency(paired, "b", "a")

        # Baseline: Always predict the most frequent target value.
        baseline_b = counts_b.max() / n
        baseline_a = counts_a.max() / n

        score_a_to_b = a_to_b["repeated_source_row_coverage"] * max(
            0.0, (a_to_b["majority_mapping_consistency"] or 0.0) - baseline_b
        )

        score_b_to_a = b_to_a["repeated_source_row_coverage"] * max(
            0.0, (b_to_a["majority_mapping_consistency"] or 0.0) - baseline_a
        )

        global_score = max(score_a_to_b, score_b_to_a)

        if global_score > 0:
            global_results.append(
                {
                    "columns": [col_a, col_b],
                    "paired_rows": n,
                    "consistency_a_to_b": a_to_b,
                    "consistency_b_to_a": b_to_a,
                    "baseline_adjusted_consistency_score": _round_numeric(
                        float(global_score)
                    ),
                    "top_value_pairs": matches[: config.top_pairs],
                }
            )

        positive_matches = [match for match in matches if match["lift"] > 1.0]

        if positive_matches:
            local_results.append(
                {
                    "columns": [col_a, col_b],
                    "paired_rows": n,
                    "top_value_pairs": positive_matches[: config.top_pairs],
                }
            )

    # Global ranking: strongest overall relationships
    global_results.sort(
        key=lambda x: (
            -x["baseline_adjusted_consistency_score"],
            -max(
                x["consistency_a_to_b"]["repeated_source_rows"],
                x["consistency_b_to_a"]["repeated_source_rows"],
            ),
            x["columns"],
        )
    )

    selected_global = global_results[: config.max_global]

    # Avoid reporting the same column pair twice
    selected_pairs = {tuple(item["columns"]) for item in selected_global}

    # Local ranking: strongest individual co-occurrences
    local_results.sort(
        key=lambda x: (
            -max(
                x["top_value_pairs"][0]["confidence_a_to_b"],
                x["top_value_pairs"][0]["confidence_b_to_a"],
            ),
            -x["top_value_pairs"][0]["cooccurrence_count"],
            -x["top_value_pairs"][0]["lift"],
            x["columns"],
        )
    )

    selected_local = [
        item for item in local_results if tuple(item["columns"]) not in selected_pairs
    ][: config.max_local]

    return {
        "column_pair_consistency_candidates": selected_global,
        "local_value_pair_associations": selected_local,
    }


def profile_dataframe(
    df: pd.DataFrame,
    config: ProfilerConfig | None = None,
    *,
    dataset_name: str = "unnamed_dataset",
) -> dict:
    """
    Create a lightweight descriptive profile of a pandas DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to profile.

    Returns
    -------
    dict
        JSON-compatible dataset profile.
    """

    if config is None:
        config = ProfilerConfig()

    n_rows = len(df)

    profile = {
        "field_descriptions": PROFILE_FIELD_DESCRIPTIONS.copy(),
        "dataset": {
            "rows": n_rows,
            "columns": len(df.columns),
        },
        "columns": {},
    }

    # -------------------------------------------------
    # Column-level profiling
    # -------------------------------------------------

    distributions = {}
    numeric_columns = {}

    for column in df.columns:

        values = df[column].astype("string")

        # Actual NA values and empty strings are treated
        # as missing for profiling purposes.
        missing_mask = values.isna() | values.str.strip().eq("")

        non_missing = values[~missing_mask]

        missing_count = int(missing_mask.sum())

        non_missing_count = len(non_missing)

        unique_count = int(non_missing.nunique())

        unique_ratio = (
            unique_count / non_missing_count if non_missing_count > 0 else 0.0
        )

        value_counts = (
            non_missing.value_counts()
            .sort_index()
            .sort_values(ascending=False, kind="stable")
        )

        if non_missing_count > 0:
            distributions[column] = value_counts / non_missing_count

        constancy = (
            _round_numeric(float(value_counts.iloc[0] / n_rows))
            if n_rows > 0 and not value_counts.empty
            else 0.0
        )

        column_profile = {
            "missing_count": missing_count,
            "missing_ratio": _round_numeric(missing_count / n_rows) if n_rows else 0.0,
            "non_missing_count": non_missing_count,
            "unique_count": unique_count,
            "unique_ratio": _round_numeric(unique_ratio),
            "most_frequent_value_ratio": _round_numeric(constancy),
            "top_values": {
                str(value): int(count)
                for value, count in value_counts.head(config.basic.top_values).items()
            },
            "top_values_coverage": (
                _round_numeric(
                    value_counts.head(config.basic.top_values).sum() / non_missing_count
                )
                if non_missing_count > 0
                else 0.0
            ),
        }

        # ---------------------------------------------
        # Empty column
        # ---------------------------------------------

        if non_missing_count == 0:

            column_profile["parseability_ratios"] = {
                "numeric": 0.0,
                "integer": 0.0,
                "boolean": 0.0,
                "date": 0.0,
            }

            profile["columns"][column] = column_profile

            continue

        # ---------------------------------------------
        # Structural pattern summary
        # ---------------------------------------------

        pattern_values = non_missing[non_missing.str.len() <= config.pattern.max_length]

        if not pattern_values.empty:
            patterns = pattern_values.map(_structural_pattern)
            pattern_counts = patterns.value_counts()

            top_patterns = sorted(
                pattern_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )[: config.pattern.top_patterns]

            column_profile["character_pattern_summary"] = {
                "analyzed_value_count": len(pattern_values),
                "top_patterns": {
                    pattern: int(count) for pattern, count in top_patterns
                },
                "other_pattern_value_count": int(
                    pattern_counts.iloc[config.pattern.top_patterns :].sum()
                ),
            }
        # ---------------------------------------------
        # Rare value examples
        # ---------------------------------------------

        if (
            config.rare_value.max_examples > 0
            and unique_ratio <= config.rare_value.max_unique_ratio
        ):

            frequencies = value_counts / non_missing_count

            rare_counts = value_counts[
                frequencies <= config.rare_value.frequency_threshold
            ]

            if not rare_counts.empty:

                rare_items = [
                    (str(value), int(count)) for value, count in rare_counts.items()
                ]

                # Lowest frequency first.
                # Alphabetical tie-breaking keeps the
                # output deterministic.
                rare_items.sort(
                    key=lambda item: (
                        item[1],
                        item[0],
                    )
                )

                column_profile["rare_value_examples"] = {
                    value: count
                    for value, count in rare_items[: config.rare_value.max_examples]
                }

        # ---------------------------------------------
        # Parse ratios
        # ---------------------------------------------

        numeric = pd.to_numeric(
            non_missing,
            errors="coerce",
        )

        numeric_mask = numeric.notna()

        numeric_ratio = float(numeric_mask.mean())

        integer_mask = pd.Series(
            False,
            index=non_missing.index,
        )

        integer_mask.loc[numeric_mask] = np.isclose(
            numeric.loc[numeric_mask] % 1,
            0,
        )

        integer_ratio = float(integer_mask.mean())

        boolean_values = {
            "true",
            "false",
            "0",
            "1",
        }

        boolean_mask = non_missing.str.lower().isin(boolean_values)

        boolean_ratio = float(boolean_mask.mean())

        dates = pd.to_datetime(
            non_missing,
            errors="coerce",
            format="mixed",
        )

        date_mask = dates.notna()

        date_ratio = float(date_mask.mean())

        parse_ratios = {
            "numeric": numeric_ratio,
            "integer": integer_ratio,
            "boolean": boolean_ratio,
            "date": date_ratio,
        }

        column_profile["parseability_ratios"] = {
            key: _round_numeric(value) for key, value in parse_ratios.items()
        }

        # ---------------------------------------------
        # Parse failure examples
        # ---------------------------------------------

        if config.parse.max_failure_examples > 0:

            parse_masks = {
                "numeric": numeric_mask,
                "integer": integer_mask,
                "boolean": boolean_mask,
                "date": date_mask,
            }

            parse_failure_examples = {}

            for parse_type, valid_mask in parse_masks.items():

                ratio = parse_ratios[parse_type]

                # Only show failures when a type is
                # otherwise strongly supported.
                if config.parse.min_failure_ratio <= ratio < 1.0:

                    failures = non_missing[~valid_mask]

                    failure_counts = failures.value_counts().head(
                        config.parse.max_failure_examples
                    )

                    if not failure_counts.empty:

                        parse_failure_examples[parse_type] = {
                            str(value): int(count)
                            for value, count in failure_counts.items()
                        }

            if parse_failure_examples:
                grouped_failures = []

                for parse_type, examples in parse_failure_examples.items():

                    for group in grouped_failures:
                        if group["examples"] == examples:
                            group["types"].append(parse_type)
                            break
                    else:
                        grouped_failures.append(
                            {
                                "types": [parse_type],
                                "examples": examples,
                            }
                        )

                column_profile["parse_failure_examples"] = {
                    "|".join(group["types"]): group["examples"]
                    for group in grouped_failures
                }

        # ---------------------------------------------
        # Numeric statistics
        # ---------------------------------------------

        numeric_values = numeric.replace([np.inf, -np.inf], np.nan).dropna()

        if (len(numeric_values) >= config.numeric.min_numeric_values) and (
            len(numeric_values) / len(numeric) >= config.numeric.min_numeric_ratio
        ):

            if numeric_values.nunique() >= 2:
                numeric_columns[column] = numeric_values.replace(
                    [np.inf, -np.inf], np.nan
                )

            q25 = float(numeric_values.quantile(0.25))

            q75 = float(numeric_values.quantile(0.75))

            std = numeric_values.std()
            skewness = numeric_values.skew()

            column_profile["numeric_stats"] = {
                "analyzed_numeric_value_count": len(numeric_values),
                "mean": _round_numeric(float(numeric_values.mean())),
                "median": _round_numeric(
                    float(numeric_values.median()),
                ),
                "standard_deviation": (
                    _round_numeric(float(std)) if pd.notna(std) else None
                ),
                "min": _round_numeric(float(numeric_values.min())),
                "percentile_25": _round_numeric(q25),
                "percentile_75": _round_numeric(q75),
                "iqr": _round_numeric(q75 - q25),
                "max": _round_numeric(
                    float(numeric_values.max()),
                ),
                "skewness": (
                    _round_numeric(float(skewness)) if pd.notna(skewness) else None
                ),
            }

            finite_values = numeric_values[np.isfinite(numeric_values)]

            if finite_values.nunique() >= config.numeric.min_unique_histograms_values:
                suggested_edges = np.histogram_bin_edges(
                    finite_values,
                    bins="doane",
                )

                n_bins = min(
                    len(suggested_edges) - 1,
                    config.numeric.max_histogram_bins,
                )

                counts, bin_edges = np.histogram(
                    finite_values,
                    bins=n_bins,
                )

                column_profile["numeric_histogram"] = {
                    "bin_edges": bin_edges.tolist(),
                    "counts": counts.tolist(),
                }

        # ---------------------------------------------
        # String statistics
        # ---------------------------------------------

        lengths = non_missing.str.len()

        column_profile["string_length"] = {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": _round_numeric(float(lengths.mean())),
            "median": _round_numeric(float(lengths.median())),
        }

        profile["columns"][column] = column_profile

    # --------------------------------------------------
    # Numeric correlations
    # --------------------------------------------------

    correlations = []

    for col_a, col_b in combinations(sorted(numeric_columns), 2):
        paired = pd.concat(
            [numeric_columns[col_a], numeric_columns[col_b]],
            axis=1,
        ).dropna()

        if len(paired) < config.correlation.min_paired_rows:
            continue

        r = paired.iloc[:, 0].corr(paired.iloc[:, 1], method="pearson")

        if pd.notna(r) and abs(r) >= config.correlation.min_abs_pearson:
            correlations.append(
                {
                    "columns": [col_a, col_b],
                    "pearson": _round_numeric(float(r)),
                    "paired_rows": len(paired),
                }
            )
    correlations.sort(key=lambda x: (-abs(x["pearson"]), x["columns"]))

    profile["strong_pearson_correlations"] = correlations[
        : config.correlation.max_results
    ]

    # --------------------------------------------------
    # Pairwise co-occurrences of categorical values
    # --------------------------------------------------

    profile.update(
        _profile_pairwise_cooccurrences(df, profile["columns"], config.cooccurrence)
    )

    # -------------------------------------------------
    # Shared value domain groups
    # -------------------------------------------------

    profile["shared_domain_candidate_groups"] = _group_shared_domains(
        distributions, config.shared_domain
    )

    # -------------------------------------------------
    # Deterministic sample rows
    # -------------------------------------------------

    if n_rows > 0 and config.basic.sample_size > 0:

        actual_sample_size = min(
            config.basic.sample_size,
            n_rows,
        )

        # Evenly spread rows across the dataset rather
        # than relying on random sampling.
        sample_positions = np.linspace(
            0,
            n_rows - 1,
            num=actual_sample_size,
            dtype=int,
        )

        sample_rows = []

        for position in sample_positions:
            row = df.iloc[position]

            sample_rows.append(
                {
                    "row_index": _json_safe(df.index[position]),
                    "values_in_column_order": [_json_safe(value) for value in row],
                }
            )

        profile["sample_rows"] = {
            "columns": [str(column) for column in df.columns],
            "rows": sample_rows,
        }

    # ---------------------------
    # Save human-readable report
    # ---------------------------

    save_profile_markdown(
        profile,
        asdict(config),
        dataset_name=dataset_name,
        memory_bytes=int(df.memory_usage(index=True, deep=True).sum()),
        output_dir=PROFILE_DIR,
    )

    return profile
