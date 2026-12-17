"""Human-readable, deduplicated reports for DataFrame profiling.

This module is intentionally separate from the JSON-compatible profile
returned to the LLM planner.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def _text(value: Any) -> str:
    """Format scalar values for Markdown table cells."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value)
    return (
        text.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r\n", "<br>")
        .replace("\n", "<br>")
        .replace("\r", "<br>")
    )


def _heading(label: Any) -> str:
    return str(label).replace("\n", " ").replace("\r", " ")


def _title(key: str) -> str:
    return key.replace("_", " ").capitalize()


def _table(lines: list[str], rows: list[tuple[Any, Any]]) -> None:
    lines.extend(["| Property | Value |", "| --- | --- |"])
    lines.extend(f"| {_text(key)} | {_text(value)} |" for key, value in rows)
    lines.append("")


def _section(lines: list[str], name: str, value: Any, depth: int = 2) -> None:
    """Recursively render profile content as sections and compact tables."""
    heading = "#" * min(depth, 6)
    lines.append(f"{heading} {_heading(name)}\n")

    if isinstance(value, dict):
        scalar_rows = [
            (key, item)
            for key, item in value.items()
            if not isinstance(item, (dict, list))
        ]
        if scalar_rows:
            _table(lines, scalar_rows)
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                _section(lines, _title(str(key)), item, depth + 1)
        if not value:
            lines.append("*None reported.*\n")

    elif isinstance(value, list):
        if not value:
            lines.append("*None reported.*\n")
        elif all(not isinstance(item, (dict, list)) for item in value):
            for item in value:
                lines.append(f"- {_text(item)}")
            lines.append("")
        else:
            for i, item in enumerate(value, 1):
                _section(lines, f"Entry {i}", item, depth + 1)

    else:
        lines.append(f"{_text(value)}\n")


def _render_sample_rows(lines: list[str], sample: dict) -> None:
    lines.append("## Sample rows\n")
    columns = sample.get("columns", [])
    for row in sample.get("rows", []):
        index = row.get("row_index", "?")
        values = row.get("values_in_column_order", [])
        lines.append(f"### Row {_heading(index)}\n")
        _table(lines, list(zip(columns, values)))


def render_profile_markdown(
    profile: dict,
    config: dict,
    *,
    dataset_name: str,
    profile_hash: str,
    memory_bytes: int,
) -> str:
    """Render the complete returned profile and its local-only metadata."""
    name = dataset_name.strip() or "unnamed_dataset"
    overview = profile.get("dataset", {})
    lines = [
        f"# Dataset profile: {_heading(name)}",
        "",
        "## Report metadata",
        "",
    ]
    _table(
        lines,
        [
            ("Dataset", name),
            ("Profile ID", f"profile_{profile_hash}"),
            ("Profile hash", profile_hash),
            ("Rows", overview.get("rows", "—")),
            ("Columns", overview.get("columns", "—")),
            ("DataFrame memory usage (bytes, deep=True)", memory_bytes),
        ],
    )

    lines.append("## Profiler configuration\n")
    lines.extend(["| Component | Parameter | Value |", "| --- | --- | --- |"])
    for component, options in config.items():
        if isinstance(options, dict):
            for key, value in options.items():
                lines.append(f"| {_text(component)} | {_text(key)} | {_text(value)} |")
        else:
            lines.append(f"| {_text(component)} | — | {_text(options)} |")
    lines.append("")

    lines.append("## Column summary\n")
    lines.extend(
        [
            "| Column | Missing count | Missing ratio | Unique count | Unique ratio |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for column, details in profile.get("columns", {}).items():
        lines.append(
            "| " + " | ".join(
                _text(value)
                for value in (
                    column,
                    details.get("missing_count", "—"),
                    details.get("missing_ratio", "—"),
                    details.get("unique_count", "—"),
                    details.get("unique_ratio", "—"),
                )
            ) + " |"
        )
    lines.append("")

    lines.append("## Column details\n")
    for column, details in profile.get("columns", {}).items():
        _section(lines, f"Column: {column}", details, depth=3)

    for key, value in profile.items():
        if key in {"dataset", "columns", "sample_rows", "field_descriptions"}:
            continue
        _section(lines, _title(key), value, depth=2)

    if "sample_rows" in profile:
        _render_sample_rows(lines, profile["sample_rows"])

    if "field_descriptions" in profile:
        lines.append("## Profile field descriptions\n")
        _table(lines, list(profile["field_descriptions"].items()))

    return "\n".join(lines).rstrip() + "\n"


def save_profile_markdown(
    profile: dict,
    config: dict,
    *,
    dataset_name: str,
    memory_bytes: int,
    output_dir: Path,
) -> Path:
    """Save once per exact (name, agent-profile, config) combination."""
    name = dataset_name.strip() or "unnamed_dataset"
    payload = {"dataset_name": name, "profile": profile, "config": config}
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    profile_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:60] or "dataset"
    file_path = output_dir / f"{slug}_profile_{profile_hash}.md"

    # No unnecessary rewrite of an identical report.
    if not file_path.exists():
        report = render_profile_markdown(
            profile,
            config,
            dataset_name=name,
            profile_hash=profile_hash,
            memory_bytes=memory_bytes,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        # 'x' makes the no-overwrite guarantee atomic even for concurrent runs.
        try:
            with file_path.open("x", encoding="utf-8") as handle:
                handle.write(report)
        except FileExistsError:
            pass

    return file_path
