"""Resolve within-episode conflicts and retain their provenance."""

from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

from .config import (
    ESSDAI_PREFIX,
    ESSDAI_R_PREFIX,
    IMMUTABLE,
    KEYS,
    MISSING,
    PROVENANCE_PIPE_COLUMNS,
)


def is_missing(value: object) -> bool:
    """Return whether a scalar is an explicit missing representation."""
    if pd.isna(value):
        return True
    return str(value).strip().casefold() in MISSING


def display(value: object) -> str:
    """Return a stable audit representation for a source value."""
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value).strip()


def unique_nonmissing(values: Iterable[object]) -> list[object]:
    """Return stable unique values using numeric-aware equality."""
    result: dict[tuple[str, object], object] = {}
    for raw_value in values:
        tokens = str(raw_value).split("|") if not is_missing(raw_value) else []
        for value in tokens:
            if is_missing(value):
                continue
            text = display(value)
            try:
                number = float(text)
                value = int(number) if number.is_integer() else number
                key: tuple[str, object] = ("number", number)
            except ValueError:
                key = ("text", text.casefold())
                value = text
            result.setdefault(key, value)
    return list(result.values())


def joined(values: Iterable[object]) -> str:
    """Join unique provenance values; never use this function for selection."""
    return " | ".join(display(value) for value in unique_nonmissing(values))


def variable_group(variable: str) -> str:
    """Classify a variable for aggregate QC reporting."""
    text = variable.casefold()
    if text.startswith((ESSDAI_PREFIX, ESSDAI_R_PREFIX)):
        return "ESSDAI"
    if "esspri" in text:
        return "ESSPRI"
    if any(
        x in text for x in ("blood_pressure", "pulse", "temperature", "weight", "vital")
    ):
        return "vital_signs"
    if "oral" in text:
        return "oral_exam"
    if "sgus" in text or "ultrasound" in text:
        return "SGUS"
    if any(x in text for x in ("biopsy", "pathology", "specimen")):
        return "biopsy_pathology"
    if any(x in text for x in ("history__", "diagnosis_date", "symptom_onset_date")):
        return "historical"
    return "other"


def source_details(rows: pd.DataFrame, variable: str) -> dict[str, str]:
    """Collect row-level provenance for one variable."""
    populated = (
        rows.loc[~rows[variable].map(is_missing)]
        if variable in rows
        else rows.iloc[0:0]
    )
    return {
        "source_values": joined(populated[variable]) if variable in populated else "",
        "source_dates": joined(populated["_collection_date"]),
        "source_times": joined(populated["_time"]),
        "source_intervals": joined(populated["_interval"]),
        "source_protocols": joined(populated["_protocol"]),
    }


def compatible_historical(values: list[object]) -> object | None:
    """Select a more precise date only when all historical values are compatible."""
    parsed: list[tuple[object, pd.Timestamp, int]] = []
    for value in values:
        text = display(value)
        date = pd.to_datetime(text, errors="coerce")
        if pd.isna(date):
            return None
        precision = (
            1
            if re.fullmatch(r"\d{4}", text)
            else (2 if re.fullmatch(r"\d{1,2}[/-]\d{4}", text) else 3)
        )
        parsed.append((value, date, precision))
    most_precise = max(parsed, key=lambda item: item[2])
    for _, date, precision in parsed:
        if date.year != most_precise[1].year:
            return None
        if precision >= 2 and date.month != most_precise[1].month:
            return None
        if precision == 3 and date.day != most_precise[1].day:
            return None
    return most_precise[0]


def resolve_generic(
    rows: pd.DataFrame, variable: str, anchor: object
) -> tuple[object, str, str]:
    """Resolve one non-ESSDAI conflict without relying on dataframe order."""
    values = unique_nonmissing(rows[variable])
    if len(values) <= 1:
        return (values[0] if values else pd.NA), "resolved", "identical_values"
    group = variable_group(variable)
    if group == "biopsy_pathology":
        return (
            joined(values),
            "preserved_multiple_values",
            "preserve_multiple_specimens",
        )
    if group == "historical":
        compatible = compatible_historical(values)
        if compatible is not None:
            return compatible, "resolved", "compatible_more_precise_value"
        return pd.NA, "unresolved", "unresolved_historical_conflict"
    anchor_date = pd.to_datetime(anchor, errors="coerce")
    anchored = (
        rows.loc[rows["_collection_date"].eq(anchor_date.normalize())]
        if not pd.isna(anchor_date)
        else rows.iloc[0:0]
    )
    anchored_values = unique_nonmissing(anchored[variable])
    if len(anchored_values) == 1:
        return anchored_values[0], "resolved", "anchor_date_value"
    candidates = anchored if len(anchored_values) > 1 else rows
    populated = candidates.loc[~candidates[variable].map(is_missing)]
    dated = populated.dropna(subset=["_collection_date"])
    if anchored.empty and dated["_collection_date"].nunique() > 1:
        return pd.NA, "unresolved", "unresolved_multiple_dates"
    timed = populated.loc[populated["_time"].notna()]
    if not timed.empty:
        latest_time = max(timed["_time"])
        latest_values = unique_nonmissing(
            timed.loc[timed["_time"].eq(latest_time), variable]
        )
        if len(latest_values) == 1:
            return latest_values[0], "resolved", "latest_timestamp_same_day"
    return pd.NA, "unresolved", "unresolved_same_day_conflict"


def resolve_residual_pipes(
    output: pd.DataFrame,
    sources: pd.DataFrame,
    log_records: list[dict[str, object]],
) -> pd.DataFrame:
    """Resolve analytical pipes omitted from the 09c conflict report.

    Pipe tokens are normalized before conflict detection, so empty tokens and
    alternate numeric representations do not create false conflicts.

    Parameters
    ----------
    output : pd.DataFrame
        Partially finalized episode-level dataset.
    sources : pd.DataFrame
        Visit-level source rows carrying authoritative episode identifiers.
    log_records : list[dict[str, object]]
        Mutable conflict-resolution audit records.

    Returns
    -------
    pd.DataFrame
        Episode-level data with residual scalar analytical pipes resolved or
        replaced by missing values.
    """
    result = output.copy()
    exempt = PROVENANCE_PIPE_COLUMNS | set(IMMUTABLE)
    source_groups = {key: rows for key, rows in sources.groupby(KEYS, sort=False)}
    for variable in result.columns:
        if variable in exempt or variable_group(variable) == "biopsy_pathology":
            continue
        pipe_mask = (
            result[variable].fillna("").astype(str).str.contains("|", regex=False)
        )
        for idx in result.index[pipe_mask]:
            episode = result.loc[idx]
            key = (episode["patient_id"], episode["clinical_episode_id"])
            rows = source_groups.get(key)
            original = episode[variable]
            if rows is not None and variable in rows:
                details = source_details(rows, variable)
            else:
                details = {
                    name: ""
                    for name in (
                        "source_values",
                        "source_dates",
                        "source_times",
                        "source_intervals",
                        "source_protocols",
                    )
                }
            if rows is None or variable not in rows:
                selected, status, method = (
                    pd.NA,
                    "unresolved",
                    "unresolved_multiple_dates",
                )
                origin = "09c_multirow_conflict"
            else:
                cleaned = unique_nonmissing(rows[variable])
                if len(cleaned) <= 1:
                    selected = cleaned[0] if cleaned else pd.NA
                    status, method = "resolved", "normalized_single_value"
                else:
                    selected, status, method = resolve_generic(
                        rows, variable, episode["clinical_anchor_date"]
                    )
                origin = "09c_multirow_conflict"
            result.at[idx, variable] = selected
            log_records.append(
                {
                    **dict(zip(KEYS, key)),
                    "variable_name": variable,
                    "original_collapsed_value": original,
                    **details,
                    "clinical_anchor_date": episode["clinical_anchor_date"],
                    "selected_value": selected,
                    "resolution_status": status,
                    "resolution_method": method,
                    "source_conflict": True,
                    "conflict_origin": origin,
                }
            )
    return result
