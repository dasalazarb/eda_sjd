"""Prepare source visits, presence flags, and activity units."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

import pandas as pd

from .config import (
    COMPONENT_PATTERNS,
    DATE_TERMS,
    MISSING_UPPER,
    NATURAL_HISTORY,
    NORMALIZED_PHASE_ORDER,
    TECHNICAL_COLUMNS,
)


def resolve_column(df: pd.DataFrame, names: Iterable[str], required: bool = True) -> str | None:
    """Resolve the first exact or uniquely group-prefixed column name."""
    for name in names:
        if name in df.columns:
            return name
        matches = [str(column) for column in df if str(column).endswith(f"__{name}")]
        if len(matches) == 1:
            return matches[0]
    if required:
        raise ValueError(f"Required column not found; tried {list(names)}")
    return None


def _normalized_interval(value: object) -> str:
    """Normalize whitespace/case for identity comparison without changing source labels."""
    return "" if pd.isna(value) else re.sub(r"\s+", " ", str(value).strip().casefold())


def _is_15d_optional(value: str) -> bool:
    return value.startswith("15d optional evaluation")


def _is_optional(value: str) -> bool:
    return value.startswith("optional evaluation") or _is_15d_optional(value)


def get_episode_priority(interval_name: object) -> str:
    """Classify an interval for deterministic clinical episode precedence."""
    normalized = _normalized_interval(interval_name)
    if normalized == NATURAL_HISTORY:
        return "natural"
    if _is_15d_optional(normalized):
        return "15d_optional"
    if normalized in NORMALIZED_PHASE_ORDER:
        return f"phase_{NORMALIZED_PHASE_ORDER[normalized]}"
    if _is_optional(normalized):
        return "optional"
    return "other"


def intervals_are_compatible(interval_a: object, interval_b: object) -> bool:
    """Return compatibility without ever declaring two distinct principals identical."""
    left, right = _normalized_interval(interval_a), _normalized_interval(interval_b)
    if left == right:
        return True
    if {left, right} and ((left == NATURAL_HISTORY and _is_15d_optional(right)) or (right == NATURAL_HISTORY and _is_15d_optional(left))):
        return True
    return (_is_optional(left) and not _is_optional(right)) or (_is_optional(right) and not _is_optional(left))


def has_information(series: pd.Series) -> pd.Series:
    """Mark populated values while retaining zero, False, No, and negative values."""
    result = series.notna()
    if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
        text = series.astype("string").str.strip()
        result &= text.notna() & ~text.str.upper().isin(MISSING_UPPER)
    return result.fillna(False)


def _unique_values(values: Iterable[object]) -> list[object]:
    unique, seen = [], set()
    for value in values:
        if pd.isna(value):
            continue
        text = str(value).strip()
        if not text or text.upper() in MISSING_UPPER:
            continue
        if text not in seen:
            unique.append(value); seen.add(text)
    return unique


def collapse_values(values: Iterable[object]) -> object:
    """Collapse unique nonmissing values without discarding disagreements."""
    unique = _unique_values(values)
    if not unique:
        return pd.NA
    return unique[0] if len(unique) == 1 else " | ".join(map(lambda x: str(x).strip(), unique))


def resolve_preferred_value(preferred_value: object, secondary_value: object, preferred_source: object, secondary_source: object) -> tuple[object, bool]:
    """Select the preferred populated source and report disagreement."""
    del preferred_source, secondary_source
    preferred, secondary = _unique_values([preferred_value]), _unique_values([secondary_value])
    if not preferred:
        return (secondary[0] if secondary else pd.NA), False
    if not secondary:
        return preferred[0], False
    return preferred[0], str(preferred[0]).strip() != str(secondary[0]).strip()


def prepare_visits(visits: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create working columns while retaining every original source field."""
    patient_col = resolve_column(visits, ("patient_id", "patient_record_number"))
    interval_col = resolve_column(visits, ("interval_name",))
    date_col = resolve_column(visits, ("collection_date", "visit_date", "visit_datetime"))
    row_col = resolve_column(visits, ("row_id_raw",), required=False)
    result = visits.copy(); result["_source_order"] = range(len(result))
    result["patient_id"] = result[patient_col]; result["interval_name"] = result[interval_col]
    result["interval_normalized"] = result["interval_name"].map(_normalized_interval)
    result["collection_date"] = pd.to_datetime(result[date_col], errors="coerce").dt.normalize()
    result["collection_year"] = result["collection_date"].dt.year.astype("Int64")
    result["row_id_raw"] = result[row_col] if row_col else result["_source_order"]
    if result["patient_id"].isna().any():
        raise ValueError("patient_id contains missing values")
    if result["row_id_raw"].isna().any() or result["row_id_raw"].duplicated().any():
        raise ValueError("row_id_raw must be complete and unique")
    provenance = [str(c) for c in visits if any(t in str(c).lower() for t in ("protocol", "origin", "source"))]
    return result, list(dict.fromkeys(provenance))


def add_presence_flags(visits: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic component evidence derived from informative source values."""
    result = visits.copy()
    for component, patterns in COMPONENT_PATTERNS.items():
        columns = [c for c in result if any(pattern in str(c).casefold() for pattern in patterns)]
        result[f"has_{component}"] = pd.concat([has_information(result[c]) for c in columns], axis=1).any(axis=1) if columns else False
    return result


def build_atomic_activity_units(flagged_rows: pd.DataFrame, provenance_columns: Iterable[str] = ()) -> pd.DataFrame:
    """Create one immutable activity unit per raw source row."""
    units = flagged_rows.copy()
    units["atomic_activity_unit_id"] = units["row_id_raw"].map(lambda value: f"row-{value}")
    units["daily_activity_unit_id"] = units["atomic_activity_unit_id"]
    units["row_ids_involved"] = units["row_id_raw"].map(lambda value: (value,))
    units["interval_names_involved"] = units["interval_name"].map(lambda value: () if pd.isna(value) else (str(value),))
    for column in provenance_columns:
        units[f"{column}_involved"] = units[column].map(lambda value: () if pd.isna(value) else (str(value),))
    return units


def build_daily_activity_units(flagged_rows: pd.DataFrame, provenance_columns: Iterable[str] = ()) -> pd.DataFrame:
    """Backward-compatible alias with no same-day consolidation."""
    return build_atomic_activity_units(flagged_rows, provenance_columns)


def _data_columns(rows: pd.DataFrame) -> list[str]:
    """Return clinical data columns, excluding dates, IDs, flags, and provenance."""
    columns = []
    for column in rows:
        text, leaf = str(column).casefold(), str(column).split("__")[-1]
        if leaf in TECHNICAL_COLUMNS or str(column).startswith("has_") or str(column).endswith("_involved"):
            continue
        if any(term in text for term in DATE_TERMS) or any(term in text for term in ("source_", "protocol", "origin", "identifier", "subject_number")):
            continue
        columns.append(str(column))
    return columns


def _components(rows: pd.DataFrame) -> set[str]:
    return {name.removeprefix("has_") for name in rows if name.startswith("has_") and bool(rows[name].fillna(False).any())}


def _informative_columns(rows: pd.DataFrame) -> set[str]:
    return {column for column in _data_columns(rows) if has_information(rows[column]).any()}


def _display(values: Iterable[object]) -> str:
    return " | ".join(str(value) for value in dict.fromkeys(values) if pd.notna(value))


def _stable_id(prefix: str, patient_id: object, row_ids: Iterable[object]) -> str:
    payload = f"{patient_id}|" + "|".join(sorted(map(str, row_ids)))
    return f"{prefix}{hashlib.sha1(payload.encode()).hexdigest()[:12]}"
