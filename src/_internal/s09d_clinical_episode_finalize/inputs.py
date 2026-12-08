"""Load source visits and align them to episode assignments."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .conflict_resolution import is_missing


def find_column(frame: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    """Find the first exact or suffix-matching source column."""
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    for candidate in candidates:
        matches = [c for c in frame.columns if str(c).endswith(f"__{candidate}")]
        if matches:
            return matches[0]
    return None


def load_sources(visits_path: Path, row_map_path: Path) -> pd.DataFrame:
    """Attach authoritative episode IDs to raw source rows by ``row_id_raw``."""
    visits = pd.read_parquet(visits_path)
    row_map = pd.read_parquet(row_map_path)
    required = {"row_id_raw", "patient_id", "clinical_episode_id", "collection_date"}
    missing = required.difference(row_map.columns)
    if missing:
        raise ValueError(f"row map missing required columns: {sorted(missing)}")
    if row_map["row_id_raw"].duplicated().any():
        raise ValueError("row map contains multiply assigned row_id_raw values")
    metadata = [
        c
        for c in [
            "row_id_raw",
            "patient_id",
            "clinical_episode_id",
            "collection_date",
            "interval_name",
            "source_protocol",
            "assignment_rule",
        ]
        if c in row_map
    ]
    renamed = {c: f"{c}_map" for c in metadata if c != "row_id_raw"}
    source = visits.merge(
        row_map[metadata].rename(columns=renamed),
        on="row_id_raw",
        how="inner",
        validate="one_to_one",
    )
    source["patient_id"] = source["patient_id_map"]
    source["clinical_episode_id"] = source["clinical_episode_id_map"]
    source["_collection_date"] = pd.to_datetime(
        source["collection_date_map"], errors="coerce"
    ).dt.normalize()
    time_col = find_column(source, ["ids__time_24_hour", "time_24_hour"])
    source["_time"] = (
        pd.to_datetime(source[time_col], errors="coerce", format="mixed").dt.time
        if time_col
        else pd.NaT
    )
    source["_stable_order"] = range(len(source))
    source["_collection_datetime"] = source["_collection_date"]
    if time_col:
        time_text = source[time_col].astype("string").fillna("")
        combined = source["_collection_date"].dt.strftime("%Y-%m-%d") + " " + time_text
        parsed = pd.to_datetime(combined, errors="coerce", format="mixed")
        source["_collection_datetime"] = parsed.fillna(source["_collection_date"])
    source["_interval"] = source.get(
        "interval_name_map", pd.Series(pd.NA, index=source.index)
    )
    protocol_col = find_column(source, ["source_protocol", "protocol"])
    source["_protocol"] = source[protocol_col] if protocol_col else pd.NA
    support_terms = ("physician", "system_review", "physical_exam", "essdai")
    support_columns = [
        column
        for column in source.columns
        if any(term in str(column).casefold() for term in support_terms)
        and not str(column).startswith("_")
    ]
    source["_clinical_anchor_support"] = (
        source[support_columns].apply(
            lambda row: sum(not is_missing(value) for value in row), axis=1
        )
        if support_columns
        else 0
    )
    return source
