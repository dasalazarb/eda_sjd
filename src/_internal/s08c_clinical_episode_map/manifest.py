"""Build episode manifests and preserve source-value provenance."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from .assignment import _date_stats
from .preparation import (
    collapse_values,
    _data_columns,
    _display,
    has_information,
    resolve_preferred_value,
)


def build_manifest(assigned: pd.DataFrame, source_intervals: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build one calculated manifest record per frozen episode."""
    del source_intervals; records = []
    for (patient_id, episode_id), rows in assigned.groupby(["patient_id", "clinical_episode_id"], sort=True):
        stats = _date_stats(rows); review = bool(rows["manual_review_required"].any() or (stats["span"] is not pd.NA and stats["span"] >= 365))
        reasons = _display(rows.loc[rows["manual_review_reason"].astype(str).ne(""), "manual_review_reason"])
        if stats["span"] is not pd.NA and stats["span"] >= 365: reasons = _display([reasons, "episode span >=365 days"])
        records.append({"patient_id": patient_id, "clinical_episode_id": episode_id, "intervals_involved": _display(rows["interval_name"]), "representative_interval": rows["representative_interval"].iloc[0], "episode_start_date": stats["start"], "clinical_anchor_date": rows["representative_date"].iloc[0], "episode_end_date": stats["end"], "episode_span_days": stats["span"], "n_source_dates": len(stats["dates"]), "source_dates": _display(stats["dates"]), "n_raw_rows": len(rows), "visit_type": rows["visit_type"].iloc[0], "clinical_visit": bool(rows["clinical_visit"].any()), "manual_review_required": review, "manual_review_reason": reasons, "assignment_rule": _display(rows["assignment_rule"]), "merge_stage": _display(rows["merge_stage"]), "cross_interval_merge": rows["interval_normalized"].nunique(dropna=False) > 1, "cross_year_merge": stats["cross_year"], "long_interval_span_warning": bool(stats["span"] is not pd.NA and stats["span"] >= 365), "possible_date_entry_error": stats["possible_error"], "optional_adjudication": _display(rows["optional_adjudication"]), "optional_cluster_ids": _display(rows["optional_cluster_id"]), "interval_order_anomaly": False, "exceptional_merge": False})
    return pd.DataFrame(records)


def collapse_episode_rows(rows: pd.DataFrame) -> pd.Series:
    """Collapse an episode with principal-source precedence and conflict preservation."""
    ordered = rows.sort_values(["episode_precedence", "collection_date", "row_id_raw"], na_position="last"); representative = ordered["representative_interval"].iloc[0]
    primary = ordered.loc[ordered["interval_name"].eq(representative)]; secondary = ordered.loc[~ordered.index.isin(primary.index)]; collapsed = {}
    for column in _data_columns(rows):
        collapsed[column], _ = resolve_preferred_value(collapse_values(primary[column]), collapse_values(secondary[column]), representative, _display(secondary["interval_name"]))
    return pd.Series(collapsed)


def build_source_value_provenance(
    assigned: pd.DataFrame,
    variables: Iterable[str] | None = None,
    conflict_keys: pd.DataFrame | Iterable[tuple[object, str]] | None = None,
) -> pd.DataFrame:
    """Return source values, optionally restricted to exact conflict keys."""
    keys: set[tuple[object, str]] | None = None
    if conflict_keys is not None:
        if isinstance(conflict_keys, pd.DataFrame):
            keys = (
                set(conflict_keys[["clinical_episode_id", "variable"]].itertuples(index=False, name=None))
                if {"clinical_episode_id", "variable"}.issubset(conflict_keys)
                else set()
            )
        else:
            keys = set(conflict_keys)
    clinical_columns = (
        sorted({variable for _, variable in keys})
        if keys is not None
        else (list(variables) if variables is not None else _data_columns(assigned))
    )
    output_columns = ["patient_id", "clinical_episode_id", "row_id_raw", "variable", "source_value", "source_date", "source_interval", "optional_cluster_id", "selected_value", "selection_rule"]
    if not clinical_columns:
        return pd.DataFrame(columns=output_columns)
    selected: dict[object, pd.Series] = {}
    selected_by_key: dict[tuple[object, str], object] = {}
    if isinstance(conflict_keys, pd.DataFrame) and {
        "clinical_episode_id", "variable", "selected_value"
    }.issubset(conflict_keys):
        selected_by_key = {
            (episode_id, variable): selected_value
            for episode_id, variable, selected_value in conflict_keys[
                ["clinical_episode_id", "variable", "selected_value"]
            ].itertuples(index=False, name=None)
        }
    if keys is None:
        selected = {
            episode_id: collapse_episode_rows(rows)
            for episode_id, rows in assigned.groupby("clinical_episode_id")
        }
    else:
        missing_selected = keys - set(selected_by_key)
        if missing_selected:
            episode_groups = {
                episode_id: rows
                for episode_id, rows in assigned.groupby("clinical_episode_id", sort=False)
            }
            for episode_id, variable in missing_selected:
                rows = episode_groups[episode_id].sort_values(
                    ["episode_precedence", "collection_date", "row_id_raw"],
                    na_position="last",
                )
                representative = rows["representative_interval"].iloc[0]
                primary = rows.loc[rows["interval_name"].eq(representative), variable]
                secondary = rows.loc[~rows["interval_name"].eq(representative), variable]
                selected_by_key[(episode_id, variable)] = resolve_preferred_value(
                    collapse_values(primary), collapse_values(secondary), representative, "secondary"
                )[0]
    working = assigned.reset_index(drop=True)
    value_parts: list[pd.DataFrame] = []
    for variable in clinical_columns:
        variable_rows = working
        if keys is not None:
            episode_ids = {episode_id for episode_id, key_variable in keys if key_variable == variable}
            variable_rows = working.loc[
                working["clinical_episode_id"].isin(episode_ids)
            ]
        informative = variable_rows.loc[has_information(variable_rows[variable])]
        if informative.empty:
            continue
        part = informative[
            ["patient_id", "clinical_episode_id", "row_id_raw", "collection_date", "interval_name", "optional_cluster_id"]
        ].copy()
        part["variable"] = variable
        part["source_value"] = informative[variable]
        value_parts.append(part)
    if not value_parts:
        return pd.DataFrame(columns=output_columns)
    # Avoid pandas comparing non-scalar DataFrame.attrs during concat.
    # These intermediate attrs are not part of the provenance table.
    for part in value_parts:
        part.attrs = {}
    result = pd.concat(value_parts, ignore_index=True)
    result = result.rename(columns={"collection_date": "source_date", "interval_name": "source_interval"})
    result["selected_value"] = [
        selected_by_key[(episode_id, variable)]
        if keys is not None
        else selected[episode_id].get(variable)
        for episode_id, variable in zip(result["clinical_episode_id"], result["variable"])
    ]
    result["selection_rule"] = "principal_precedence_preserve_all_sources"
    return result[output_columns]
