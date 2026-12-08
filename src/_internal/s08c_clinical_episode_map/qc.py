"""Build episode assignment diagnostics and validate coverage."""

from __future__ import annotations

import pandas as pd

from .assignment import _documented_independent
from .config import DATE_TERMS, NATURAL_HISTORY
from .preparation import (
    collapse_values,
    _components,
    _data_columns,
    _display,
    has_information,
    _informative_columns,
    _is_15d_optional,
    _is_optional,
    resolve_preferred_value,
    _unique_values,
)


def find_incompatible_variables(record_a: pd.DataFrame, record_b: pd.DataFrame) -> list[dict[str, object]]:
    """Find differing populated clinical values, excluding date/provenance fields."""
    conflicts = []
    for column in sorted(set(_data_columns(record_a)) & set(_data_columns(record_b))):
        left, right = _unique_values(record_a[column]), _unique_values(record_b[column])
        if left and right and {str(v).strip() for v in left} != {str(v).strip() for v in right}:
            conflicts.append({"variable": column, "value_a": collapse_values(left), "value_b": collapse_values(right)})
    return conflicts


def build_optional_pair_qc(
    assigned: pd.DataFrame, pair_decisions: pd.DataFrame
) -> pd.DataFrame:
    """Enrich frozen Optional pair decisions without changing assignments."""
    if pair_decisions.empty:
        return pair_decisions.copy()
    assigned = assigned.copy(deep=False)
    assigned.attrs = {}
    rows_by_id = {
        row_id: rows
        for row_id, rows in assigned.groupby("row_id_raw", sort=False)
    }
    records: list[dict[str, object]] = []
    for decision in pair_decisions.to_dict("records"):
        left = rows_by_id[decision["row_id_a"]]
        right = rows_by_id[decision["row_id_b"]]
        record = dict(decision)
        record.update(
            {
                "date_a": left["collection_date"].iloc[0],
                "date_b": right["collection_date"].iloc[0],
                "components_a": _display(sorted(_components(left))),
                "components_b": _display(sorted(_components(right))),
                "incremental_fields_a": _display(
                    sorted(_informative_columns(left) - _informative_columns(right))
                ),
                "incremental_fields_b": _display(
                    sorted(_informative_columns(right) - _informative_columns(left))
                ),
                "contradictions": _display(
                    conflict["variable"]
                    for conflict in find_incompatible_variables(left, right)
                ),
                "independent_event_evidence": (
                    _documented_independent(left) or _documented_independent(right)
                ),
            }
        )
        records.append(record)
    return pd.DataFrame(records)


def build_value_conflicts(assigned: pd.DataFrame) -> pd.DataFrame:
    """Record every conflicting clinical value with row/date/source provenance."""
    output_columns = [
        "patient_id",
        "clinical_episode_id",
        "variable",
        "source_values",
        "source_dates",
        "source_intervals",
        "source_row_ids",
        "source_protocols",
        "merge_rule",
        "conflict_type",
        "selected_value",
        "selection_rule",
    ]
    # Do not propagate large runtime audit attrs into every group or Series.
    assigned = assigned.copy(deep=False)
    assigned.attrs = {}
    records = []
    clinical_columns = _data_columns(assigned)
    multi = assigned.loc[
        assigned.duplicated(["patient_id", "clinical_episode_id"], keep=False)
    ]
    for (patient_id, episode_id), rows in multi.groupby(
        ["patient_id", "clinical_episode_id"], sort=True
    ):
        ordered = rows.sort_values(
            ["episode_precedence", "collection_date", "row_id_raw"],
            na_position="last",
        )
        populated_counts = rows[clinical_columns].notna().sum(axis=0)
        candidate_columns = populated_counts.index[populated_counts.ge(2)]
        representative = ordered["representative_interval"].iloc[0]
        primary_mask = ordered["interval_name"].eq(representative)
        detail_columns = ["collection_date", "interval_name", "interval_normalized",
                          "row_id_raw", "merge_rule"]
        if "source_protocol" in rows:
            detail_columns.append("source_protocol")
        for column in candidate_columns:
            values = rows[column]
            # A subset cannot add unique values. Only materialize details for
            # candidates that could satisfy the original conflict definition.
            if len(_unique_values(values)) < 2:
                continue
            informative = has_information(values)
            if len(_unique_values(values.loc[informative])) < 2:
                continue
            populated = rows.loc[informative, [column, *detail_columns]]
            primary = ordered.loc[primary_mask, column]
            secondary = ordered.loc[~primary_mask, column]
            selected_value, _ = resolve_preferred_value(
                collapse_values(primary),
                collapse_values(secondary),
                representative,
                "secondary",
            )
            intervals = populated["interval_normalized"]; conflict_type = "same_interval_conflict" if intervals.nunique() == 1 else ("15d_natural_conflict" if intervals.eq(NATURAL_HISTORY).any() and intervals.map(_is_15d_optional).any() else ("optional_main_conflict" if intervals.map(_is_optional).any() else "temporal_value_change"))
            records.append({"patient_id": patient_id, "clinical_episode_id": episode_id, "variable": column, "source_values": _display(populated[column]), "source_dates": _display(populated["collection_date"]), "source_intervals": _display(populated["interval_name"]), "source_row_ids": _display(populated["row_id_raw"]), "source_protocols": _display(populated.get("source_protocol", pd.Series(dtype=object))), "merge_rule": _display(populated["merge_rule"]), "conflict_type": conflict_type, "selected_value": selected_value, "selection_rule": "principal_precedence_preserve_all_sources"})
    return pd.DataFrame(records, columns=output_columns)


def build_date_discrepancies(assigned: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Build temporal QC separately from clinical value conflicts."""
    records = []
    assigned = assigned.copy(deep=False)
    assigned.attrs = {}
    date_columns = [c for c in assigned if any(term in str(c).casefold() for term in DATE_TERMS) and c != "collection_date"]
    required = list(dict.fromkeys(["clinical_episode_id", "row_id_raw", *date_columns]))
    episode_rows = {episode_id: rows for episode_id, rows in assigned[required].groupby("clinical_episode_id", sort=False)}
    for _, episode in manifest.iterrows():
        rows = episode_rows[episode["clinical_episode_id"]]
        differing_fields = [c for c in date_columns if rows[c].nunique(dropna=True) > 1]
        if episode["n_source_dates"] > 1 or differing_fields:
            records.append({"patient_id": episode["patient_id"], "clinical_episode_id": episode["clinical_episode_id"], "intervals": episode["intervals_involved"], "source_dates": episode["source_dates"], "source_row_ids": _display(rows["row_id_raw"]), "episode_span_days": episode["episode_span_days"], "date_discrepancy_detected": True, "possible_date_entry_error": episode["possible_date_entry_error"], "date_error_evidence": "same month/day in different years" if episode["possible_date_entry_error"] else "multiple source dates retained", "date_field_discrepancies": _display(differing_fields), "manual_review_required": episode["manual_review_required"]})
    return pd.DataFrame(records)


def build_long_interval_spans(assigned: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Return every successfully merged episode spanning at least 365 days."""
    records = []
    assigned = assigned.copy(deep=False)
    assigned.attrs = {}
    required = ["clinical_episode_id", "row_id_raw", "collection_date"]
    episode_rows = {episode_id: rows for episode_id, rows in assigned[required].groupby("clinical_episode_id", sort=False)}
    for _, episode in manifest.loc[manifest["long_interval_span_warning"]].iterrows():
        rows = episode_rows[episode["clinical_episode_id"]]
        records.append({"patient_id": episode["patient_id"], "clinical_episode_id": episode["clinical_episode_id"], "interval": episode["representative_interval"], "min_date": episode["episode_start_date"], "max_date": episode["episode_end_date"], "span_days": episode["episode_span_days"], "years": _display(rows["collection_date"].dropna().dt.year), "source_dates": episode["source_dates"], "source_row_ids": _display(rows["row_id_raw"]), "cross_year_merge": episode["cross_year_merge"], "possible_date_entry_error": episode["possible_date_entry_error"], "date_error_evidence": "same month/day in different years" if episode["possible_date_entry_error"] else "no reproducible digit-entry indicator", "manual_review_required": True})
    return pd.DataFrame(records)


def validate_final_assignments(source: pd.DataFrame, assigned: pd.DataFrame) -> tuple[int, int]:
    """Assert exact row conservation, unique assignment, and immutable identity/date fields."""
    counts = assigned["row_id_raw"].value_counts(); unassigned = len(set(source["row_id_raw"])-set(assigned["row_id_raw"])); multiplied = int((counts > 1).sum())
    assert len(source) == len(assigned) and not unassigned and not multiplied
    columns = ["row_id_raw", "patient_id", "collection_date", "interval_name"]
    assert source[columns].sort_values("row_id_raw").reset_index(drop=True).equals(assigned[columns].sort_values("row_id_raw").reset_index(drop=True))
    assert not assigned["clinical_episode_id"].isna().any(); return unassigned, multiplied


def build_merge_summary(assigned: pd.DataFrame, manifest: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    """Build merge counts and hard conservation checks."""
    return pd.DataFrame([{ "n_raw_rows": len(assigned), "n_patients": assigned["patient_id"].nunique(), "n_episodes_before": len(assigned), "n_episodes_final": len(manifest), "n_merges_total": max(0, len(assigned)-len(manifest)), "n_same_interval_merges": int(assigned["merge_rule"].eq("same_normalized_interval_all_dates").sum()-manifest["assignment_rule"].str.contains("same_normalized_interval_all_dates").sum()), "n_15d_to_natural": int(assigned["optional_adjudication"].eq("attached_to_natural_15d").sum()), "n_optional_to_main": int(assigned["optional_adjudication"].eq("attached_to_main").sum()), "n_optional_clinical": int(manifest["visit_type"].eq("optional_independent_clinical").sum()), "n_optional_ambiguous": int(manifest["visit_type"].eq("optional_unresolved").sum()), "n_long_interval_warnings": int(manifest["long_interval_span_warning"].sum()), "raw_rows_unassigned": 0, "raw_rows_multiply_assigned": 0, "episode_assignment_wall_time_seconds": assigned.attrs.get("performance_metrics", {}).get("episode_assignment_seconds", pd.NA)}])
