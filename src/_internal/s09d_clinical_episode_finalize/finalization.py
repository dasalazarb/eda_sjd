"""Assemble the final analytical table from episode-level decisions."""

from __future__ import annotations

import pandas as pd

from .config import (
    ESSDAI_PREFIX,
    ESSDAI_R_PREFIX,
    FINAL_ANALYTIC_DROP_COLUMNS,
    KEYS,
    LOG_COLUMNS,
    PROVENANCE_PIPE_COLUMNS,
    REVIEW_COLUMNS,
)
from .conflict_resolution import (
    display,
    is_missing,
    resolve_generic,
    resolve_residual_pipes,
    source_details,
)
from .essdai import add_essdai_totals, apply_essdai


def parquet_compatible(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert mixed object columns to strings without altering typed columns."""
    output = frame.copy()
    for column in output.select_dtypes(include=["object"]):
        populated = output[column].dropna()
        if populated.empty:
            continue
        text = populated.map(lambda value: isinstance(value, str))
        if text.any() and not text.all():
            output[column] = output[column].map(
                lambda value: pd.NA if is_missing(value) else display(value)
            )
    return output


def strip_processing_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove pipeline-only metadata from the published analytical dataset.

    Parameters
    ----------
    frame : pd.DataFrame
        Finalized episode data, including metadata retained for internal QC.

    Returns
    -------
    pd.DataFrame
        A copy without processing-only columns. Clinical fields, including
        ``source_protocol``, and all rows retain their original values.
    """
    drop_columns = [
        column for column in FINAL_ANALYTIC_DROP_COLUMNS if column in frame.columns
    ]
    return frame.drop(columns=drop_columns)


def finalize(
    collapsed: pd.DataFrame,
    sources: pd.DataFrame,
    conflicts: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resolve conflicts and return the analytical data, audit log, and review queue."""
    output = collapsed.copy()
    log_records: list[dict[str, object]] = []
    output, essdai_log = apply_essdai(output, sources, log_records)
    source_groups = {key: rows for key, rows in sources.groupby(KEYS, sort=False)}
    essdai_names = {
        row["variable"]
        for _, row in conflicts.iterrows()
        if str(row["variable"]).startswith((ESSDAI_PREFIX, ESSDAI_R_PREFIX))
    }
    for _, conflict in conflicts.iterrows():
        variable = str(conflict["variable"])
        if (
            variable in essdai_names
            or variable not in output.columns
            or variable in PROVENANCE_PIPE_COLUMNS
        ):
            continue
        key = (conflict["patient_id"], conflict["clinical_episode_id"])
        rows = source_groups.get(key)
        if rows is None or variable not in rows:
            selected, status, method = pd.NA, "unresolved", "unresolved_multiple_dates"
            details = {
                k: ""
                for k in (
                    "source_values",
                    "source_dates",
                    "source_times",
                    "source_intervals",
                    "source_protocols",
                )
            }
        else:
            selected, status, method = resolve_generic(
                rows, variable, conflict["clinical_anchor_date"]
            )
            details = source_details(rows, variable)
        mask = output["patient_id"].eq(key[0]) & output["clinical_episode_id"].eq(
            key[1]
        )
        output.loc[mask, variable] = selected
        log_records.append(
            {
                **dict(zip(KEYS, key)),
                "variable_name": variable,
                "original_collapsed_value": conflict.get(
                    "observed_values", output.loc[mask, variable].iloc[0]
                ),
                **details,
                "clinical_anchor_date": conflict["clinical_anchor_date"],
                "selected_value": selected,
                "resolution_status": status,
                "resolution_method": method,
                "source_conflict": True,
                "conflict_origin": "09c_multirow_conflict",
            }
        )
    output = resolve_residual_pipes(output, sources, log_records)
    log = pd.DataFrame(log_records, columns=LOG_COLUMNS)
    unresolved = log[log["resolution_status"].eq("unresolved")]
    review = pd.DataFrame(
        [
            {
                "patient_id": row.patient_id,
                "clinical_episode_id": row.clinical_episode_id,
                "variable_name": row.variable_name,
                "candidate_values": row.source_values,
                "candidate_dates": row.source_dates,
                "candidate_times": row.source_times,
                "candidate_sources": row.source_protocols,
                "candidate_intervals": row.source_intervals,
                "clinical_anchor_date": row.clinical_anchor_date,
                "automatic_rule_attempted": row.resolution_method,
                "reason_not_resolved": row.resolution_method,
                "conflict_origin": row.conflict_origin,
            }
            for row in unresolved.itertuples()
        ],
        columns=REVIEW_COLUMNS,
    )
    unresolved_keys = set(map(tuple, unresolved[KEYS].to_numpy()))
    essdai_unresolved = set(
        map(
            tuple,
            unresolved.loc[
                unresolved["variable_name"].str.startswith(ESSDAI_PREFIX), KEYS
            ].to_numpy(),
        )
    )
    output["episode_has_unresolved_conflict"] = [
        tuple(x) in unresolved_keys for x in output[KEYS].to_numpy()
    ]
    output["essdai_has_unresolved_conflict"] = [
        tuple(x) in essdai_unresolved for x in output[KEYS].to_numpy()
    ]
    method_groups = (
        log.groupby(KEYS)["resolution_method"].agg(lambda x: set(x))
        if not log.empty
        else {}
    )
    quality = []
    for key in output[KEYS].itertuples(index=False, name=None):
        methods = method_groups.get(key, set())
        if key in unresolved_keys:
            quality.append("unresolved")
        elif not methods:
            quality.append("direct_single_value")
        elif len(methods) > 1:
            quality.append("mixed_resolutions")
        else:
            quality.append(
                {
                    "anchor_date_value": "anchor_date_resolved",
                    "assessment_completeness": "completeness_resolved",
                    "latest_timestamp_same_day": "timestamp_resolved",
                }.get(next(iter(methods)), next(iter(methods)))
            )
    output["analytic_resolution_quality"] = quality
    return add_essdai_totals(output), log, review, essdai_log
