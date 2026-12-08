"""Summarize source fields, date resolution, and baseline context."""

from __future__ import annotations

import pandas as pd

from .config import COLUMN_ALIASES, FIELD_RESOLUTION_TARGETS, PRESERVED_METADATA
from .normalization import _resolve


def build_source_schema_qc(raw: pd.DataFrame, source_file: str) -> pd.DataFrame:
    """Summarize the structure and completeness of one raw BTRIS extract.

    Parameters
    ----------
    raw : pd.DataFrame
        Raw extract before field normalization.
    source_file : str
        Source-file provenance label.

    Returns
    -------
    pd.DataFrame
        One structural summary row per raw column, without source values.
    """
    n_rows = len(raw)
    return pd.DataFrame(
        [
            {
                "source_file": source_file,
                "raw_column_name": str(column),
                "dtype": str(raw[column].dtype),
                "n_rows": n_rows,
                "n_nonmissing": int(raw[column].notna().sum()),
                "pct_nonmissing": (
                    float(raw[column].notna().mean() * 100) if n_rows else 0.0
                ),
            }
            for column in raw.columns
        ]
    )


def build_field_resolution_qc(
    raw: pd.DataFrame,
    source_file: str,
    column_aliases: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Audit exact alias resolution for required normalized fields.

    Parameters
    ----------
    raw : pd.DataFrame
        Raw extract before field normalization.
    source_file : str
        Source-file provenance label.
    column_aliases : dict[str, list[str]], optional
        Alias mapping to audit. Defaults to the production mappings.

    Returns
    -------
    pd.DataFrame
        One resolution result per required target field.
    """
    aliases = {**COLUMN_ALIASES, **PRESERVED_METADATA}
    if column_aliases is not None:
        aliases.update(column_aliases)
    rows = []
    for target in FIELD_RESOLUTION_TARGETS:
        source = _resolve(raw.columns, aliases.get(target, []))
        n_nonmissing = int(raw[source].notna().sum()) if source else 0
        rows.append(
            {
                "source_file": source_file,
                "target_field": target,
                "resolved_raw_column": source if source else pd.NA,
                "resolved": source is not None,
                "n_rows": len(raw),
                "n_nonmissing_resolved_column": n_nonmissing,
                "pct_nonmissing_resolved_column": (
                    n_nonmissing / len(raw) * 100 if len(raw) else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


def build_lab_date_resolution_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate date provenance and matching coverage without patient identifiers."""
    frame = labs.assign(
        _valid_date=labs["lab_date"].notna(),
        _matched=labs["matched_clinical_episode_id"].notna(),
        _recovered_match=labs["lab_date_is_fallback"] & labs["matched_clinical_episode_id"].notna(),
        _missing_date=labs["lab_date"].isna(),
        _extended=labs["episode_match_method"].eq("extended_180d"),
    )
    return (
        frame.groupby(
            ["source_protocol", "source_file", "lab_date_primary_source",
             "lab_date_source", "lab_date_type"], dropna=False
        ).agg(
            n_records=("lab_date", "size"),
            n_primary_valid=("lab_date_primary_valid", "sum"),
            n_valid_dates=("_valid_date", "sum"),
            n_fallback_dates=("lab_date_is_fallback", "sum"),
            n_missing_dates=("_missing_date", "sum"),
            n_candidates_disagree=("lab_date_candidates_disagree", "sum"),
            n_result_before_collection=("lab_result_before_collection", "sum"),
            n_report_before_collection=("lab_report_before_collection", "sum"),
            n_matched=("_matched", "sum"),
            n_matched_with_recovered_date=("_recovered_match", "sum"),
            n_extended_matches=("_extended", "sum"),
        ).reset_index()
    )


def build_baseline_context_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Summarize baseline timing without representing absent baselines as zero."""
    qc = (
        labs.groupby(
            [
                "patient_id",
                "has_clinical_baseline",
                "clinical_baseline_episode_id",
                "clinical_baseline_date",
            ],
            dropna=False,
        )
        .agg(
            n_total_lab_records=("patient_id", "size"),
            n_prebaseline_lab_records=(
                "days_from_clinical_baseline",
                lambda x: x.lt(0).sum(),
            ),
            n_same_day_lab_records=(
                "days_from_clinical_baseline",
                lambda x: x.eq(0).sum(),
            ),
            n_postbaseline_lab_records=(
                "days_from_clinical_baseline",
                lambda x: x.gt(0).sum(),
            ),
            min_days_from_baseline=("days_from_clinical_baseline", "min"),
            max_days_from_baseline=("days_from_clinical_baseline", "max"),
        )
        .reset_index()
    )
    timing = [
        "n_prebaseline_lab_records",
        "n_same_day_lab_records",
        "n_postbaseline_lab_records",
        "min_days_from_baseline",
        "max_days_from_baseline",
    ]
    qc.loc[~qc["has_clinical_baseline"], timing] = pd.NA
    return qc
