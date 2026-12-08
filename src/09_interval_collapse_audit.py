from __future__ import annotations

import argparse
from dataclasses import dataclass
from time import perf_counter

import pandas as pd

from common import (
    ANALYTIC_DIR,
    MISSING_TOKENS,
    QC_DIR,
    TABLES_DIR,
    build_targeted_eda_sheets,
    execution,
    ExecutionSummary,
    merge_sheet_dicts,
    print_kv,
    print_script_overview,
    print_step,
    resolve_canonical_column,
    save_parquet_and_csv,
    script_output_dir,
    write_eda_sheets_xlsx,
    write_frame,
)

MISSING_TOKEN_UPPER = {str(token).upper() for token in MISSING_TOKENS}
ANS_PREFIX = "ans__"
AUTO_PREFIX = "autonomic_nervous_system_questionnaire__"
NH_INTERVAL = "Natural History Protocol 478 Interval"
SAME_DATE_PREFERRED_COLUMNS = {
    "ids__patient_record_number", "ids__interval_name", "ids__subject_number", "ids__site_name",
    "ids__dob", "ids__race", "ids__ethnicity", "ids__sex", "ids__age_at_visit",
    "ids__visit_date", "ids__time_24_hour", "visit_summary_form__sjogrens_class",
    "vital_signs__bp_systolic__", "vital_signs__bp_diastolic__", "vital_signs__pulse",
    "vital_signs__respiratory_rate", "vital_signs__temp", "visit_date", "time_24_hour",
    "visit_datetime", "source_protocol", "source_file", "row_id_raw", "dup_rank",
    "duplicate_group_id", "visit_datetime_adjustment_seconds", "comparison_type",
}
ANALYSIS_EXCLUDED_VARS = {
    "row_id_raw",
    "visit_datetime",
    "duplicate_group_id",
    "row_id",
    "unnamed: 0",
    "index",
    "record_id",
    "time_24_hour",
    "ids__time_24_hour",
    "visit_date",
    "ids__visit_date",
    "visit_datetime_adjustment_seconds",
    "dup_rank",
}


@dataclass(frozen=True)
class CollapseConfig:
    collapse: bool


def _normalize_yes_no(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"yes", "y", "true", "1"}:
        return True
    if normalized in {"no", "n", "false", "0"}:
        return False
    raise argparse.ArgumentTypeError("collapse must be one of: yes/no, true/false, 1/0")


def _parse_args() -> CollapseConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Audits repeated measures inside PATIENT_RECORD_NUMBER x INTERVAL_NAME and "
            "optionally collapses them into one row per patient-interval."
        )
    )
    parser.add_argument(
        "--collapse",
        default="yes",
        type=_normalize_yes_no,
        help="Set to yes/no to save a collapsed table (default: yes).",
    )
    args = parser.parse_args()
    return CollapseConfig(collapse=bool(args.collapse))


def _resolve_columns(visits: pd.DataFrame) -> tuple[str, str, str]:
    subject_col = resolve_canonical_column(visits, "patient_record_number")
    interval_col = resolve_canonical_column(visits, "interval_name")

    try:
        visit_date_col = resolve_canonical_column(visits, "visit_date")
    except KeyError:
        visit_datetime_col = resolve_canonical_column(visits, "visit_datetime")
        visits["visit_date"] = pd.to_datetime(visits[visit_datetime_col], errors="coerce").dt.normalize()
        visit_date_col = "visit_date"

    return subject_col, interval_col, visit_date_col


def _normalize_missing_values(series: pd.Series) -> pd.Series:
    out = series.copy()
    if pd.api.types.is_object_dtype(out) or pd.api.types.is_string_dtype(out):
        str_values = out.astype("string").str.strip()
        missing_mask = str_values.isna() | str_values.str.upper().isin(MISSING_TOKEN_UPPER)
        str_values = str_values.mask(missing_mask, pd.NA)
        return str_values
    return out


def _collapse_column(series: pd.Series):
    normalized = _normalize_missing_values(series)
    non_missing = normalized.dropna()

    if non_missing.empty:
        return pd.NA

    unique_values = sorted({str(v).strip() for v in non_missing if pd.notna(v)})
    if len(unique_values) == 1:
        return unique_values[0]

    # Explicit conflict representation (e.g., "yes | no").
    return " | ".join(unique_values)


def _parse_numeric_token(token: str) -> float | None:
    candidate = token.strip().replace(",", ".")
    if not candidate:
        return None
    try:
        return float(candidate)
    except ValueError:
        return None


def _format_numeric(value: float) -> object:
    if pd.isna(value):
        return pd.NA
    if float(value).is_integer():
        return int(value)
    return float(value)


def _collapse_age_at_visit_column(series: pd.Series):
    normalized = _normalize_missing_values(series)
    numeric_values: list[float] = []

    for value in normalized.dropna():
        for token in _tokenize_cell(value):
            parsed = _parse_numeric_token(token)
            if parsed is not None:
                numeric_values.append(parsed)

    if numeric_values:
        return _format_numeric(max(numeric_values))

    return _collapse_column(series)


def _tokenize_cell(value: object) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    parts = [part.strip() for part in text.split("|")]
    return [part for part in parts if part]


def _merge_cell_values(values: list[object]) -> object:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        for token in _tokenize_cell(value):
            key = token.casefold()
            if key in seen:
                continue
            seen.add(key)
            merged.append(token)
    if not merged:
        return pd.NA
    if len(merged) == 1:
        return merged[0]
    return " | ".join(merged)


def _prefix_map(columns: list[str], prefix: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for col in columns:
        if col.startswith(prefix):
            suffix = col[len(prefix) :]
            out.setdefault(suffix, []).append(col)
    return out


def _merge_ans_autonomic_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    colnames = [str(c) for c in out.columns]
    ans_map = _prefix_map(colnames, ANS_PREFIX)
    auto_map = _prefix_map(colnames, AUTO_PREFIX)
    shared_suffixes = sorted(set(ans_map).intersection(auto_map))

    for suffix in shared_suffixes:
        source_cols = [*ans_map[suffix], *auto_map[suffix]]
        merged_col = f"{ANS_PREFIX}{suffix}"
        out[merged_col] = out[source_cols].apply(lambda row: _merge_cell_values(row.tolist()), axis=1)
        drop_cols = [c for c in source_cols if c != merged_col]
        if drop_cols:
            out = out.drop(columns=drop_cols)

    return out, len(shared_suffixes)


def _date_tokens(value: object) -> set[str]:
    """Return normalized calendar-date tokens from a possibly merged cell."""
    normalized_dates: set[str] = set()
    for token in _tokenize_cell(value):
        date = pd.to_datetime(token, errors="coerce")
        if not pd.isna(date):
            normalized_dates.add(date.strftime("%Y-%m-%d"))
    return normalized_dates


def _is_natural_history_interval(value: object) -> bool:
    """Return whether an interval cell contains only the Natural History label."""
    return _tokenize_cell(value) == [NH_INTERVAL]


def _merge_same_date_intervals(
    collapsed: pd.DataFrame,
    subject_col: str,
    interval_col: str,
    visit_date_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge Natural History rows into a non-Natural-History row sharing a date.

    A date match is an exact intersection between normalized date tokens, so a row
    with a pipe-delimited date cell can match a row containing any one of its dates.
    Candidate pairs with two Natural History rows or two non-Natural-History rows
    are retained and recorded without being merged.
    """
    output_rows: list[pd.Series] = []
    report_rows: list[dict[str, object]] = []

    for subject, subject_rows in collapsed.groupby(
        subject_col, sort=False, dropna=False
    ):
        rows = [
            (index, row.copy(), _date_tokens(row[visit_date_col]))
            for index, row in subject_rows.iterrows()
        ]
        consumed_indices: set[object] = set()

        for nh_index, nh_row, nh_dates in rows:
            if nh_index in consumed_indices or not _is_natural_history_interval(
                nh_row[interval_col]
            ):
                continue

            matches = [
                (index, row, dates)
                for index, row, dates in rows
                if index != nh_index and dates.intersection(nh_dates)
            ]
            non_nh_matches = [
                match
                for match in matches
                if not _is_natural_history_interval(match[1][interval_col])
            ]

            if len(non_nh_matches) == 1:
                target_index, target_row, target_dates = non_nh_matches[0]
                if target_index not in consumed_indices:
                    merged_row = target_row.copy()
                    for col in collapsed.columns:
                        if col in SAME_DATE_PREFERRED_COLUMNS:
                            continue
                        merged_row[col] = _collapse_column(
                            pd.Series([target_row[col], nh_row[col]])
                        )
                    output_rows.append(merged_row)
                    consumed_indices.update({nh_index, target_index})
                    report_rows.append(
                        {
                            subject_col: subject,
                            "natural_history_interval": nh_row[interval_col],
                            "other_interval": target_row[interval_col],
                            "shared_visit_dates": " | ".join(
                                sorted(nh_dates.intersection(target_dates))
                            ),
                            "action": "merged_prefer_non_natural_history",
                        }
                    )
                    continue

            for _, matched_row, matched_dates in matches:
                action = (
                    "not_merged_both_natural_history"
                    if _is_natural_history_interval(matched_row[interval_col])
                    else (
                        "not_merged_multiple_non_natural_history_matches"
                        if len(non_nh_matches) > 1
                        else "not_merged_no_non_natural_history_match"
                    )
                )
                report_rows.append(
                    {
                        subject_col: subject,
                        "natural_history_interval": nh_row[interval_col],
                        "other_interval": matched_row[interval_col],
                        "shared_visit_dates": " | ".join(
                            sorted(nh_dates.intersection(matched_dates))
                        ),
                        "action": action,
                    }
                )

        for index, row, _ in rows:
            if index not in consumed_indices:
                output_rows.append(row)

        for left_position, (_, left_row, left_dates) in enumerate(rows):
            if _is_natural_history_interval(left_row[interval_col]):
                continue
            for _, right_row, right_dates in rows[left_position + 1 :]:
                if _is_natural_history_interval(right_row[interval_col]):
                    continue
                shared_dates = left_dates.intersection(right_dates)
                if shared_dates:
                    report_rows.append(
                        {
                            subject_col: subject,
                            "natural_history_interval": pd.NA,
                            "other_interval": _merge_cell_values(
                                [left_row[interval_col], right_row[interval_col]]
                            ),
                            "shared_visit_dates": " | ".join(sorted(shared_dates)),
                            "action": "not_merged_no_natural_history_interval",
                        }
                    )

    report_columns = [
        subject_col,
        "natural_history_interval",
        "other_interval",
        "shared_visit_dates",
        "action",
    ]
    return pd.DataFrame(output_rows, columns=collapsed.columns), pd.DataFrame(
        report_rows, columns=report_columns
    )


def _collapse_normalized(series: pd.Series):
    """Same collapse rule, without normalizing a column once per group."""
    unique_values = sorted({str(v).strip() for v in series if pd.notna(v)})
    return " | ".join(unique_values) if unique_values else pd.NA


def _collapse_visits(sorted_visits: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    prepared = sorted_visits.copy()
    aggregated = {}
    for col in sorted_visits.columns:
        if col in group_cols:
            continue
        if str(col).endswith("age_at_visit"):
            aggregated[col] = _collapse_age_at_visit_column
        else:
            source = sorted_visits[col]
            if pd.api.types.is_object_dtype(source) or pd.api.types.is_string_dtype(source):
                # Preserve the original aggregation dtype and normalize only once.
                prepared[col] = _normalize_missing_values(source).astype(source.dtype)
            aggregated[col] = _collapse_normalized
    return prepared.groupby(group_cols, as_index=False).agg(aggregated)


def _build_audits(
    visits: pd.DataFrame,
    group_cols: list[str],
    excluded_cols: set[str],
    max_examples_per_variable: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute audit counts and examples from repeated groups only."""
    rows: list[dict[str, object]] = []
    examples: list[dict[str, object]] = []
    groups = visits.groupby(group_cols, sort=False)
    sizes = groups.size()
    n_repeated = int((sizes > 1).sum())
    repeated = visits.loc[groups[group_cols[0]].transform("size").gt(1)]
    keys = [repeated[g] for g in group_cols]
    positions = repeated.groupby(group_cols, sort=False).indices if n_repeated else {}

    for col in visits.columns:
        if col in excluded_cols:
            continue
        affected = conflicts = complementary = 0
        if n_repeated:
            normalized = _normalize_missing_values(repeated[col])
            grouped = normalized.groupby(keys, sort=False)
            non_missing = grouped.count()
            distinct = grouped.nunique(dropna=True)
            affected = int((non_missing > 0).sum())
            conflicts = int((distinct > 1).sum())
            complementary = int(((non_missing > 0) & (distinct == 1)).sum())

            # The legacy example rule compares rendered strings, not numeric
            # equality (e.g. 0.0 versus -0.0). Keep both definitions intact.
            if isinstance(normalized.dtype, pd.StringDtype):
                rendered = normalized
                example_distinct = distinct
            else:
                rendered = normalized.map(
                    lambda value: str(value).strip() if pd.notna(value) else pd.NA
                )
                example_distinct = rendered.groupby(keys, sort=False).nunique(dropna=True)
            candidates = example_distinct[example_distinct > 1].index
            for key in candidates[:max(1, max_examples_per_variable)]:
                unique_values = sorted(set(rendered.iloc[positions[key]].dropna()))
                record = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
                value = " | ".join(unique_values)
                examples.append({**record, "variable": col, "observed_values": value,
                                 "collapsed_value": value})

        rows.append(
            {
                "variable": col,
                "groups_with_repeated_rows": n_repeated,
                "affected_groups": affected,
                "complementary_groups": complementary,
                "conflict_groups": conflicts,
                "pct_conflict_among_affected": round(100 * conflicts / affected if affected else 0.0, 2),
                "pct_complementary_among_affected": round(100 * complementary / affected if affected else 0.0, 2),
            }
        )
    audit = pd.DataFrame(rows).sort_values(
        ["conflict_groups", "complementary_groups", "affected_groups"], ascending=False,
    )
    example_columns = [*group_cols, "variable", "observed_values", "collapsed_value"]
    return audit, pd.DataFrame(examples, columns=example_columns)



def main() -> None:
    config = _parse_args()
    with execution(__file__, mode="DEFAULT" if config.collapse else "AUDIT_ONLY") as summary:
        _run(config, summary)


def _run(config: CollapseConfig, summary: ExecutionSummary) -> None:
    logger = summary.logger

    print_script_overview(
        "09_interval_collapse_audit.py",
        "Audits repeated measurements by interval and optionally collapses to one row per patient-interval.",
    )

    print_step(1, "Load visits_long")
    visits = pd.read_parquet(ANALYTIC_DIR / "visits_long.parquet")

    print_step(2, "Resolve canonical columns and prepare grouping keys")
    subject_col, interval_col, visit_date_col = _resolve_columns(visits)
    visits[interval_col] = visits[interval_col].astype("string").fillna("(missing)").str.strip()
    visits[visit_date_col] = pd.to_datetime(visits[visit_date_col], errors="coerce")

    group_cols = [subject_col, interval_col]
    repeated_groups = visits.groupby(group_cols).size().rename("n_rows").reset_index()
    repeated_groups = repeated_groups[repeated_groups["n_rows"] > 1].copy()

    print_step(3, "Measure temporal window distribution inside patient-interval groups")
    window_stats = (
        visits.groupby(group_cols, as_index=False)
        .agg(
            n_rows_group=(subject_col, "size"),
            min_date=(visit_date_col, "min"),
            max_date=(visit_date_col, "max"),
        )
    )
    window_stats["window_days"] = (window_stats["max_date"] - window_stats["min_date"]).dt.days

    repeated_window = window_stats[window_stats["n_rows_group"] > 1].copy()
    repeated_window_summary = pd.DataFrame(
        [
            {
                "metric": "repeated_groups",
                "value": int(len(repeated_window)),
            },
            {
                "metric": "window_days_p50",
                "value": float(repeated_window["window_days"].median()) if not repeated_window.empty else 0.0,
            },
            {
                "metric": "window_days_p90",
                "value": float(repeated_window["window_days"].quantile(0.9)) if not repeated_window.empty else 0.0,
            },
            {
                "metric": "window_days_max",
                "value": float(repeated_window["window_days"].max()) if not repeated_window.empty else 0.0,
            },
        ]
    )

    print_step(4, "Audit complementarity vs conflicts per variable")
    excluded_cols = {subject_col, interval_col}
    analysis_excluded_cols = excluded_cols | ANALYSIS_EXCLUDED_VARS
    started = perf_counter()
    variable_audit, conflict_examples = _build_audits(visits, group_cols, analysis_excluded_cols)
    logger.info("Step 4 audit duration: %.3f s", perf_counter() - started)

    print_step(5, "Export reports")
    qc_dir = script_output_dir(QC_DIR, __file__)
    write_frame(repeated_groups, qc_dir / "interval_collapse_repeated_groups.csv")
    write_frame(window_stats, qc_dir / "interval_collapse_window_stats.csv")
    write_frame(repeated_window_summary, qc_dir / "interval_collapse_window_summary.csv")
    write_frame(variable_audit, qc_dir / "interval_collapse_variable_audit.csv")
    write_frame(conflict_examples, qc_dir / "interval_collapse_conflict_examples.csv")

    if config.collapse:
        print_step(6, "Collapse to one row per patient-interval and save")
        sort_cols = [subject_col, interval_col, visit_date_col]
        sort_cols = [c for c in sort_cols if c in visits.columns]
        sorted_visits = visits.sort_values(sort_cols)

        started = perf_counter()
        collapsed = _collapse_visits(sorted_visits, group_cols)
        logger.info("Step 6 interval aggregation duration: %.3f s", perf_counter() - started)
        started = perf_counter()
        collapsed, merged_suffix_pairs = _merge_ans_autonomic_columns(collapsed)
        collapsed, same_date_merge_report = _merge_same_date_intervals(
            collapsed,
            subject_col=subject_col,
            interval_col=interval_col,
            visit_date_col=visit_date_col,
        )
        logger.info("Step 6 harmonization and same-date merge duration: %.3f s", perf_counter() - started)
        write_frame(same_date_merge_report, qc_dir / "09_same_date_interval_merge_report.csv")
        save_parquet_and_csv(
            collapsed, ANALYTIC_DIR / "visits_long_collapsed_by_interval_codebook_not_clean", logger,
        )
        logger.info(
            "Saved collapsed visits to data_analytic/visits_long_collapsed_by_interval_codebook_not_clean.{parquet,csv}"
        )
        logger.info(
            "Merged ans/autonomic columns by shared suffix. merged_pairs=%d",
            merged_suffix_pairs,
        )
        logger.info(
            "Applied same-date interval merge. report_rows=%d",
            len(same_date_merge_report),
        )
    else:
        collapsed = None
        merged_suffix_pairs = 0
        same_date_merge_report = pd.DataFrame()

    metrics = {
        "rows_original": len(visits),
        "groups_subject_interval": visits.groupby(group_cols).ngroups,
        "groups_with_repeated_rows": len(repeated_groups),
        "collapse_requested": config.collapse,
        "ans_autonomic_merged_pairs": merged_suffix_pairs,
        "same_date_interval_merge_report_rows": len(same_date_merge_report),
    }
    summary.counts.update(
        patients=visits[subject_col].nunique(), visits=len(visits), variables=len(visits.columns),
    )
    print_kv("Interval collapse audit", metrics)
    print_step(7, "Build targeted EDA for visits and the collapsed dataset")
    started = perf_counter()
    sheets = {}
    sheets = merge_sheet_dicts(
        sheets,
        build_targeted_eda_sheets(visits, "09_visits_long_output", "09_visits_long_output", consolidated=True),
    )
    if collapsed is not None:
        sheets = merge_sheet_dicts(
            sheets,
            build_targeted_eda_sheets(
                collapsed,
                "09_collapsed_by_interval_output",
                "09_collapsed_by_interval_output",
                consolidated=True,
            ),
        )
    workbook = write_eda_sheets_xlsx(script_output_dir(TABLES_DIR, __file__) / "eda_summary.xlsx", sheets)
    logger.info("Saved EDA workbook: %s", workbook)
    logger.info("Step 7 EDA and workbook duration: %.3f s", perf_counter() - started)

    logger.info(
        "Saved reports: interval_collapse_{repeated_groups,window_stats,window_summary,variable_audit,conflict_examples}.csv"
    )


if __name__ == "__main__":
    main()
