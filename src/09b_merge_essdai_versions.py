from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd

from common import (
    ANALYTIC_DIR,
    QC_DIR,
    TABLES_DIR,
    execution,
    ExecutionSummary,
    OutputBatch,
    print_kv,
    print_script_overview,
    print_step,
    script_output_dir,
    write_frame,
)

ESSDAI_PREFIX_LEGACY = "essdai-_r__"
ESSDAI_PREFIX_CANONICAL = "essdai__"
KEY_PATIENT = "ids__patient_record_number"
KEY_INTERVAL = "ids__interval_name"
KEY_VISIT_DATE = "ids__visit_date"
SJD_CLASS_COL = "visit_summary_form__sjogrens_class"
SJD_TARGET_CLASSES = {"1", "2", "4"}
SJD_COHORT_COL = "sjogrens_class_patient_cohort"
SJD_CLASS_VALUES_COL = "sjogrens_class_patient_values"
SJD_TARGET_COHORT_LABEL = "ever_1_2_4"
SJD_NEVER_TARGET_COHORT_LABEL = "never_1_2_4"
NH_INTERVAL = "Natural History Protocol 478 Interval"
OPT15D_PREFIX = "15D Optional Evaluation"
OPT15D_PATTERN = re.compile(rf"^{re.escape(OPT15D_PREFIX)}(?:\s*\{{?\d+\}}?)?$", re.IGNORECASE)
NATURAL_PATTERN = re.compile(r"^natural(?:\s+history.*)?$", re.IGNORECASE)
EMPTY_LIKE_LITERALS = {"", "nan", "none", "null", "na", "n/a"}


ESSDAI_DOMAIN_WEIGHTS = {
    "essdai__constitutional": 3,
    "essdai__hema_lphdenopthy": 4,
    "essdai__gland_swell": 2,
    "essdai__articular_domain": 2,
    "essdai__cutaneous": 3,
    "essdai__pulmonary": 5,
    "essdai__renal": 5,
    "essdai__muscular_domain": 6,
    "essdai__neuro_peripheral": 5,
    "essdai__cns": 5,
    "essdai__hematologic": 2,
    "essdai__biological_domain": 1,
}
ESSDAI_TOTAL_SCORE_COL = "essdai__essdai_total_score"

ADDITIONAL_MERGE_PAIRS = [
    ("sjogren's_syndrome_history__arthritis", "systems_review_for_physician__arthritis"),
    ("systems_review_for_physician__musculo_tndnts", "physical_examination-initial_evaluation__musculo_tndnts"),
    ("systems_review_for_physician__mouth_drynss", "physical_examination-initial_evaluation__mouth_drynss"),
]


@dataclass(frozen=True)
class MergeConfig:
    input_path: Path
    output_base: Path


def _parse_args() -> MergeConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Merge ESSDAI columns by shared suffix from legacy prefix "
            "'essdai-_r__' into canonical prefix 'essdai__', merge selected "
            "non-ESSDAI aliases, and report/drop fully empty columns."
        )
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=ANALYTIC_DIR / "visits_long_collapsed_by_interval_codebook_not_clean.parquet",
        help="Path to input table (.parquet/.csv/.xlsx).",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=ANALYTIC_DIR / "visits_long_collapsed_by_interval_codebook_corrected",
        help="Output base path (without extension). Script writes both .parquet and .csv.",
    )
    args = parser.parse_args()
    return MergeConfig(input_path=args.input_path, output_base=args.output_base)


def _load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported input format: {path}")


def _tokenize_cell(value: object) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value).strip()
    if text.casefold() in EMPTY_LIKE_LITERALS:
        return []
    parts = [part.strip() for part in text.split("|")]
    return [part for part in parts if part and part.casefold() not in EMPTY_LIKE_LITERALS]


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


def _count_non_empty(series: pd.Series) -> int:
    return int(series.map(lambda value: len(_tokenize_cell(value)) > 0).sum())


def _merge_column_group(df: pd.DataFrame, source_cols: list[str], target_col: str) -> pd.DataFrame:
    out = df.copy()
    out[target_col] = out[source_cols].apply(lambda row: _merge_cell_values(row.tolist()), axis=1)
    drop_cols = [col for col in source_cols if col != target_col]
    if drop_cols:
        out = out.drop(columns=drop_cols)
    return out


def _select_essdai_value(legacy_value: object, canonical_value: object) -> object:
    """Choose the ESSDAI-R value only when it conflicts with ESSDAI.

    Empty values fall back to the non-empty version. When both versions contain
    the same values, the canonical ESSDAI representation is retained. This
    prevents values from the two versions being concatenated with ``" | "``.
    """
    legacy_tokens = _tokenize_cell(legacy_value)
    canonical_tokens = _tokenize_cell(canonical_value)

    if not legacy_tokens:
        return canonical_value
    if not canonical_tokens:
        return legacy_value

    legacy_normalized = {token.casefold() for token in legacy_tokens}
    canonical_normalized = {token.casefold() for token in canonical_tokens}
    if legacy_normalized != canonical_normalized:
        return legacy_value
    return canonical_value


def _merge_essdai_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Merge matched ESSDAI columns, preferring ESSDAI-R for conflicts."""
    out = df.copy()
    colnames = [str(c) for c in out.columns]
    legacy_map = _prefix_map(colnames, ESSDAI_PREFIX_LEGACY)
    canonical_map = _prefix_map(colnames, ESSDAI_PREFIX_CANONICAL)
    shared_suffixes = sorted(set(legacy_map).intersection(canonical_map))

    for suffix in shared_suffixes:
        merged_col = f"{ESSDAI_PREFIX_CANONICAL}{suffix}"
        legacy_value = out[legacy_map[suffix]].apply(
            lambda row: _merge_cell_values(row.tolist()), axis=1
        )
        canonical_value = out[canonical_map[suffix]].apply(
            lambda row: _merge_cell_values(row.tolist()), axis=1
        )
        selected_values = [
            _select_essdai_value(legacy, canonical)
            for legacy, canonical in zip(legacy_value, canonical_value)
        ]
        out[merged_col] = pd.Series(selected_values, index=out.index)
        out = out.drop(columns=legacy_map[suffix])

    return out, len(shared_suffixes)




def _to_essdai_level(value: object) -> float | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.casefold() in EMPTY_LIKE_LITERALS:
        return None
    token = text.split("|")[0].strip()
    if not token or token.casefold() in EMPTY_LIKE_LITERALS:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _compute_essdai_total_score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    available_domains = [column for column in ESSDAI_DOMAIN_WEIGHTS if column in out.columns]
    if not available_domains:
        return out

    def _row_total(row: pd.Series) -> object:
        saw_any_domain_value = False
        total_score = 0.0
        for domain in available_domains:
            level = _to_essdai_level(row[domain])
            if level is None:
                level = 0.0
            else:
                saw_any_domain_value = True
            total_score += ESSDAI_DOMAIN_WEIGHTS[domain] * level
        if not saw_any_domain_value:
            return pd.NA
        if float(total_score).is_integer():
            return int(total_score)
        return total_score

    out[ESSDAI_TOTAL_SCORE_COL] = out.apply(_row_total, axis=1)
    return out

def _merge_additional_pairs(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    out = df.copy()
    merged_pairs = 0
    skipped_pairs = 0

    for left_col, right_col in ADDITIONAL_MERGE_PAIRS:
        if left_col not in out.columns or right_col not in out.columns:
            skipped_pairs += 1
            continue

        left_non_empty = _count_non_empty(out[left_col])
        right_non_empty = _count_non_empty(out[right_col])
        target_col = left_col if left_non_empty >= right_non_empty else right_col
        out = _merge_column_group(out, [left_col, right_col], target_col)
        merged_pairs += 1

    return out, merged_pairs, skipped_pairs


def _drop_fully_empty_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    empty_columns = [col for col in df.columns if _count_non_empty(df[col]) == 0]
    if not empty_columns:
        return df.copy(), []
    out = df.drop(columns=empty_columns)
    return out, empty_columns


def _normalize_string(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _normalize_class_token(token: str) -> str | None:
    """Normalize a Sjögren's classification token to an integer-like string."""
    normalized = token.strip()
    if not normalized or normalized.casefold() in EMPTY_LIKE_LITERALS:
        return None

    numeric = pd.to_numeric(normalized, errors="coerce")
    if pd.notna(numeric) and float(numeric).is_integer():
        return str(int(numeric))
    return normalized


def _extract_sjogrens_class_tokens(value: object) -> list[str]:
    """Return normalized Sjögren's classification tokens from a cell value."""
    tokens: list[str] = []
    for token in _tokenize_cell(value):
        normalized = _normalize_class_token(token)
        if normalized is not None:
            tokens.append(normalized)
    return tokens


def _add_sjogrens_class_patient_cohort(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add patient-level Sjögren's class cohort labels to every visit row.

    Patients are assigned to ``ever_1_2_4`` if any available longitudinal row
    has class 1, 2, or 4. Patients with observed class values but never 1, 2,
    or 4 are assigned to ``never_1_2_4`` so downstream analyses can compare
    them against the primary SjD cohort without dropping their visit history.
    """
    if KEY_PATIENT not in df.columns or SJD_CLASS_COL not in df.columns:
        return df.copy(), pd.DataFrame(
            columns=[KEY_PATIENT, SJD_CLASS_VALUES_COL, SJD_COHORT_COL]
        )

    out = df.copy()
    out[KEY_PATIENT] = out[KEY_PATIENT].map(_normalize_string)
    patient_rows: list[dict[str, object]] = []

    grouped = out.groupby(KEY_PATIENT, dropna=False, sort=False)[SJD_CLASS_COL]
    for patient_id, values in grouped:
        patient_text = _normalize_string(patient_id)
        if not patient_text:
            continue

        class_values: list[str] = []
        seen: set[str] = set()
        for value in values:
            for token in _extract_sjogrens_class_tokens(value):
                if token in seen:
                    continue
                seen.add(token)
                class_values.append(token)

        has_target_class = bool(set(class_values) & SJD_TARGET_CLASSES)
        if has_target_class:
            cohort_label = SJD_TARGET_COHORT_LABEL
        elif class_values:
            cohort_label = SJD_NEVER_TARGET_COHORT_LABEL
        else:
            cohort_label = pd.NA

        patient_rows.append(
            {
                KEY_PATIENT: patient_text,
                SJD_CLASS_VALUES_COL: "|".join(class_values) if class_values else pd.NA,
                SJD_COHORT_COL: cohort_label,
            }
        )

    patient_cohorts = pd.DataFrame(
        patient_rows, columns=[KEY_PATIENT, SJD_CLASS_VALUES_COL, SJD_COHORT_COL]
    )
    if patient_cohorts.empty:
        out[SJD_CLASS_VALUES_COL] = pd.NA
        out[SJD_COHORT_COL] = pd.NA
        return out, patient_cohorts

    out = out.merge(patient_cohorts, on=KEY_PATIENT, how="left")
    return out, patient_cohorts


def _patients_to_exclude(df: pd.DataFrame) -> set[str]:
    if KEY_PATIENT not in df.columns or KEY_INTERVAL not in df.columns:
        return set()

    base = pd.DataFrame(
        {
            KEY_PATIENT: df[KEY_PATIENT].map(_normalize_string),
            KEY_INTERVAL: df[KEY_INTERVAL].map(_normalize_string),
        }
    )
    base = base[base[KEY_PATIENT] != ""].copy()
    if base.empty:
        return set()

    grouped = base.groupby(KEY_PATIENT, dropna=False)[KEY_INTERVAL]

    def _is_natural_or_15d_optional(interval: str) -> bool:
        normalized_interval = " ".join(interval.split())
        if not normalized_interval:
            return False
        if normalized_interval.casefold() == NH_INTERVAL.casefold():
            return True
        if NATURAL_PATTERN.match(normalized_interval):
            return True
        return bool(OPT15D_PATTERN.match(normalized_interval))

    def _exclude_patient(intervals: pd.Series) -> bool:
        unique_non_empty = {interval for interval in intervals if interval}
        if not unique_non_empty:
            return False
        return all(_is_natural_or_15d_optional(interval) for interval in unique_non_empty)

    exclude_mask = grouped.apply(_exclude_patient)
    return set(exclude_mask[exclude_mask].index.tolist())


def _filter_patients(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if KEY_PATIENT not in df.columns or KEY_INTERVAL not in df.columns:
        return df.copy(), 0

    out = df.copy()
    out[KEY_PATIENT] = out[KEY_PATIENT].map(_normalize_string)
    excluded_patients_set = _patients_to_exclude(out)
    filtered = out[~out[KEY_PATIENT].isin(excluded_patients_set)].copy()
    excluded_patients = len(excluded_patients_set)
    return filtered, int(excluded_patients)


def _is_15d_optional(interval: object) -> bool:
    normalized_interval = " ".join(_normalize_string(interval).split())
    if not normalized_interval:
        return False
    return bool(OPT15D_PATTERN.match(normalized_interval))


def _is_natural_interval(interval: object) -> bool:
    normalized_interval = " ".join(_normalize_string(interval).split())
    if not normalized_interval:
        return False
    if normalized_interval.casefold() == NH_INTERVAL.casefold():
        return True
    return bool(NATURAL_PATTERN.match(normalized_interval))


def _merge_cell_values_pipe(values: list[object]) -> tuple[object, list[str], bool]:
    merged: list[str] = []
    seen: set[str] = set()
    first_non_empty_raw: object = pd.NA
    saw_pipe_in_source = False

    for value in values:
        raw_text = _normalize_string(value)
        if raw_text and raw_text != "nan" and pd.isna(first_non_empty_raw):
            first_non_empty_raw = value
        if isinstance(value, str) and "|" in value:
            saw_pipe_in_source = True
        for token in _tokenize_cell(value):
            key = token.casefold()
            if key in seen:
                continue
            seen.add(key)
            merged.append(token)

    if not merged:
        return pd.NA, [], False
    if len(merged) == 1:
        if not pd.isna(first_non_empty_raw) and not saw_pipe_in_source:
            return first_non_empty_raw, merged, False
        return merged[0], merged, False
    return "|".join(merged), merged, True


def _collapse_15d_optional_same_year(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, pd.DataFrame]:
    required = {KEY_PATIENT, KEY_INTERVAL, KEY_VISIT_DATE}
    if any(column not in df.columns for column in required):
        return df.copy(), 0, 0, pd.DataFrame(columns=[KEY_PATIENT, "visit_year", "variable", "values_found"])

    work = df.copy()
    parsed_dates = pd.to_datetime(work[KEY_VISIT_DATE], errors="coerce")
    optional_mask = work[KEY_INTERVAL].map(_is_15d_optional)
    natural_mask = work[KEY_INTERVAL].map(_is_natural_interval)
    year_mask = parsed_dates.notna()
    target_mask = (optional_mask | natural_mask) & year_mask

    if not target_mask.any():
        return work, 0, 0, pd.DataFrame(columns=[KEY_PATIENT, "visit_year", "variable", "values_found"])

    targets = work.loc[target_mask].copy()
    targets["_visit_year"] = parsed_dates.loc[target_mask].dt.year.astype("Int64")
    grouped = targets.groupby([KEY_PATIENT, "_visit_year"], dropna=False, sort=False)

    collapsed_groups = 0
    collapsed_rows = 0
    collapsed_records: list[dict[str, object]] = []
    collapsed_source_indices: list[int] = []
    overlap_report_rows: list[dict[str, object]] = []
    columns_with_conflicts: set[str] = set()

    for _, group in grouped:
        if len(group) <= 1:
            continue
        natural_rows = group[KEY_INTERVAL].map(_is_natural_interval)
        optional_rows = group[KEY_INTERVAL].map(_is_15d_optional)
        natural_count = int(natural_rows.sum())
        optional_count = int(optional_rows.sum())

        collapse_interval_name: str | None = None
        # Case 1: Natural History + one or more 15D Optional in same patient-year.
        if natural_count >= 1 and optional_count >= 1:
            collapse_interval_name = NH_INTERVAL
        # Case 2: Two or more 15D Optional rows in a year with no Natural History.
        elif natural_count == 0 and optional_count >= 2:
            collapse_interval_name = f"{OPT15D_PREFIX} 1"

        if collapse_interval_name is None:
            continue

        collapsed_groups += 1
        collapsed_rows += int(len(group) - 1)
        collapsed_source_indices.extend(group.index.tolist())
        patient_id = _normalize_string(group[KEY_PATIENT].iloc[0])
        visit_year = int(group["_visit_year"].iloc[0]) if pd.notna(group["_visit_year"].iloc[0]) else pd.NA
        merged_row: dict[str, object] = {}
        for column in df.columns:
            if column == KEY_INTERVAL:
                merged_row[column] = collapse_interval_name
                continue
            merged_value, merged_tokens, had_conflict = _merge_cell_values_pipe(group[column].tolist())
            merged_row[column] = merged_value
            if had_conflict:
                columns_with_conflicts.add(column)
                overlap_report_rows.append(
                    {
                        KEY_PATIENT: patient_id,
                        "visit_year": visit_year,
                        "variable": column,
                        "values_found": "|".join(merged_tokens),
                    }
                )
        collapsed_records.append(merged_row)

    if not collapsed_records:
        return work, 0, 0, pd.DataFrame(columns=[KEY_PATIENT, "visit_year", "variable", "values_found"])

    surviving = work.drop(index=collapsed_source_indices).copy()
    collapsed_df = pd.DataFrame(collapsed_records, columns=df.columns)
    out = pd.concat([surviving, collapsed_df], ignore_index=True)
    for column in columns_with_conflicts:
        out[column] = out[column].map(lambda value: pd.NA if pd.isna(value) else str(value))
    overlap_report = pd.DataFrame(overlap_report_rows)
    if not overlap_report.empty:
        overlap_report = overlap_report.drop_duplicates().sort_values(
            by=[KEY_PATIENT, "visit_year", "variable"], na_position="last"
        )
    return out, collapsed_groups, collapsed_rows, overlap_report


def _renumber_remaining_15d_optional(df: pd.DataFrame) -> pd.DataFrame:
    if KEY_PATIENT not in df.columns or KEY_INTERVAL not in df.columns:
        return df.copy()

    out = df.copy()
    work = out.reset_index().rename(columns={"index": "_orig_index"})
    work["_patient_norm"] = work[KEY_PATIENT].map(_normalize_string)
    work["_visit_ts"] = pd.to_datetime(work[KEY_VISIT_DATE], errors="coerce") if KEY_VISIT_DATE in work.columns else pd.NaT
    optional_mask = work[KEY_INTERVAL].map(_is_15d_optional)
    optional_rows = work.loc[optional_mask].copy()
    if optional_rows.empty:
        return out

    optional_rows = optional_rows.sort_values(
        by=["_patient_norm", "_visit_ts", "_orig_index"], na_position="last", kind="stable"
    )
    optional_rows["_seq"] = optional_rows.groupby("_patient_norm", dropna=False).cumcount() + 1
    rename_map = {
        int(row["_orig_index"]): f"{OPT15D_PREFIX} {int(row['_seq'])}" for _, row in optional_rows.iterrows()
    }
    work[KEY_INTERVAL] = work.apply(
        lambda row: rename_map.get(int(row["_orig_index"]), row[KEY_INTERVAL]),
        axis=1,
    )
    return work.drop(columns=["_orig_index", "_patient_norm", "_visit_ts"]).reindex(columns=out.columns)


def run(config: MergeConfig) -> None:
    with execution(__file__) as summary:
        _run(config, summary)


def _run(config: MergeConfig, summary: ExecutionSummary) -> None:
    logger = summary.logger
    print_script_overview(
        "09b_merge_essdai_versions.py",
        "Merge ESSDAI legacy/canonical columns by suffix and export both parquet+csv.",
    )

    print_step(1, "Load input")
    df = _load_table(config.input_path)

    print_step(2, "Filter patients by interval requirements")
    filtered, excluded_patients = _filter_patients(df)

    print_step(3, "Collapse 15D Optional Evaluation visits in same year by patient")
    (
        filtered,
        collapsed_optional_groups,
        collapsed_optional_rows,
        collapsed_optional_overlap_report,
    ) = _collapse_15d_optional_same_year(filtered)
    filtered = _renumber_remaining_15d_optional(filtered)

    print_step(4, "Merge ESSDAI legacy/canonical columns")
    merged, merged_pairs = _merge_essdai_columns(filtered)

    print_step(5, "Merge additional requested column pairs")
    merged, additional_pairs_merged, additional_pairs_skipped = _merge_additional_pairs(merged)

    print_step(6, "Compute ESSDAI weighted total score")
    merged = _compute_essdai_total_score(merged)

    print_step(7, "Add patient-level Sjögren's classification cohort labels")
    merged, sjogrens_class_patient_cohorts = _add_sjogrens_class_patient_cohort(merged)

    print_step(8, "Drop fully empty columns and write report")
    merged, dropped_empty_columns = _drop_fully_empty_columns(merged)
    qc_dir = script_output_dir(QC_DIR, __file__)
    tables_dir = script_output_dir(TABLES_DIR, __file__)
    stem = config.output_base.name
    empty_cols_report_path = qc_dir / f"{stem}_dropped_empty_columns.csv"
    optional_overlap_report_path = qc_dir / f"{stem}_collapsed_15d_optional_value_overlap_report.xlsx"
    sjogrens_class_cohort_report_path = tables_dir / f"{stem}_sjogrens_class_patient_cohorts.csv"

    print_step(9, "Save outputs")
    parquet_path = config.output_base.with_suffix(".parquet")
    csv_path = config.output_base.with_suffix(".csv")
    with OutputBatch() as files:
        write_frame(pd.DataFrame({"column_name": dropped_empty_columns}), empty_cols_report_path, batch=files)
        write_frame(collapsed_optional_overlap_report, optional_overlap_report_path, format="xlsx", batch=files)
        write_frame(sjogrens_class_patient_cohorts, sjogrens_class_cohort_report_path, "tables", batch=files)
        write_frame(merged, parquet_path, "datasets", format="parquet", batch=files)
        write_frame(merged, csv_path, "datasets", batch=files)
        files.publish()

    summary.counts.update(patients=len(sjogrens_class_patient_cohorts), records=len(merged), variables=len(merged.columns))
    logger.info("Saved merged dataset parquet: %s", parquet_path)
    logger.info("Saved merged dataset csv: %s", csv_path)
    logger.info("Saved empty-column drop report csv: %s", empty_cols_report_path)
    logger.info("Saved 15D Optional overlap report xlsx: %s", optional_overlap_report_path)
    logger.info(
        "Saved Sjögren's class patient cohort report csv: %s",
        sjogrens_class_cohort_report_path,
    )
    print_kv(
        "merge_summary",
        {
            "rows": len(merged),
            "columns": len(merged.columns),
            "excluded_patients_not_meeting_interval_requirements": excluded_patients,
            "collapsed_optional_15d_patient_year_groups": collapsed_optional_groups,
            "collapsed_optional_15d_reduced_rows": collapsed_optional_rows,
            "merged_suffix_pairs": merged_pairs,
            "additional_pairs_merged": additional_pairs_merged,
            "additional_pairs_skipped_missing_columns": additional_pairs_skipped,
            "dropped_fully_empty_columns": len(dropped_empty_columns),
            "collapsed_optional_15d_overlap_report_rows": len(collapsed_optional_overlap_report),
            "sjogrens_class_ever_1_2_4_patients": (
                int(
                    (
                        sjogrens_class_patient_cohorts[SJD_COHORT_COL]
                        == SJD_TARGET_COHORT_LABEL
                    ).sum()
                )
                if not sjogrens_class_patient_cohorts.empty
                else 0
            ),
            "sjogrens_class_never_1_2_4_patients": (
                int(
                    (
                        sjogrens_class_patient_cohorts[SJD_COHORT_COL]
                        == SJD_NEVER_TARGET_COHORT_LABEL
                    ).sum()
                )
                if not sjogrens_class_patient_cohorts.empty
                else 0
            ),
            "parquet_path": str(parquet_path),
            "csv_path": str(csv_path),
            "empty_columns_report_path": str(empty_cols_report_path),
            "optional_overlap_report_path": str(optional_overlap_report_path),
            "sjogrens_class_cohort_report_path": str(sjogrens_class_cohort_report_path),
        },
    )


if __name__ == "__main__":
    run(_parse_args())
