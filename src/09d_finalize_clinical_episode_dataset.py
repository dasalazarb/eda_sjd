"""Finalize the authoritative clinical-episode table produced by step 09c.

This step resolves values *within* an existing episode.  It never creates or
reassigns episodes.  Every decision is recorded so that an analytical missing
value means "not safely adjudicated", rather than "silently discarded".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import (
    ANALYTIC_DIR,
    EPISODE_CONFLICT_PATH,
    INTERMEDIATE_DIR,
    QC_DIR,
    ExecutionSummary,
    OutputBatch,
    execution,
    script_output_dir,
    write_frame,
)

from _internal.s09d_clinical_episode_finalize.config import (
    DATE_COLUMNS as DATE_COLUMNS,
    ESSDAI_LOG_COLUMNS as ESSDAI_LOG_COLUMNS,
    ESSDAI_PREFIX as ESSDAI_PREFIX,
    ESSDAI_R_PREFIX as ESSDAI_R_PREFIX,
    ESSDAI_TOTAL as ESSDAI_TOTAL,
    ESSDAI_WEIGHTS as ESSDAI_WEIGHTS,
    FINAL_ANALYTIC_DROP_COLUMNS,
    IMMUTABLE,
    KEYS as KEYS,
    LOG_COLUMNS as LOG_COLUMNS,
    MISSING as MISSING,
    PROVENANCE_PIPE_COLUMNS as PROVENANCE_PIPE_COLUMNS,
    REVIEW_COLUMNS as REVIEW_COLUMNS,
)
from _internal.s09d_clinical_episode_finalize.conflict_resolution import (
    compatible_historical as compatible_historical,
    display as display,
    is_missing as is_missing,
    joined as joined,
    resolve_generic as resolve_generic,
    resolve_residual_pipes as resolve_residual_pipes,
    source_details as source_details,
    unique_nonmissing as unique_nonmissing,
    variable_group as variable_group,
)
from _internal.s09d_clinical_episode_finalize.essdai import (
    add_assessment_scores as add_assessment_scores,
    add_essdai_totals as add_essdai_totals,
    apply_essdai as apply_essdai,
    essdai_columns as essdai_columns,
    numeric as numeric,
    preferred_assessment as preferred_assessment,
    resolve_essdai_source as resolve_essdai_source,
    value_candidates as value_candidates,
)
from _internal.s09d_clinical_episode_finalize.finalization import (
    finalize,
    parquet_compatible,
    strip_processing_metadata,
)
from _internal.s09d_clinical_episode_finalize.inputs import (
    find_column as find_column,
    load_sources,
)
from _internal.s09d_clinical_episode_finalize.qc import (
    hard_qc,
    summary_tables,
    validate_analytical_pipes,
)


INPUT_PATH = (
    ANALYTIC_DIR
    / "visits_long_collapsed_by_clinical_episode_codebook_not_clean.parquet"
)
VISITS_PATH = ANALYTIC_DIR / "visits_long.parquet"
ROW_MAP_PATH = INTERMEDIATE_DIR / "clinical_episode_row_map.parquet"
MANIFEST_PATH = ANALYTIC_DIR / "clinical_episode_manifest.parquet"
CONFLICT_PATH = (
    EPISODE_CONFLICT_PATH
)
OUTPUT_BASE = (
    ANALYTIC_DIR / "visits_long_collapsed_by_clinical_episode_codebook_corrected"
)
QC_DIR = script_output_dir(QC_DIR, __file__)


def parse_args() -> argparse.Namespace:
    """Parse input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=INPUT_PATH)
    parser.add_argument("--visits-path", type=Path, default=VISITS_PATH)
    parser.add_argument("--row-map-path", type=Path, default=ROW_MAP_PATH)
    parser.add_argument("--manifest-path", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--conflict-path", type=Path, default=CONFLICT_PATH)
    parser.add_argument("--output-base", type=Path, default=OUTPUT_BASE)
    parser.add_argument("--qc-dir", type=Path, default=QC_DIR)
    return parser.parse_args()


def main() -> None:
    """Run episode finalization and write analytical and audit artifacts."""
    args = parse_args()
    with execution(__file__) as summary:
        _run(args, summary)


def _run(args: argparse.Namespace, summary: ExecutionSummary) -> None:
    logger = summary.logger
    for path in (
        args.input_path,
        args.visits_path,
        args.row_map_path,
        args.manifest_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    if not args.conflict_path.is_file():
        raise FileNotFoundError(
            f"Missing conflicts: {args.conflict_path}. Run 09c_clinical_episode_collapse.py."
        )
    before = pd.read_parquet(args.input_path)
    manifest = pd.read_parquet(args.manifest_path)
    conflicts = pd.read_csv(args.conflict_path)
    missing = set(IMMUTABLE).difference(before.columns)
    if missing:
        raise ValueError(f"09c input missing authoritative columns: {sorted(missing)}")
    if set(manifest["clinical_episode_id"].astype(str)) != set(
        before["clinical_episode_id"].astype(str)
    ):
        raise ValueError("09c input and manifest episode IDs differ")
    sources = load_sources(args.visits_path, args.row_map_path)
    after, log, review, essdai_log = finalize(before, sources, conflicts)
    hard = hard_qc(before, after)
    validate_analytical_pipes(after)
    qc, essdai_qc = summary_tables(before, after, conflicts, log, essdai_log, hard)
    removed_columns = sorted(FINAL_ANALYTIC_DROP_COLUMNS.intersection(after.columns))
    analytic_output = strip_processing_metadata(after)
    cleanup_qc = pd.DataFrame(
        {
            "metric": [
                "final_analytic_columns_removed",
                "final_analytic_n_columns_before_cleanup",
                "final_analytic_n_columns_after_cleanup",
            ],
            "value": [
                "|".join(removed_columns),
                len(after.columns),
                len(analytic_output.columns),
            ],
        }
    )
    qc = pd.concat([qc, cleanup_qc], ignore_index=True)
    with OutputBatch() as files:
        serialized = parquet_compatible(analytic_output)
        write_frame(serialized, args.output_base.with_suffix(".parquet"), "datasets", format="parquet", batch=files)
        write_frame(serialized, args.output_base.with_suffix(".csv"), "datasets", batch=files)
        write_frame(log, args.qc_dir / "09d_conflict_resolution_log.csv", batch=files)
        write_frame(essdai_log, args.qc_dir / "09d_essdai_resolution_log.csv", batch=files)
        write_frame(review, args.qc_dir / "09d_manual_review_queue.csv", batch=files)
        write_frame(
            log[log["resolution_status"].eq("unresolved")], args.qc_dir / "09d_unresolved_conflicts.csv",
        batch=files,)
        write_frame(qc, args.qc_dir / "09d_qc_summary.csv", batch=files)
        write_frame(essdai_qc, args.qc_dir / "09d_essdai_harmonization_summary.csv", batch=files)
        multiple = log[log["resolution_status"].eq("preserved_multiple_values")]
        if not multiple.empty:
            write_frame(multiple, args.qc_dir / "09d_multi_specimen_records.csv", batch=files)
        files.publish()

    summary.counts.update(
        episodes=len(after), patients=after["patient_id"].nunique(), variables=len(analytic_output.columns),
    )
    summary.results.update(resolved=int(log["resolution_status"].eq("resolved").sum()), unresolved=len(review))
    logger.info(
        "Finalized %d episodes for %d patients; resolved=%d unresolved=%d",
        len(after),
        after["patient_id"].nunique(),
        log["resolution_status"].eq("resolved").sum(),
        len(review),
    )


if __name__ == "__main__":
    main()
