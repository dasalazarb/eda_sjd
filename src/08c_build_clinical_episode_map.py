"""Reconstruct clinical episodes without fragmenting ordinary intervals by date.

The assignment order is deliberate: ordinary intervals are consolidated first,
15-D Optional records are adjudicated against Natural History, remaining Optional
records are clustered with complete-link compatibility, and those clusters are
then compared with (but never allowed to join) principal episodes. Source dates
and values remain immutable; representative dates are navigation aids only.

The default ``standard`` QC mode writes provenance only for exact
``(clinical_episode_id, variable)`` conflict keys and skips pair-level detail.
Use ``--qc-mode full`` for exhaustive provenance and enriched Optional pair QC,
and ``--write-core-csv`` only when wide compatibility CSVs are required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter

import pandas as pd

from common import (
    ANALYTIC_DIR,
    INTERMEDIATE_DIR,
    RAW_DIR,
    QC_DIR,
    ExecutionSummary,
    OutputBatch,
    execution,
    record_output,
    script_output_dir,
    write_frame,
    write_output,
)

from _internal.manual_episode_adjudications import apply_episode_adjudications
from _internal.s08c_clinical_episode_map.assignment import (
    EpisodeState as EpisodeState,
    RowSignature as RowSignature,
    assign_episodes,
    build_row_signatures as build_row_signatures,
    episodes_are_complementary as episodes_are_complementary,
    _nearest_signature_distance as _nearest_signature_distance,
    propagate_episode_assignments,
)
from _internal.s08c_clinical_episode_map.config import (
    COMPONENT_PATTERNS as COMPONENT_PATTERNS,
    DATE_DISCREPANCIES_FILENAME,
    DATE_TERMS as DATE_TERMS,
    LONG_SPANS_FILENAME,
    MANIFEST_FLAG_COLUMNS as MANIFEST_FLAG_COLUMNS,
    MERGE_AUDIT_FILENAME,
    MERGE_INCOMPATIBILITIES_FILENAME,
    MERGE_SUMMARY_FILENAME,
    MISSING_UPPER as MISSING_UPPER,
    NATURAL_HISTORY as NATURAL_HISTORY,
    NORMALIZED_PHASE_ORDER as NORMALIZED_PHASE_ORDER,
    OPTIONAL_ADJUDICATION_FILENAME,
    OPTIONAL_CLUSTERS_FILENAME,
    OPTIONAL_COMPATIBLE_DAYS as OPTIONAL_COMPATIBLE_DAYS,
    OPTIONAL_LONG_GAP_DAYS as OPTIONAL_LONG_GAP_DAYS,
    OPTIONAL_NEAR_DAYS as OPTIONAL_NEAR_DAYS,
    OPTIONAL_PAIRS_FILENAME,
    PERFORMANCE_FILENAME,
    PHASE_ORDER as PHASE_ORDER,
    PROVENANCE_FILENAME,
    TECHNICAL_COLUMNS as TECHNICAL_COLUMNS,
    UNRESOLVED_FILENAME,
    VALUE_CONFLICTS_FILENAME,
)
from _internal.s08c_clinical_episode_map.manifest import (
    build_manifest,
    build_source_value_provenance,
    collapse_episode_rows as collapse_episode_rows,
)
from _internal.s08c_clinical_episode_map.preparation import (
    add_presence_flags,
    build_atomic_activity_units,
    build_daily_activity_units as build_daily_activity_units,
    collapse_values as collapse_values,
    _data_columns,
    get_episode_priority as get_episode_priority,
    has_information as has_information,
    intervals_are_compatible as intervals_are_compatible,
    _is_optional,
    prepare_visits,
    resolve_column as resolve_column,
    resolve_preferred_value as resolve_preferred_value,
)
from _internal.s08c_clinical_episode_map.qc import (
    build_date_discrepancies,
    build_long_interval_spans,
    build_merge_summary,
    build_optional_pair_qc,
    build_value_conflicts,
    find_incompatible_variables as find_incompatible_variables,
    validate_final_assignments,
)


INPUT_PATH = ANALYTIC_DIR / "visits_long.parquet"
ROW_MAP_PATH = INTERMEDIATE_DIR / "clinical_episode_row_map.parquet"
MANIFEST_PATH = ANALYTIC_DIR / "clinical_episode_manifest.parquet"
QC_DIR = script_output_dir(QC_DIR, __file__)


def parse_args() -> argparse.Namespace:
    """Parse command-line paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, default=INPUT_PATH)
    parser.add_argument("--row-map-path", type=Path, default=ROW_MAP_PATH)
    parser.add_argument("--manifest-path", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--qc-dir", type=Path, default=QC_DIR)
    parser.add_argument(
        "--qc-mode",
        choices=("standard", "full"),
        default="standard",
        help="standard writes conflict-only provenance; full writes exhaustive provenance",
    )
    parser.add_argument(
        "--export-full-provenance-csv",
        action="store_true",
        help="also export the potentially very large exhaustive provenance CSV",
    )
    parser.add_argument(
        "--write-core-csv",
        action="store_true",
        help="also write wide CSV copies of the row map and manifest",
    )
    parser.add_argument("--profile", action="store_true", help="log stage metrics")
    return parser.parse_args()


def write_parquet_and_csv(frame: pd.DataFrame, parquet_path: Path) -> tuple[Path, Path]:
    """Write a dataframe to Parquet and CSV without runtime attrs."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True); csv_path = parquet_path.with_suffix(".csv"); serializable = frame.copy(deep=False); serializable.attrs = {}; serializable.to_parquet(parquet_path, index=False); serializable.to_csv(csv_path, index=False); return parquet_path, csv_path


def write_parquet(frame: pd.DataFrame, parquet_path: Path) -> Path:
    """Write a dataframe to Parquet without duplicating it as a wide CSV."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = frame.copy(deep=False)
    serializable.attrs = {}
    serializable.to_parquet(parquet_path, index=False)
    return parquet_path


def write_parquet_atomic(
    frame: pd.DataFrame, parquet_path: Path, category: str = "datasets",
    *, batch: OutputBatch | None = None,
) -> Path:
    """Validate row count and column order after serializing Parquet."""
    import pyarrow.parquet as pq

    serializable = frame.copy(deep=False)
    serializable.attrs = {}

    def write(temporary: Path) -> None:
        serializable.to_parquet(temporary, index=False)
        parquet_file = pq.ParquetFile(temporary)
        if parquet_file.metadata.num_rows != len(serializable):
            raise RuntimeError(
                f"Parquet row count differs after serialization: {parquet_path.name}"
            )
        if parquet_file.schema_arrow.names != list(serializable.columns):
            raise RuntimeError(
                f"Parquet schema columns differ after serialization: {parquet_path.name}"
            )

    return write_output(parquet_path, category, write, batch=batch)


def write_provenance_parquet(
    provenance: pd.DataFrame, provenance_path: Path, *, batch: OutputBatch | None = None,
) -> pd.DataFrame:
    """Write audit values as nullable text while retaining other column dtypes."""
    serializable = provenance.copy()
    for column in ("source_value", "selected_value"):
        if column in serializable:
            serializable[column] = serializable[column].astype("string")
    write_parquet_atomic(serializable, provenance_path, "QC", batch=batch)
    return serializable


def write_metrics_checkpoint(
    metrics: dict[str, object], path: Path, status: str, stage: str
) -> None:
    """Atomically publish non-clinical performance and run-state metadata."""
    payload = {**metrics, "status": status, "current_stage": stage}
    body = json.dumps(payload, indent=2, default=str) + "\n"
    write_output(path, "QC", lambda temporary: temporary.write_text(body, encoding="utf-8"))
    state = {"failed": "failed diagnostic", "complete": "published"}.get(status, "checkpoint")
    record_output(path, "QC", state)


def parquet_artifact_metadata(path: Path, rows: int) -> dict[str, object]:
    """Return non-clinical publication metadata for a core Parquet artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    stat = path.stat()
    return {
        "rows": rows,
        "sha256": digest.hexdigest(),
        "mtime_ns": stat.st_mtime_ns,
        "size_bytes": stat.st_size,
    }


def main() -> None:
    """Build frozen episode assignments and all source-preserving QC products."""
    args = parse_args()
    with execution(__file__) as summary, OutputBatch() as files:
        _run(args, summary, files)


def _run(args: argparse.Namespace, run_summary: ExecutionSummary, files: OutputBatch) -> None:
    logger = run_summary.logger
    total_started = perf_counter()
    metrics_path = args.qc_dir / PERFORMANCE_FILENAME
    metrics: dict[str, object] = {
        "qc_mode": args.qc_mode,
        "standard_provenance_seconds": 0.0,
        "full_provenance_seconds": 0.0,
    }

    def checkpoint(stage: str, status: str = "running") -> None:
        metrics["elapsed_seconds"] = perf_counter() - total_started
        write_metrics_checkpoint(metrics, metrics_path, status, stage)

    try:
        checkpoint("read_input")
        started = perf_counter()
        logger.info("[08c] INPUT START | path=%s", args.input_path)
        raw = pd.read_parquet(args.input_path)
        metrics["read_seconds"] = perf_counter() - started
        logger.info("[08c] INPUT DONE | rows=%d | seconds=%.2f", len(raw), metrics["read_seconds"])

        started = perf_counter()
        logger.info("[08c] ASSIGNMENT START | matching progress follows")
        source, provenance_columns = prepare_visits(raw)
        flagged = add_presence_flags(source)
        clinical_columns = _data_columns(flagged)
        units = build_atomic_activity_units(flagged, provenance_columns)
        metrics.update({
            "presence_masks_seconds": perf_counter() - started,
            "raw_rows": len(source),
            "n_rows": len(source),
            "n_columns": len(source.columns),
            "n_patients": source["patient_id"].nunique(),
            "n_optional": int(source["interval_normalized"].map(_is_optional).sum()),
            "clinical_columns": len(clinical_columns),
        })
        logger.info("[08c] PREPARATION DONE | rows=%d | clinical_columns=%d | seconds=%.2f",
                    len(source), len(clinical_columns), metrics["presence_masks_seconds"])
        checkpoint("preparation_complete")
        assigned_units = apply_episode_adjudications(
            units, assign_episodes,
            RAW_DIR / "manual_episode_adjudications.local.json", RAW_DIR,
            include_pair_records=args.qc_mode == "full",
        )
        logger.info("[08c] SIGNATURES | seconds=%.2f",
                    assigned_units.attrs["performance_metrics"]["metadata_signatures_seconds"])
        assigned = propagate_episode_assignments(flagged, assigned_units)
        unassigned, multiplied = validate_final_assignments(source, assigned)
        if args.qc_mode == "full":
            assigned.attrs["optional_pair_candidates"] = build_optional_pair_qc(
                assigned, assigned.attrs["optional_pair_candidates"]
            )
        metrics.update(assigned.attrs["performance_metrics"])
        metrics.update({"unassigned": unassigned, "multiplied": multiplied})
        logger.info(
            "[08c] ASSIGNMENT DONE | patients=%d | rows=%d | seconds=%.2f",
            source["patient_id"].nunique(), len(assigned),
            metrics["episode_assignment_seconds"],
        )
        checkpoint("assignment_complete")

        started = perf_counter()
        logger.info("[08c] MANIFEST START")
        manifest = build_manifest(assigned)
        metrics.update({"manifest_seconds": perf_counter() - started, "episodes": len(manifest)})
        logger.info("[08c] MANIFEST DONE | episodes=%d | seconds=%.2f", len(manifest), metrics["manifest_seconds"])
        checkpoint("manifest_complete")

        started = perf_counter()
        logger.info("[08c] CORE PARQUET PREPARATION START | QC remains pending")
        prepared_map = write_parquet_atomic(assigned, args.row_map_path, batch=files)
        prepared_manifest = write_parquet_atomic(manifest, args.manifest_path, batch=files)
        metrics["core_parquet_write_seconds"] = perf_counter() - started
        metrics["core_artifacts"] = {
            "row_map": parquet_artifact_metadata(prepared_map, len(assigned)),
            "manifest": parquet_artifact_metadata(prepared_manifest, len(manifest)),
        }
        metrics["row_map_csv_write_seconds"] = 0.0
        logger.info(
            "[08c] CORE PARQUET PREPARED | rowmap=%d | manifest=%d | rowmap_sha256=%s | manifest_sha256=%s | seconds=%.2f | QC=pending",
            len(assigned),
            len(manifest),
            metrics["core_artifacts"]["row_map"]["sha256"],
            metrics["core_artifacts"]["manifest"]["sha256"],
            metrics["core_parquet_write_seconds"],
        )
        checkpoint("core_parquet_prepared_qc_pending")

        started = perf_counter()
        logger.info("[08c] CONFLICT DETECTION START")
        conflicts = build_value_conflicts(assigned)
        metrics.update({
            "conflict_detection_seconds": perf_counter() - started,
            "conflict_details_seconds": 0.0,
            "conflicting_variables": conflicts["variable"].nunique(),
            "conflict_keys": len(conflicts),
        })
        logger.info("[08c] CONFLICT DETECTION DONE | keys=%d | variables=%d | seconds=%.2f", len(conflicts), metrics["conflicting_variables"], metrics["conflict_detection_seconds"])
        checkpoint("conflict_detection_complete")

        started = perf_counter()
        logger.info("[08c] TEMPORAL QC START")
        dates = build_date_discrepancies(assigned, manifest)
        long_spans = build_long_interval_spans(assigned, manifest)
        metrics.update({"date_qc_seconds": perf_counter() - started, "long_spans": len(long_spans)})
        logger.info("[08c] TEMPORAL QC DONE | discrepancies=%d | long_spans=%d | seconds=%.2f", len(dates), len(long_spans), metrics["date_qc_seconds"])
        checkpoint("temporal_qc_complete")

        started = perf_counter()
        logger.info("[08c] PROVENANCE START | qc_mode=%s | conflict_keys=%d", args.qc_mode, len(conflicts))
        provenance = (
            build_source_value_provenance(assigned)
            if args.qc_mode == "full"
            else build_source_value_provenance(assigned, conflict_keys=conflicts)
        )
        provenance_metric = "full_provenance_seconds" if args.qc_mode == "full" else "standard_provenance_seconds"
        metrics.update({provenance_metric: perf_counter() - started, "informative_cells": len(provenance), "provenance_rows": len(provenance)})
        logger.info("[08c] PROVENANCE DONE | informative_cells=%d | seconds=%.2f", len(provenance), metrics[provenance_metric])
        checkpoint("provenance_built")

        audit = assigned.attrs["merge_decision_audit"]
        summary = build_merge_summary(assigned, manifest, audit)
        if args.write_core_csv:
            started = perf_counter()
            write_frame(assigned, args.row_map_path.with_suffix(".csv"), "datasets", batch=files)
            write_frame(manifest, args.manifest_path.with_suffix(".csv"), "datasets", batch=files)
            metrics["row_map_csv_write_seconds"] = perf_counter() - started

        outputs = {
            MERGE_AUDIT_FILENAME: audit,
            VALUE_CONFLICTS_FILENAME: conflicts,
            MERGE_INCOMPATIBILITIES_FILENAME: assigned.attrs["merge_incompatibilities"],
            MERGE_SUMMARY_FILENAME: summary,
            LONG_SPANS_FILENAME: long_spans,
            OPTIONAL_PAIRS_FILENAME: assigned.attrs["optional_pair_candidates"],
            OPTIONAL_CLUSTERS_FILENAME: assigned.attrs["optional_clusters"],
            OPTIONAL_ADJUDICATION_FILENAME: assigned.attrs["optional_adjudication"],
            UNRESOLVED_FILENAME: assigned.attrs["unresolved_assignments"],
            DATE_DISCREPANCIES_FILENAME: dates,
        }
        started = perf_counter()
        logger.info("[08c] QC CSV START")
        for filename, frame in outputs.items():
            write_frame(frame, args.qc_dir / filename, batch=files)
        metrics["qc_write_seconds"] = perf_counter() - started
        logger.info("[08c] QC CSV DONE | files=%d | seconds=%.2f", len(outputs), metrics["qc_write_seconds"])
        checkpoint("qc_csv_complete")

        provenance_path = args.qc_dir / PROVENANCE_FILENAME
        started = perf_counter()
        logger.info("[08c] PROVENANCE PARQUET START | value_dtype=string")
        provenance = write_provenance_parquet(provenance, provenance_path, batch=files)
        metrics["provenance_parquet_write_seconds"] = perf_counter() - started
        logger.info("[08c] PROVENANCE PARQUET DONE | rows=%d | value_dtype=string | seconds=%.2f", len(provenance), metrics["provenance_parquet_write_seconds"])
        if args.export_full_provenance_csv:
            started = perf_counter()
            write_frame(provenance, provenance_path.with_suffix(".csv"), batch=files)
            metrics["provenance_csv_write_seconds"] = perf_counter() - started

        produced_paths = [args.row_map_path, args.manifest_path, provenance_path]
        produced_paths.extend(args.qc_dir / filename for filename in outputs)
        if args.write_core_csv:
            produced_paths.extend((args.row_map_path.with_suffix(".csv"), args.manifest_path.with_suffix(".csv")))
        if args.export_full_provenance_csv:
            produced_paths.append(provenance_path.with_suffix(".csv"))
        files.publish()
        run_summary.counts.update(
            patients=source["patient_id"].nunique(), visits=len(assigned),
            episodes=len(manifest), variables=len(clinical_columns),
        )
        run_summary.results.update(conflict_keys=len(conflicts), provenance_rows=len(provenance))
        metrics["output_sizes_mb"] = {
            path.name: round(path.stat().st_size / 1_048_576, 3)
            for path in produced_paths if path.exists()
        }
        metrics["files_produced"] = sorted(metrics["output_sizes_mb"])
        metrics["total_wall_time_seconds"] = perf_counter() - total_started
        metrics["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3)
        checkpoint("complete", status="complete")
        if args.profile:
            logger.info("Performance metrics: %s", json.dumps(metrics, default=str))
        logger.info("[08c] COMPLETE | raw_rows=%d | episodes=%d | conflicts=%d | seconds=%.2f", len(assigned), len(manifest), len(conflicts), metrics["total_wall_time_seconds"])
    except Exception as error:
        metrics["error_type"] = type(error).__name__
        metrics["total_wall_time_seconds"] = perf_counter() - total_started
        try:
            checkpoint("failed", status="failed")
        except OSError:
            logger.error("[08c] Could not write FAILED checkpoint")
        raise


if __name__ == "__main__":
    main()
