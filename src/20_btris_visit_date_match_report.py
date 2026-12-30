"""Build the preserved longitudinal BTRIS laboratory record table.

Clinical episodes and the clinical baseline are authoritative inputs.  Laboratory
dates are used only to annotate records with temporal distances and an optional
episode association; they never create or redefine clinical visits.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import pandas as pd

from common import (
    ANALYTIC_DIR,
    INTERMEDIATE_DIR,
    QC_DIR,
    ExecutionSummary,
    OutputBatch,
    execution,
    script_output_dir,
    write_frame,
)

from _internal.s20_btris_visit_date_match.config import (
    ANCHOR_MATCH_DAYS as ANCHOR_MATCH_DAYS,
    COLUMN_ALIASES as COLUMN_ALIASES,
    CORE_ANALYTES as CORE_ANALYTES,
    EXPECTED_PAIR_COUNT as EXPECTED_PAIR_COUNT,
    FIELD_RESOLUTION_TARGETS as FIELD_RESOLUTION_TARGETS,
    INTERPRETATION_EVIDENCE_ANALYTES as INTERPRETATION_EVIDENCE_ANALYTES,
    OPTIONAL_LAB_MATCH_DAYS as OPTIONAL_LAB_MATCH_DAYS,
    OUTPUT_COLUMNS,
    PRESERVED_METADATA,
    QUALITATIVE_QC_ANALYTES as QUALITATIVE_QC_ANALYTES,
    UNMAPPED_AUDIT_PRIORITIES as UNMAPPED_AUDIT_PRIORITIES,
)
from _internal.s20_btris_visit_date_match.deduplication import (
    IDENTITY_COLUMN,
    deduplicate_protocol_records,
    read_identity,
)
from _internal.s20_btris_visit_date_match.matching import (
    attach_clinical_context,
    recover_optional_episode_labs,
)
from _internal.s20_btris_visit_date_match.normalization import (
    LAB_DATE_TYPES as LAB_DATE_TYPES,
    ParsedNumericResult as ParsedNumericResult,
    ParsedReferenceRange as ParsedReferenceRange,
    classify_reference_range as classify_reference_range,
    normalize_lab_records,
    normalize_normal_range as normalize_normal_range,
    _normalize_patient_id,
    normalize_qualitative_token as normalize_qualitative_token,
    parse_numeric_result as parse_numeric_result,
    parse_reference_range as parse_reference_range,
    _resolve,
    resolve_lab_dates as resolve_lab_dates,
)
from _internal.s20_btris_visit_date_match.qc import (
    build_baseline_context_qc,
    build_field_resolution_qc,
    build_lab_date_resolution_qc,
    build_source_schema_qc,
)
from _internal.s20_btris_visit_date_match.qc_interpretation import (
    build_core_interpretation_evidence_qc,
    build_core_normal_range_token_qc,
    build_core_qualitative_token_qc,
    build_core_reference_range_parse_qc,
    build_core_result_range_relation_qc,
)
from _internal.s20_btris_visit_date_match.qc_semantics import (
    build_alias_qc,
    build_cluster_coverage,
    build_core_mapping_qc,
    build_semantic_mapping_qc,
    build_semantic_status_summary,
    build_semantic_unresolved_qc,
    build_unmapped_lab_audit,
)
from _internal.s20_btris_visit_date_match.semantics import (
    CLUSTER_SEMANTICS as CLUSTER_SEMANTICS,
    ORDER_NAME_ALIASES as ORDER_NAME_ALIASES,
    PAIR_SEMANTICS as PAIR_SEMANTICS,
    SEMANTIC_OVERRIDES as SEMANTIC_OVERRIDES,
    annotate_expected_pairs,
    load_reference,
)


@dataclass(frozen=True)
class LabConfig:
    """Filesystem inputs and traceable outputs for step 20."""

    spine_path: Path
    btris_root: Path
    reference_path: Path
    output_path: Path
    report_dir: Path


def _read_lab_files(
    root: Path, *, published_root: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = []
    schema_frames = []
    resolution_frames = []
    # Only the protocol directories of the requested population are inputs.
    paths = [
        (protocol, path)
        for protocol in ("11D", "15D")
        for path in sorted((root / protocol).glob("*.csv"))
        if path.is_file() and path.name.lower().startswith("lab")
    ]
    for protocol, path in paths:
        if not path.resolve().is_relative_to((root / protocol).resolve()):
            raise ValueError("Laboratory extract resolves outside its protocol directory")
        columns = pd.read_csv(path, nrows=0).columns
        mrn = _resolve(columns, COLUMN_ALIASES["patient_id"])
        dtype = {mrn: "string"} if mrn is not None else None
        raw = pd.read_csv(path, low_memory=False, dtype=dtype)
        source_file = str(published_root / path.relative_to(root) if published_root is not None else path)
        schema_frames.append(build_source_schema_qc(raw, source_file))
        resolution_frames.append(build_field_resolution_qc(raw, source_file))
        normalized = normalize_lab_records(raw, source_file, protocol, allow_empty=published_root is not None)
        _validate_row_count(raw, normalized, "normalization")
        identities = read_identity(path, columns)
        if not identities.empty and len(identities) != len(normalized):
            raise ValueError("Original identity row count differs from normalized extract")
        normalized[IDENTITY_COLUMN] = identities.reindex(normalized.index)
        frames.append(normalized)
    if not frames:
        raise FileNotFoundError(f"No filtered Lab*.csv files found in protocol directories under {root}")
    return (
        pd.concat(frames, ignore_index=True),
        pd.concat(schema_frames, ignore_index=True),
        pd.concat(resolution_frames, ignore_index=True),
    )


def _validate_cohort(labs: pd.DataFrame, spine: pd.DataFrame) -> None:
    source = _resolve(spine.columns, ["patient_id", "ids__patient_record_number"])
    if source is None:
        raise KeyError("Clinical episode spine lacks patient_id")
    allowed = _normalize_patient_id(spine[source]).dropna()
    ids = labs["patient_id"]
    missing = ids.isna()
    outside = ~missing & ~ids.isin(allowed)
    if missing.any() or outside.any():
        raise ValueError(
            f"Laboratory cohort mismatch: {int(missing.sum())} rows without ID; "
            f"{int(outside.sum())} rows from {ids[outside].nunique()} external patients"
        )


def _validate_row_count(before: pd.DataFrame, after: pd.DataFrame, stage: str) -> None:
    if len(before) != len(after):
        raise ValueError(f"Laboratory row count changed during {stage}: {len(before)} -> {len(after)}")


def _parse_args() -> LabConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spine-path",
        type=Path,
        default=ANALYTIC_DIR / "clinical_episode_spine_sjd.parquet",
    )
    parser.add_argument("--btris-root", type=Path, default=INTERMEDIATE_DIR / "BTRIS")
    parser.add_argument(
        "--reference-path",
        type=Path,
        default=INTERMEDIATE_DIR / "BTRIS" / "20_lab_order_cluster_reference.csv",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=ANALYTIC_DIR / "BTRIS" / "20_btris_lab_records_long.parquet",
    )
    parser.add_argument("--report-dir", type=Path, default=script_output_dir(QC_DIR, __file__))
    args = parser.parse_args()
    return LabConfig(
        args.spine_path,
        args.btris_root,
        args.reference_path,
        args.output_path,
        args.report_dir,
    )


def main() -> None:
    """Run the laboratory preservation and QC pipeline."""
    config = _parse_args()
    with execution(__file__) as summary:
        _run(config, summary)


def _run(
    config: LabConfig, run_summary: ExecutionSummary, *,
    ehr_to_patient: dict[str, str] | None = None, published_btris_root: Path | None = None,
) -> None:
    logger = run_summary.logger
    timings = {}

    def timed(label, function, *args):
        started = perf_counter()
        logger.info("Starting %s", label)
        try:
            return function(*args)
        finally:
            elapsed = perf_counter() - started
            timings[label] = round(elapsed, 3)
            logger.info("%s finished after %.3f s", label, elapsed)

    run_summary.results["stage_seconds"] = timings
    reference = timed("reference", load_reference, config.reference_path)
    spine = timed("clinical spine", pd.read_parquet, config.spine_path)
    labs_input, schema_qc, field_resolution_qc = timed(
        "lab reading and normalization",
        lambda: _read_lab_files(config.btris_root, published_root=published_btris_root),
    )
    if ehr_to_patient is not None:
        patient = labs_input["patient_id"].map(ehr_to_patient).astype("string")
        if patient.isna().any():
            raise ValueError("A filtered laboratory record has no authorized comparator linkage")
        labs_input["patient_id"] = patient
    _validate_cohort(labs_input, spine)
    unique_labs, duplication_qc = timed(
        "cross-protocol reconciliation", deduplicate_protocol_records, labs_input
    )
    annotated = timed("semantic annotation", annotate_expected_pairs, unique_labs, reference)
    _validate_row_count(unique_labs, annotated, "semantic annotation")
    labs, ambiguous = timed("strict temporal matching", attach_clinical_context, annotated, spine)
    _validate_row_count(annotated, labs, "strict temporal matching")
    recovered = timed("optional temporal recovery", recover_optional_episode_labs, labs, spine)
    _validate_row_count(labs, recovered, "optional temporal recovery")
    labs = recovered
    _validate_cohort(labs, spine)
    qc_started = perf_counter()
    logger.info("Starting QC aggregation")
    coverage = build_cluster_coverage(labs, reference)
    alias_qc = build_alias_qc(labs)
    semantic_qc = build_semantic_mapping_qc(labs)
    semantic_status_summary = build_semantic_status_summary(labs)
    semantic_unresolved = build_semantic_unresolved_qc(labs)
    unmapped_candidates, unmapped_summary = build_unmapped_lab_audit(labs, reference)
    core_qc = build_core_mapping_qc(labs)
    interpretation_evidence_qc = build_core_interpretation_evidence_qc(labs)
    qualitative_token_qc = build_core_qualitative_token_qc(labs)
    normal_range_token_qc = build_core_normal_range_token_qc(labs)
    reference_parse_qc = build_core_reference_range_parse_qc(labs)
    result_range_qc = build_core_result_range_relation_qc(labs)
    # Aggregate only: separate literature-inferred historical ENA states from
    # source-reported categories and never export individual raw results.
    recovery = labs.loc[labs["phase2b_recovery_rule"].notna(), [
        "source_protocol", "order_name_original", "canonical_analyte",
        "phase2b_recovery_rule", "result_raw", "patient_id",
    ]].copy()
    recovery["result_profile"] = recovery["result_raw"].where(
        recovery["result_raw"].isin(["POSITIVE", "NEGATIVE", "INDETERMINATE"]),
        "NUMERIC_OR_CENSORED",
    )
    recovery_qc = recovery.groupby([
        "source_protocol", "order_name_original", "canonical_analyte",
        "phase2b_recovery_rule", "result_profile",
    ], dropna=False).agg(n_records=("patient_id", "size"),
                        n_patients=("patient_id", "nunique")).reset_index()
    timings["QC aggregation"] = round(perf_counter() - qc_started, 3)
    logger.info("QC aggregation finished after %.3f s", timings["QC aggregation"])
    publication_started = perf_counter()
    logger.info("Starting serialization and publication")
    with OutputBatch() as files:
        write_frame(labs[
            [column for column in OUTPUT_COLUMNS if column in labs.columns]
            + [column for column in PRESERVED_METADATA if column in labs.columns]
        ], config.output_path, "datasets", format="parquet", batch=files)
        write_frame(duplication_qc, config.report_dir / "20_cross_protocol_deduplication_qc.csv", batch=files)
        write_frame(coverage, config.report_dir / "20_lab_cluster_coverage.csv", batch=files)
        write_frame(schema_qc, config.report_dir / "20_btris_source_schema_qc.csv", batch=files)
        write_frame(field_resolution_qc, config.report_dir / "20_btris_field_resolution_qc.csv", batch=files)
        write_frame(interpretation_evidence_qc, config.report_dir / "20_core_interpretation_evidence_qc.csv", batch=files)
        write_frame(qualitative_token_qc, config.report_dir / "20_core_qualitative_token_qc.csv", batch=files)
        write_frame(normal_range_token_qc, config.report_dir / "20_core_normal_range_token_qc.csv", batch=files)
        write_frame(reference_parse_qc, config.report_dir / "20_core_reference_range_parse_qc.csv", batch=files)
        write_frame(result_range_qc, config.report_dir / "20_core_result_range_relation_qc.csv", batch=files)
        write_frame(recovery_qc, config.report_dir / "20_lab_recovery_evidence_qc.csv", batch=files)
        write_frame(alias_qc, config.report_dir / "20_lab_alias_mapping_qc.csv", batch=files)
        write_frame(semantic_qc, config.report_dir / "20_lab_semantic_mapping_qc.csv", batch=files)
        write_frame(semantic_status_summary, config.report_dir / "20_lab_semantic_mapping_status_summary.csv", batch=files)
        write_frame(semantic_unresolved, config.report_dir / "20_lab_semantic_unresolved_qc.csv", batch=files)
        write_frame(unmapped_candidates, config.report_dir / "20_btris_unmapped_lab_candidates.csv", batch=files)
        write_frame(unmapped_summary, config.report_dir / "20_btris_unmapped_lab_summary.csv", batch=files)
        write_frame(core_qc, config.report_dir / "20_core_lab_mapping_qc.csv", batch=files)
        write_frame(ambiguous, config.report_dir / "20_lab_episode_ambiguous.csv", batch=files)
        invalid = labs[~labs["result_valid_for_analysis"]]
        write_frame(invalid[
            [
                "patient_id",
                "lab_date",
                "order_name_original",
                "cluster_name_original",
                "result_raw",
                "result_status",
                "invalid_result_reason",
                "source_file",
            ]
        ], config.report_dir / "20_lab_invalid_results.csv", batch=files)
        counts = (
            labs["episode_match_method"]
            .value_counts()
            .reindex(
                [
                    "inside_episode_window",
                    "closest_anchor_le10d",
                    "extended_180d",
                    "no_episode_match",
                    "ambiguous",
                ],
                fill_value=0,
            )
        )
        write_frame(pd.DataFrame(
            {
                "episode_match_method": counts.index,
                "n": counts.values,
                "percent": counts.values / len(labs) * 100 if len(labs) else 0,
            }
        ), config.report_dir / "20_lab_episode_match_summary.csv", batch=files)
        date_qc = build_lab_date_resolution_qc(labs)
        write_frame(date_qc, config.report_dir / "20_lab_date_resolution_qc.csv", batch=files)
        logger.info("Lab date resolution: primary valid=%d, fallback=%d, missing=%d, matched with fallback=%d",
                    int(labs["lab_date_primary_valid"].sum()),
                    int(labs["lab_date_is_fallback"].sum()),
                    int(labs["lab_date"].isna().sum()),
                    int((labs["lab_date_is_fallback"] & labs["matched_clinical_episode_id"].notna()).sum()))
        baseline_qc = build_baseline_context_qc(labs)
        write_frame(baseline_qc, config.report_dir / "20_lab_baseline_context_qc.csv", batch=files)
        expected_rows = coverage.iloc[: len(reference)]
        summary = pd.DataFrame(
            [
                {
                    "n_patients_spine": _normalize_patient_id(
                        spine[
                            _resolve(
                                spine.columns, ["patient_id", "ids__patient_record_number"]
                            )
                        ]
                    ).nunique(),
                    "n_patients_with_labs": labs["patient_id"].nunique(),
                    "n_patients_with_clinical_baseline": labs.loc[
                        labs["has_clinical_baseline"], "patient_id"
                    ].nunique(),
                    "n_patients_without_clinical_baseline": labs.loc[
                        ~labs["has_clinical_baseline"], "patient_id"
                    ].nunique(),
                    "n_lab_rows_input": len(labs_input),
                    "n_cross_protocol_copies_removed": len(labs_input) - len(unique_labs),
                    "n_lab_rows_unique": len(unique_labs),
                    "n_lab_rows_valid": int(labs["result_valid_for_analysis"].sum()),
                    "n_lab_rows_invalid": int((~labs["result_valid_for_analysis"]).sum()),
                    "n_expected_order_cluster_pairs_found": int(
                        expected_rows["found_in_input"].sum()
                    ),
                    "n_expected_order_cluster_pairs_missing": int(
                        expected_rows["expected_cluster_not_found"].sum()
                    ),
                    "n_unexpected_order_cluster_pairs": len(coverage) - len(reference),
                    "n_rows_exact_reference": int(
                        labs["mapping_status"].eq("exact_reference").sum()
                    ),
                    "n_rows_explicit_alias": int(
                        labs["mapping_status"].eq("explicit_alias").sum()
                    ),
                    "n_rows_unexpected_unmapped": int(
                        labs["mapping_status"].eq("unexpected_unmapped").sum()
                    ),
                    "n_semantic_pairs_complete": int(
                        semantic_qc["semantic_mapping_complete"].sum()
                    ),
                    "n_semantic_pairs_incomplete": int(
                        (~semantic_qc["semantic_mapping_complete"]).sum()
                    ),
                    "min_lab_date": labs["lab_date"].min(),
                    "max_lab_date": labs["lab_date"].max(),
                }
            ]
        )
        write_frame(summary, config.report_dir / "20_lab_record_summary.csv", batch=files)
        files.publish()
    timings["serialization and publication"] = round(perf_counter() - publication_started, 3)
    logger.info("Serialization and publication finished after %.3f s", timings["serialization and publication"])

    run_summary.counts.update(patients=labs["patient_id"].nunique(), records=len(labs))
    run_summary.results.update(summary.drop(columns=["min_lab_date", "max_lab_date"]).iloc[0].to_dict())
    logger.info(
        "Saved %d preserved laboratory records to %s", len(labs), config.output_path
    )
    pair_columns = ["order_name_original", "cluster_name_original"]
    n_observed_pairs = len(labs[pair_columns].drop_duplicates())
    n_unmapped_pairs = len(unmapped_candidates)
    unmapped_mask = labs["canonical_analyte"].isna() | labs[
        "semantic_mapping_status"
    ].eq("unexpected_unmapped")
    priority_counts = unmapped_candidates["audit_priority"].value_counts()
    logger.info(
        "\nBTRIS UNMAPPED LAB AUDIT\n"
        "------------------------\n"
        "Total observed lab pairs: %d\n"
        "Mapped pairs: %d\n"
        "Unmapped pairs: %d\n\n"
        "Unmapped rows: %d\n"
        "Patients with >=1 unmapped lab: %d\n\n"
        "HIGH_PRIORITY_MAP: %d\n"
        "POSSIBLE_MAP: %d\n"
        "AMBIGUOUS_REVIEW: %d\n"
        "LOW_COVERAGE: %d\n"
        "ADMINISTRATIVE_OR_TEXT: %d\n\n"
        "Outputs:\n"
        "- 20_btris_unmapped_lab_candidates.csv\n"
        "- 20_btris_unmapped_lab_summary.csv",
        n_observed_pairs,
        n_observed_pairs - n_unmapped_pairs,
        n_unmapped_pairs,
        int(unmapped_mask.sum()),
        labs.loc[unmapped_mask, "patient_id"].nunique(),
        int(priority_counts.get("HIGH_PRIORITY_MAP", 0)),
        int(priority_counts.get("POSSIBLE_MAP", 0)),
        int(priority_counts.get("AMBIGUOUS_REVIEW", 0)),
        int(priority_counts.get("LOW_COVERAGE", 0)),
        int(priority_counts.get("ADMINISTRATIVE_OR_TEXT", 0)),
    )


if __name__ == "__main__":
    main()
