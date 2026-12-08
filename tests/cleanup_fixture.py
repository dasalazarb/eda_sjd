"""Prepare and compare synthetic data for the cleanup acceptance checks."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


def write_fixture(root: Path) -> None:
    """Create only synthetic CTDB, BTRIS, and rule inputs."""
    raw = root / "data_raw"
    intermediate = root / "data_intermediate" / "BTRIS"
    raw.mkdir()
    intermediate.mkdir(parents=True)
    order, cluster = "Rheumatoid Factor", "Rheumatoid Factor (Blood)"
    protocols = {"11D": ("P1001", "Medication288444-1.csv"),
                 "15D": ("P2002", "Medication288476-1.csv")}
    header = [
        ["ids"] * 5 + ["visit_summary_form", "essdai"]
        + ["esspri_questionnaire"] * 3 + ["medications"],
        ["subject_number", "patient_record_number", "visit_date", "time_24_hour",
         "interval_name", "sjogrens_class", "essdai_total_score", "dryness",
         "fatigue", "pain", "rx_1_name"],
    ]
    initial = "Phase 1: Initial Full Evaluation"
    followup = "Phase 1: Second Full Evaluation"
    natural = "Natural History Protocol 478 Interval"
    for protocol, (patient, medication_filename) in protocols.items():
        records = [
            [patient, patient, "2020-01-01", "10:00", initial,
             1, 3, 5, 4, 3, "hydroxychloroquine"],
            [patient, patient, "2021-01-01", "10:00", followup,
             1, 5, 5, 6, 3, None],
            [patient, patient, "2021-06-01", "10:00", natural, *([None] * 6)],
        ]
        if protocol == "11D":
            records.extend([
                [patient, patient, "2023-06-01", "10:00", "Optional Evaluation 1",
                 *([None] * 6)],
                ["P3003", "P3003", "2020-01-02", "10:00", initial,
                 3, 2, 2, 2, 2, None],
            ])
        pd.DataFrame(header + records).to_excel(
            raw / f"CTDB Data Download {protocol}.xlsx", header=False, index=False
        )

        directory = raw / "BTRIS" / protocol
        directory.mkdir(parents=True)
        pd.DataFrame({
            "MRN": [patient, patient],
            "Order Name": [order, order],
            "Cluster Name": [cluster, cluster],
            "Collected Date Time": ["2020-01-01", "2021-01-01"],
            "Observation Value": ["6", "21"],
            "Reference Range": ["0-14", "0-14"],
            "Units": ["IU/mL", "IU/mL"],
            "Interpretation": ["Negative", "Positive"],
        }).to_csv(directory / "Lab Synthetic.csv", index=False)
        pd.DataFrame({
            "MRN": [patient],
            "Medication Name": ["Plaquenil"],
            "Drug Ingredient": ["hydroxychloroquine"],
            "Order Date/Start Date": ["2020-01-01"],
            "Order End Date": ["2021-01-01"],
            "Initial Consent Date": ["2019-01-01"],
        }).to_csv(directory / medication_filename, index=False)

    pd.DataFrame({"Order Name": [order]}).to_csv(raw / "unique_OrderSets.csv", index=False)
    pd.DataFrame({
        "Order Name": [order],
        "Cluster Name": [cluster],
        "Suggested Rule Family": ["CONTINUOUS_RANGE"],
    }).to_excel(
        root / "btris_lab_rule_families.xlsx", sheet_name="Lab rule map", index=False
    )
    pd.DataFrame({
        "order_name": [order] + [f"Synthetic unused order {i}" for i in range(255)],
        "cluster_name": [cluster] + [f"Synthetic unused cluster {i}" for i in range(255)],
    }).to_csv(intermediate / "20_lab_order_cluster_reference.csv", index=False)


EPISODE_KEY = ("patient_id", "clinical_episode_id")
ARTIFACTS = {
    **{
        f"{directory}/{name}.{suffix}": keys
        for directory, name, keys in (
            ("data_intermediate", "11d_raw_enriched", ("row_id_raw",)),
            ("data_intermediate", "15d_raw_enriched", ("row_id_raw",)),
            ("data_intermediate", "deduped_visits", ("row_id_raw",)),
            ("data_analytic", "patient_master", ("patient_record_number",)),
            ("data_analytic", "visits_long_collapsed_by_interval_codebook_not_clean", ()),
        )
        for suffix in ("parquet", "csv")
    },
    "data_analytic/visits_long.csv": ("row_id_raw",),
    "data_analytic/visits_long_collapsed_by_clinical_episode_codebook_corrected.csv": EPISODE_KEY,
    "data_intermediate/conflict_log.csv": (),
    "data_intermediate/conflict_log.parquet": (),
    "data_analytic/visits_long.parquet": ("row_id_raw",),
    "data_intermediate/clinical_episode_row_map.parquet": ("row_id_raw",),
    "data_analytic/clinical_episode_manifest.parquet": EPISODE_KEY,
    "data_analytic/visits_long_collapsed_by_clinical_episode_codebook_not_clean.parquet": EPISODE_KEY,
    "data_analytic/visits_long_collapsed_by_clinical_episode_codebook_not_clean.csv": EPISODE_KEY,
    "reports/clinical_episode_collapse/09c_episode_variable_conflicts.csv": (
        *EPISODE_KEY, "variable",
    ),
    "data_analytic/visits_long_collapsed_by_clinical_episode_codebook_corrected.parquet": EPISODE_KEY,
    "reports/clinical_baseline/10_clinical_baseline_comparison.csv": ("patient_id",),
    "data_analytic/clinical_episode_spine_all.parquet": EPISODE_KEY,
    "data_analytic/clinical_episode_spine_all.csv": EPISODE_KEY,
    "data_analytic/clinical_episode_spine_sjd.parquet": EPISODE_KEY,
    "data_analytic/clinical_episode_spine_sjd.csv": EPISODE_KEY,
    "data_analytic/visits_long_collapsed_by_interval_codebook_corrected.parquet": (),
    "data_analytic/visits_long_collapsed_by_interval_codebook_corrected.csv": (),
    "data_intermediate/BTRIS/11D/Lab Synthetic.csv": (),
    "data_intermediate/BTRIS/15D/Lab Synthetic.csv": (),
    "data_intermediate/BTRIS/11D/Medication288444-1.csv": (),
    "data_intermediate/BTRIS/15D/Medication288476-1.csv": (),
    "data_analytic/BTRIS/20_btris_lab_records_long.parquet": (),
    "data_analytic/BTRIS/20b_baseline_lab_selected_long.parquet": (),
    "data_analytic/BTRIS/20b_baseline_labs_patient_level.parquet": ("patient_id",),
}


RELOCATED_QC = {
    "data_intermediate/conflict_log.csv": "outputs/qc/04_dedup_rules/conflict_log.csv",
    "data_intermediate/conflict_log.parquet": "outputs/qc/04_dedup_rules/conflict_log.parquet",
    "reports/clinical_episode_collapse/09c_episode_variable_conflicts.csv":
        "outputs/qc/09c_clinical_episode_collapse/09c_episode_variable_conflicts.csv",
    "reports/clinical_baseline/10_clinical_baseline_comparison.csv":
        "outputs/qc/10_clinical_baseline_qc/10_clinical_baseline_comparison.csv",
}


QC_FOLDERS = {
    "reports/clinical_episode_map": "08c_build_clinical_episode_map",
    "reports/clinical_episode_collapse": "09c_clinical_episode_collapse",
    "reports/clinical_episode_finalize": "09d_finalize_clinical_episode_dataset",
    "reports/clinical_baseline": "10_clinical_baseline_qc",
    "reports/clinical_episode_spine": "11_build_clinical_episode_spine",
    "reports/btris_labs": "20_btris_visit_date_match_report",
    "reports/btris_labs/20b": "20b_btris_baseline_labs",
    "reports/btris_labs/20c": "20c_btris_lab_rule_harmonization",
}
QC_LOOSE_FILES = {
    "09_interval_collapse_audit": (
        "interval_collapse_repeated_groups.csv",
        "interval_collapse_window_stats.csv",
        "interval_collapse_window_summary.csv",
        "interval_collapse_variable_audit.csv",
        "interval_collapse_conflict_examples.csv",
        "09_same_date_interval_merge_report.csv",
    ),
    "19_filter_btris_patients": (
        "btris_patient_filter_report.csv",
        "btris_patient_coverage_qc.csv",
        "btris_patient_coverage_detail.csv",
    ),
}
STEP20_ALIAS = "20_core_interpretation_evidence_qc.csv"
INTERVAL_PRODUCT = "visits_long_collapsed_by_interval_codebook_corrected"


def compare_relocated_outputs(
    baseline: Path, candidate: Path, reference_step20: Path | None,
) -> int:
    """Compare the existing QC and figure by producer path in the synthetic copy."""
    pairs = {}
    for previous_dir, producer in QC_FOLDERS.items():
        for old in (baseline / previous_dir).iterdir():
            if old.suffix in {".csv", ".parquet"}:
                if producer == "20_btris_visit_date_match_report" and old.name == STEP20_ALIAS:
                    # The old orchestration overwrote 20's artifact with 20b's alias.
                    if reference_step20 is None:
                        continue
                    old = reference_step20 / old.name
                pairs[old] = candidate / "outputs/qc" / producer / old.name

    for producer, files in QC_LOOSE_FILES.items():
        for name in files:
            pairs[baseline / "reports" / name] = candidate / "outputs/qc" / producer / name
    for category, suffix in (
        ("qc", "dropped_empty_columns.csv"),
        ("qc", "collapsed_15d_optional_value_overlap_report.xlsx"),
        ("tables", "sjogrens_class_patient_cohorts.csv"),
    ):
        name = f"{INTERVAL_PRODUCT}_{suffix}"
        pairs[baseline / "data_analytic" / name] = (
            candidate / "outputs" / category / "09b_merge_essdai_versions" / name
        )

    for old, new in pairs.items():
        if old.read_bytes() == new.read_bytes():
            continue
        if new.suffix == ".xlsx":
            read = pd.read_excel
        elif new.suffix == ".parquet":
            read = pd.read_parquet
        else:
            read = pd.read_csv
        original, updated = read(old), read(new)
        for frame, root in ((original, baseline), (updated, candidate)):
            for column in ("source_file", "source_files", "source_path", "output_path"):
                if column in frame and frame[column].dtype.kind in ("O", "U"):
                    frame[column] = frame[column].str.replace(f"{root.resolve()}/", "", regex=False)
            if old.name == "08c_merge_summary.csv":
                frame.drop(columns="episode_assignment_wall_time_seconds", inplace=True)
        pd.testing.assert_frame_equal(original, updated, check_exact=True, obj=new.name)

    figure = "patient_master_n_visits_boxplot.png"
    assert (baseline / "reports/05_backbone" / figure).read_bytes() == (
        candidate / "outputs/figures/05_build_backbone" / figure
    ).read_bytes()
    return len(pairs) + 1


def compare(baseline: Path, candidate: Path) -> None:
    """Report full schema and null counts, and fail on any content difference."""
    report = {}
    for path, keys in ARTIFACTS.items():
        read = pd.read_parquet if path.endswith(".parquet") else pd.read_csv
        new_path = RELOCATED_QC.get(path, path)
        reference = baseline / new_path
        if not reference.is_file():
            reference = baseline / path
        paths = (reference, candidate / new_path)
        original, updated = (read(file) for file in paths)
        hashes = [hashlib.sha256(file.read_bytes()).hexdigest() for file in paths]
        normalized = []
        if path == "data_analytic/BTRIS/20_btris_lab_records_long.parquet":
            for frame, root in ((original, baseline), (updated, candidate)):
                prefix = f"{root.resolve()}/"
                source = frame["source_file"].astype("string")
                assert source.str.startswith(prefix).all()
                frame["source_file"] = source.str.removeprefix(prefix)
            normalized.append("source_file (raíz absoluta de la copia)")
        pd.testing.assert_frame_equal(original, updated, check_exact=True)
        if keys:
            assert not updated[list(keys)].isna().any(axis=None), path
            assert not updated.duplicated(list(keys)).any(), path
        patient_column = next(
            (key for key in ("patient_id", "ids__patient_record_number", "MRN")
             if key in updated), None
        )
        report[new_path] = {
            "hash_sha256": {"baseline": hashes[0], "candidate": hashes[1]},
            "rows": len(updated),
            "patients": updated[patient_column].nunique() if patient_column else None,
            "unique_key": keys,
            "schema": updated.dtypes.astype(str).to_dict(),
            "nulls_per_column": updated.isna().sum().to_dict(),
            "value_differences": 0,
            "normalized": normalized,
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fixture = commands.add_parser("fixture")
    fixture.add_argument("root", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--relocated-outputs", action="store_true")
    comparison.add_argument("--reference-step20", type=Path)
    args = parser.parse_args()
    if args.action == "fixture":
        fixture_root = args.root.resolve()
        if any((fixture_root / directory).exists() for directory in (
            "data_raw", "data_intermediate", "data_analytic",
            "btris_lab_rule_families.xlsx",
        )):
            parser.error("fixture requires an isolated checkout without data or rules")
        write_fixture(fixture_root)
    else:
        compare(args.baseline, args.candidate)
        if args.relocated_outputs:
            n = compare_relocated_outputs(args.baseline, args.candidate, args.reference_step20)
            print(f"Relocated outputs equivalent: {n}", file=sys.stderr)


if __name__ == "__main__":
    main()
