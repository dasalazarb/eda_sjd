#!/usr/bin/env python3
"""Build the comparator cohort registry and private QC from frozen clinical episodes."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import (
    ANALYTIC_DIR, INTERMEDIATE_DIR, QC_DIR, REPORTS_DIR, ROOT, ExecutionSummary,
    OutputBatch, execution, script_output_dir, write_frame,
)
from _internal.cohort_classification import SJD_CLASS_COL, sjogrens_class_tokens
from _internal.comparator_cohorts import CRITERIA, KEYS, KNOWN_CODES, build_registry, validate_keys
from _internal.comparator_inventory import build_inventory, report_payload, write_report
from .artifacts import checked_output, hashes_match, read_manifest, runtime_versions, write_manifest
from _internal.visit_review import fingerprint

STEM = "12_build_comparator_cohort_registry"
DEPENDENCIES = ("numpy", "pandas", "pyarrow", "plotly")
STEP_00_FIELDS = ("clinical_baseline_episode_id", "clinical_baseline_date", "is_clinical_baseline")


def parse_args() -> argparse.Namespace:
    """Resolve frozen inputs and the local output root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eda-root", type=Path, default=ROOT, help="Root of an isolated EDA snapshot")
    parser.add_argument(
        "--obj1-root", type=Path, default=Path(os.environ.get("OBJ1_SJD_ROOT", ROOT.with_name("obj1_sjd"))),
        help="Root containing the authorized Step 00 longitudinal roster",
    )
    parser.add_argument(
        "--criteria", type=Path, help="Optional authoritative CSV or Parquet of patient_id and meets_2002/2016 decisions",
    )
    return parser.parse_args()


def _inputs(args: argparse.Namespace) -> tuple[dict[str, Path], list[str]]:
    analytic = args.eda_root / ANALYTIC_DIR.relative_to(ROOT)
    intermediate = args.eda_root / INTERMEDIATE_DIR.relative_to(ROOT)
    paths = {
        "spine_all": analytic / "clinical_episode_spine_all.parquet",
        "spine_sjd": analytic / "clinical_episode_spine_sjd.parquet",
        "roster": args.obj1_root / "data/raw/list_ids_longitudinal.csv",
        "visits": analytic / "visits_long.parquet",
        "row_map": intermediate / "clinical_episode_row_map.parquet",
    }
    if not paths["spine_all"].is_file():
        raise FileNotFoundError(
            f"Missing complete Step 11 spine: {paths['spine_all']}. "
            "Use an authorized Step 11 snapshot, or run Step 11 in an isolated copy "
            "from the frozen finalized Step 09d episodes and Step 10 baseline comparison."
        )
    published = args.obj1_root / "data/intermediate/00_episode_spine_all.parquet"
    warnings = []
    if published.is_file():
        paths["step_00_spine"] = published
    else:
        warnings.append("Published Step 00 spine unavailable. Membership uses its upstream SjD spine and roster.")
    pop = args.obj1_root / "data/intermediate/01_pop_distribution/01_visit_level_classification.parquet"
    if pop.is_file():
        paths["published_pop"] = pop
    if args.criteria is not None:
        paths["criteria"] = args.criteria
    else:
        warnings.append("Authoritative 2002/2016 decisions unavailable. Criteria are unchecked.")
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label} input: {path}")
    return paths, warnings


def _check_rows(
    actual: pd.DataFrame, expected: pd.DataFrame, label: str,
    *, strict: bool = True,
) -> None:
    try:
        pd.testing.assert_frame_equal(
            actual.sort_values(KEYS).reset_index(drop=True),
            expected.sort_values(KEYS).reset_index(drop=True),
            check_dtype=strict, check_exact=True,
        )
    except AssertionError:
        raise ValueError(f"{label} does not match the expected episode keys or values") from None


def _analytic_ids(
    spine: pd.DataFrame, paths: dict[str, Path],
) -> tuple[set[object], dict[str, int]]:
    validate_keys(spine, KEYS, "Complete spine")
    sjd = pd.read_parquet(paths["spine_sjd"])
    validate_keys(sjd, KEYS, "Upstream SjD spine")
    upstream_ids = set(sjd["patient_id"])
    _check_rows(sjd, spine.loc[spine["patient_id"].isin(upstream_ids)], "Upstream SjD spine")

    # Match Step 00's native CSV parsing and exact ID comparison. Keep the input
    # ID columns untouched and fail if the roster cannot establish any overlap.
    roster = pd.read_csv(paths["roster"], usecols=["patient_id"])
    roster_ids = set(roster["patient_id"].dropna())
    analytic_ids = upstream_ids & roster_ids
    if not analytic_ids:
        raise ValueError("Step 00 roster and upstream SjD spine have no exact patient ID matches")
    if "step_00_spine" in paths:
        columns = [*KEYS, *STEP_00_FIELDS]
        actual = pd.read_parquet(paths["step_00_spine"], columns=columns)
        validate_keys(actual, KEYS, "Published Step 00 spine")
        expected = sjd.loc[sjd["patient_id"].isin(analytic_ids), columns].copy()
        for frame in (actual, expected):
            frame["clinical_baseline_date"] = pd.to_datetime(frame["clinical_baseline_date"], errors="coerce")
        _check_rows(actual, expected, "Published Step 00 spine", strict=False)
    return analytic_ids, {
        "upstream_sjd_patients": len(upstream_ids), "roster_ids": len(roster_ids),
        "roster_ids_unmatched_in_upstream_sjd": len(roster_ids - upstream_ids),
    }


def _source_visits(paths: dict[str, Path]) -> pd.DataFrame:
    names = pq.read_schema(paths["visits"]).names
    protocol = "source_protocol" in names
    columns = ["row_id_raw", SJD_CLASS_COL] + (["source_protocol"] if protocol else [])
    visits = pd.read_parquet(paths["visits"], columns=columns)
    columns = ["row_id_raw", *KEYS, "collection_date"]
    map_has_protocol = "source_protocol" in pq.read_schema(paths["row_map"]).names
    if not protocol and map_has_protocol:
        columns.append("source_protocol")
    row_map = pd.read_parquet(paths["row_map"], columns=columns)
    validate_keys(visits, ["row_id_raw"], "Source visits")
    validate_keys(row_map, ["row_id_raw"], "Episode row map")
    if set(visits["row_id_raw"]) != set(row_map["row_id_raw"]):
        raise ValueError("Source visits and the row map are from different snapshots")
    joined = row_map.merge(visits, on="row_id_raw", validate="one_to_one")
    return joined if "source_protocol" in joined else joined.assign(source_protocol=pd.NA)


def _criteria(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=["patient_id", *CRITERIA])
    if path.suffix.casefold() == ".csv":
        result = pd.read_csv(path, dtype={"patient_id": "string"})
    elif path.suffix.casefold() == ".parquet":
        result = pd.read_parquet(path)
    else:
        raise ValueError("Criteria decisions must be CSV or Parquet")
    if not set(CRITERIA).intersection(result.columns):
        raise ValueError("Criteria input must supply meets_2002 or meets_2016")
    return result


def _validate_results(
    spine: pd.DataFrame, membership: pd.DataFrame, history: pd.DataFrame,
    comparator: pd.DataFrame, inventory: pd.DataFrame, analytic_ids: set[object],
) -> None:
    validate_keys(membership, ["patient_id"], "Membership")
    validate_keys(history, KEYS, "Classification history")
    if set(membership["patient_id"]) != set(spine["patient_id"]) or len(history) != len(spine):
        raise ValueError("Registry and history must cover the complete spine")
    selected = set(membership.loc[membership["selection_status"].eq("comparator"), "patient_id"])
    if selected & analytic_ids:
        raise ValueError("Analytic SjD overlaps the comparator spine")
    _check_rows(
        comparator[list(spine.columns)], spine.loc[spine["patient_id"].isin(selected)],
        "Comparator spine",
    )
    totals = inventory.loc[inventory["protocol"].eq("All")].sum(numeric_only=True)
    if totals["patients"] != len(membership) or totals["episodes"] != len(history):
        raise ValueError("Inventory does not reconcile to the complete source population")
    bases = history.loc[history["is_reference_baseline"]]
    validate_keys(bases, ["patient_id"], "Reference baselines")
    expected = membership.dropna(subset=["reference_baseline_episode_id"]).rename(
        columns={"reference_baseline_episode_id": "clinical_episode_id",
                 "reference_baseline_date": "clinical_anchor_date"}
    )
    columns = [*KEYS, "clinical_anchor_date"]
    _check_rows(bases[columns], expected[columns], "Reference baselines", strict=False)
    if not bases["clinical_visit"].all() or bases["clinical_anchor_date"].isna().any():
        raise ValueError("Reference baselines must be dated clinical visits")


def _write_comparator(path: Path, frame: pd.DataFrame, source_schema: pa.Schema) -> None:
    # Supply the source schema even when the selected subset is empty or an
    # original column is entirely null among comparators.
    fields = [field for field in source_schema if field.name in frame.columns]
    extra = [column for column in frame if column not in source_schema.names]
    schema = pa.schema([*fields, *pa.Schema.from_pandas(frame[extra], preserve_index=False)])
    pq.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False), path)


def destinations(root: Path) -> dict[str, Path]:
    """Resolve the existing Step 12 products using its logical producer name."""
    datasets, qc, reports = (
        script_output_dir(root / folder.relative_to(ROOT), STEM)
        for folder in (INTERMEDIATE_DIR, QC_DIR, REPORTS_DIR)
    )
    return {
        "membership": datasets / "cohort_membership.parquet",
        "history": datasets / "classification_history.parquet",
        "comparator": datasets / "comparator_episode_spine.parquet",
        "inventory": qc / "cohort_inventory.csv",
        "validation": qc / "validation.json",
        "html": reports / "cohort_inventory.html",
    }


def _code() -> dict[str, str | None]:
    files = (
        Path(__file__), ROOT / "src/common.py",
        *(ROOT / "src/_internal" / name for name in (
            "cohort_classification.py", "comparator_cohorts.py", "comparator_inventory.py",
            "comparator_inventory.html.in", "visit_review.py", "comparators/artifacts.py",
        )),
    )
    return fingerprint({path.name: path for path in files})


def run_or_reuse(eda_root: Path, obj1_root: Path) -> tuple[str, dict]:
    """Reuse a verified Step 12 release or rebuild it from the same frozen inputs."""
    products = destinations(eda_root)
    for path in products.values():
        checked_output(eda_root, path)
    saved = read_manifest(products["validation"])
    recorded = saved.get("inputs", {})
    if not isinstance(recorded, dict) or not all(isinstance(row, dict) for row in recorded.values()):
        raise ValueError("Existing Step 12 validation has invalid input provenance")
    prior_criteria = recorded.get("criteria", {}).get("path")
    args = argparse.Namespace(
        eda_root=eda_root, obj1_root=obj1_root,
        criteria=Path(prior_criteria) if prior_criteria else None,
    )
    inputs, _ = _inputs(args)
    checks = saved.get("checks", {})
    if (
        saved.get("producer_sha256") == _code()
        and saved.get("runtime_versions") == runtime_versions(*DEPENDENCIES)
        and checks.get("registry_covers_source") is True
        and checks.get("sjd_comparator_overlap_patients") == 0
        and {key: row.get("path") for key, row in recorded.items()} == {key: str(path) for key, path in inputs.items()}
        and hashes_match(inputs, {key: row.get("sha256") for key, row in recorded.items()})
        and hashes_match({key: path for key, path in products.items() if key != "validation"}, saved.get("outputs_sha256"))
    ):
        return "REUSED", saved
    with execution(STEM, log_root=eda_root / "outputs/logs") as monitor:
        return "EXECUTED", _run(args, monitor)


def _run(args: argparse.Namespace, monitor: ExecutionSummary) -> dict:
    paths, warnings = _inputs(args)
    before = fingerprint(paths)
    code_before = _code()
    spine = pd.read_parquet(paths["spine_all"])
    if spine.empty:
        raise ValueError("Complete Step 11 spine is empty")
    analytic_ids, roster = _analytic_ids(spine, paths)
    criteria = _criteria(paths.get("criteria"))
    if not set(criteria["patient_id"]).issubset(spine["patient_id"]):
        raise ValueError("Criteria input contains patient IDs absent from the complete spine")
    membership, history, comparator = build_registry(spine, _source_visits(paths), analytic_ids, criteria)
    inventory = build_inventory(membership, history)
    _validate_results(spine, membership, history, comparator, inventory, analytic_ids)

    all_protocols = inventory.loc[inventory["protocol"].eq("All")]
    totals = all_protocols.sum(numeric_only=True)
    statuses = membership["selection_status"].value_counts().to_dict()
    if int(totals["criteria_unchecked"]) and args.criteria is not None:
        warnings.append("Some patients have no documented 2002 or 2016 decision.")
    if statuses.get("review"):
        warnings.append("Patients pending review were retained in the registry.")
    if "Unknown" in set(inventory["protocol"]):
        warnings.append("Some episodes have no documented 11D/15D protocol.")
    for warning in warnings:
        monitor.logger.warning(warning)

    monitor.counts.update(
        patients=len(membership), episodes=len(history), visits=int(membership["n_clinical_visits"].sum())
    )
    monitor.results.update(
        **statuses, comparator_episodes=len(comparator),
        reference_baselines=int(totals["baseline_available"]),
        overlap_sjd_comparator_history=int(totals["sjd_comparator_overlap"]),
    )
    class_patients = membership["sjogrens_class_patient_values"].map(
        lambda value: set(sjogrens_class_tokens(value))
    )
    validation = {
        "historical_class_patient_counts": {
            code: int(class_patients.map(lambda tokens: code in tokens).sum())
            for code in sorted(KNOWN_CODES)
        },
        "historical_class_denominator": "All unique patients; categories can overlap.",
        "inputs": {label: {"path": str(path), "sha256": before[label]} for label, path in paths.items()},
        "checks": {
            "upstream_sjd_values_and_episode_keys_match": True,
            "published_step_00_keys_and_baselines_match": True if "step_00_spine" in paths else None,
            "input_hashes_unchanged": True, "registry_covers_source": True,
            "published_pop_hash_unchanged": True if "published_pop" in paths else None,
            "sjd_comparator_overlap_patients": 0, "comparator_source_rows_preserved": True,
            "reference_baselines_valid_and_unique": True, "inventory_reconciles": True,
        },
        "counts": {"selection_status": statuses, "analytic_sjd_patients": len(analytic_ids),
                   "comparator_episodes": len(comparator), **roster,
                   **{key: int(value) for key, value in totals.items()}},
        "warnings": warnings,
        "protocol_denominator": "Unique patients with an episode in protocol. Episodes can span protocols. "
                                "Patient reference baseline, clinical visits, and follow-up use the full history.",
    }

    output_paths = destinations(args.eda_root)
    for destination in output_paths.values():
        checked_output(args.eda_root, destination)
    output_history = history.drop(columns=["_codes", "_anchor_codes", "_protocols"])
    with OutputBatch() as files:
        prepared = {
            "membership": write_frame(membership, output_paths["membership"], "datasets", format="parquet", batch=files),
            "history": write_frame(output_history, output_paths["history"], "datasets", format="parquet", batch=files),
            "comparator": files.stage(output_paths["comparator"], "datasets", lambda path: _write_comparator(
                path, comparator, pq.read_schema(paths["spine_all"])
            )),
            "inventory": write_frame(inventory, output_paths["inventory"], batch=files),
            "html": files.stage(output_paths["html"], "reports", lambda path: write_report(
                path, report_payload(membership, history, inventory)
            )),
        }
        validation["outputs_sha256"] = fingerprint(prepared)
        validation["producer_sha256"] = code_before
        validation["runtime_versions"] = runtime_versions(*DEPENDENCIES)
        if fingerprint(paths) != before or _code() != code_before:
            raise ValueError("A frozen input or producer changed during comparator preparation")
        files.stage(output_paths["validation"], "QC", lambda path: write_manifest(path, validation))
        files.publish()
    return validation


def main() -> None:
    """Build local comparator products without running the clinical pipeline."""
    args = parse_args()
    args.eda_root = args.eda_root.resolve()
    args.obj1_root = args.obj1_root.resolve()
    if args.criteria is not None:
        args.criteria = args.criteria.resolve()
    os.umask(0o077)
    with execution(STEM, log_root=args.eda_root / "outputs/logs") as monitor:
        _run(args, monitor)
