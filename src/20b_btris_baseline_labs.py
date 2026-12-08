"""Derive auditable clinical-baseline laboratory features from step 20.

The clinical baseline is authoritative and is never recalculated here.  Stable
serologies (SSA, SSB, ANA and RF) use ever-positive status on/before baseline;
their closest assay remains separate provenance.  Cryoglobulins, C4 and WBC are
dynamic: the closest result in [-365, 0] is preferred, with [1, 30] used only as
a rescue.  Missing or uninterpretable evidence always remains missing.
"""

from __future__ import annotations

import argparse
import sys
from hashlib import sha256
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path

import pandas as pd

from common import (
    ANALYTIC_DIR,
    QC_DIR,
    ExecutionSummary,
    OutputBatch,
    execution,
    record_output,
    script_output_dir,
    write_frame,
)

# The file loader in obj1_sjd already supplies EDA's common. Bind relative
# imports to this checkout so both repositories can keep their own _internal.
_implementation_dir = (
    Path(__file__).resolve().parent / "_internal" / "s20b_btris_baseline_labs"
)
_implementation_package = "_eda_sjd_step20b_" + sha256(str(_implementation_dir).encode()).hexdigest()
if _implementation_package not in sys.modules:
    _package_spec = ModuleSpec(_implementation_package, loader=None, is_package=True)
    _package_spec.submodule_search_locations = [str(_implementation_dir)]
    sys.modules.setdefault(_implementation_package, module_from_spec(_package_spec))

_config = import_module(".config", _implementation_package)
_derivation = import_module(".derivation", _implementation_package)
_interpretation = import_module(".interpretation", _implementation_package)
_qc = import_module(".qc", _implementation_package)
_selection = import_module(".selection", _implementation_package)

# Keep the existing entry points available on modules loaded from this file.
ANA_STATUS_SOURCES = _config.ANA_STATUS_SOURCES
CORE_INPUT_EVIDENCE_MODES = _config.CORE_INPUT_EVIDENCE_MODES
DYNAMIC_SOURCES = _config.DYNAMIC_SOURCES
FEATURES = _config.FEATURES
FINAL = _config.FINAL
LOW = _config.LOW
NEGATIVE = _config.NEGATIVE
NORMAL_HIGH = _config.NORMAL_HIGH
OPTIONAL_PROVENANCE = _config.OPTIONAL_PROVENANCE
POSITIVE = _config.POSITIVE
REQUIRED_LAB_COLUMNS = _config.REQUIRED_LAB_COLUMNS
STABLE_SOURCES = _config.STABLE_SOURCES
WIDE_NAMES = _config.WIDE_NAMES

build_patient_baseline_frame = _derivation.build_patient_baseline_frame
derive_long = _derivation.derive_long
derive_wide = _derivation.derive_wide
validate_inputs = _derivation.validate_inputs

Interpretation = _interpretation.Interpretation
interpret_against_reference = _interpretation.interpret_against_reference
interpret_result = _interpretation.interpret_result

build_ana_conflict_qc = _qc.build_ana_conflict_qc
build_core_input_evidence_qc = _qc.build_core_input_evidence_qc
_build_hard_qc = _qc._build_hard_qc
build_qc = _qc.build_qc
classify_ana_conflict_group = _qc.classify_ana_conflict_group
reference_evidence_mask = _qc.reference_evidence_mask

derive_dynamic_feature = _selection.derive_dynamic_feature
derive_stable_feature = _selection.derive_stable_feature
resolve_day = _selection.resolve_day
temporal_window = _selection.temporal_window


LAB_INPUT = ANALYTIC_DIR / "BTRIS" / "20_btris_lab_records_long.parquet"
SPINE_INPUT = ANALYTIC_DIR / "clinical_episode_spine_sjd.parquet"
LONG_OUTPUT = ANALYTIC_DIR / "BTRIS" / "20b_baseline_lab_selected_long.parquet"
WIDE_OUTPUT = ANALYTIC_DIR / "BTRIS" / "20b_baseline_labs_patient_level.parquet"
QC_DIR = script_output_dir(QC_DIR, __file__)


def run(
    lab_path: Path = LAB_INPUT,
    spine_path: Path = SPINE_INPUT,
    long_path: Path = LONG_OUTPUT,
    wide_path: Path = WIDE_OUTPUT,
    qc_dir: Path = QC_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run baseline-lab derivation and publish only after hard QC passes."""
    with execution(__file__) as summary:
        return _run(lab_path, spine_path, long_path, wide_path, qc_dir, summary)


def _run(lab_path: Path, spine_path: Path, long_path: Path, wide_path: Path, qc_dir: Path, run_summary: ExecutionSummary) -> tuple[pd.DataFrame, pd.DataFrame]:
    logger = run_summary.logger
    labs = pd.read_parquet(lab_path)
    episode_spine = pd.read_parquet(spine_path)
    patient_spine = build_patient_baseline_frame(episode_spine)
    mismatches = validate_inputs(labs, patient_spine)
    long = derive_long(labs, patient_spine)
    wide = derive_wide(long, patient_spine)
    reports, hard_qc = build_qc(long, wide, labs, patient_spine, mismatches)
    violations = int(hard_qc["n_violations"].sum())
    run_summary.counts.update(
        patients=len(patient_spine), records=len(labs), variables=long["baseline_feature"].nunique(),
    )
    run_summary.results["Hard QC violations"] = violations
    logger.info("Hard QC violations=%d", violations)
    if violations:
        failed_qc = write_frame(hard_qc, qc_dir / "failed_qc.csv")
        record_output(failed_qc, "QC", "failed diagnostic")
        raise RuntimeError(f"20b hard QC failed with {violations} violations. FAILED: {failed_qc}")

    with OutputBatch() as files:
        write_frame(long, long_path, "datasets", format="parquet", batch=files)
        write_frame(wide, wide_path, "datasets", format="parquet", batch=files)
        for filename, report in reports.items():
            write_frame(report, qc_dir / filename, batch=files)
        files.publish()

    summary = reports["20b_baseline_lab_selection_summary.csv"]
    logger.info(
        "Patients spine=%d eligible=%d any_BTRIS=%d",
        len(patient_spine),
        wide["lab_baseline_eligible"].sum(),
        wide["has_any_btris_lab"].sum(),
    )
    for row in summary.itertuples():
        logger.info(
            "Feature %s coverage=%.1f%% rescue=%d conflicts=%d discordance=%d",
            row.baseline_feature,
            row.coverage_pct,
            row.n_postbaseline_rescue,
            row.n_same_day_conflicts,
            row.n_longitudinal_discordance,
        )
    evidence = reports["20b_core_input_evidence_qc.csv"].set_index("canonical_analyte")
    logger.info(
        "Core input interpretation evidence: SSA ref_high=%.1f%%; "
        "SSB ref_high=%.1f%%; RF ref_high=%.1f%%; C4 ref_low=%.1f%%; "
        "WBC ref_low=%.1f%%",
        evidence.at["anti_ro_ssa", "pct_reference_high_nonmissing"],
        evidence.at["anti_la_ssb", "pct_reference_high_nonmissing"],
        evidence.at["rheumatoid_factor", "pct_reference_high_nonmissing"],
        evidence.at["complement_c4", "pct_reference_low_nonmissing"],
        evidence.at["wbc", "pct_reference_low_nonmissing"],
    )
    return long, wide


def main() -> None:
    """Parse CLI paths and run the derivation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labs", type=Path, default=LAB_INPUT)
    parser.add_argument("--spine", type=Path, default=SPINE_INPUT)
    parser.add_argument("--long-output", type=Path, default=LONG_OUTPUT)
    parser.add_argument("--wide-output", type=Path, default=WIDE_OUTPUT)
    parser.add_argument("--qc-dir", type=Path, default=QC_DIR)
    args = parser.parse_args()
    run(args.labs, args.spine, args.long_output, args.wide_output, args.qc_dir)


if __name__ == "__main__":
    main()
