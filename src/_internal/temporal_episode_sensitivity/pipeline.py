"""Run canonical producers on isolated experimental inputs."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from io import StringIO
from pathlib import Path

import pandas as pd

from common import ANALYTIC_DIR, BASELINE_COMPARISON_PATH, INTERMEDIATE_DIR, EPISODE_CONFLICT_PATH, QC_DIR

KEY = ["patient_id", "clinical_episode_id"]
ESSDAI = "essdai__essdai_total_score"
WINDOWS = (14, 30, 60, 90, 120, 180)
COOBSERVATION = WINDOWS[:4]
MAP_FIELDS = [
    "row_id_raw", "patient_id", "clinical_episode_id", "assignment_rule", "merge_stage",
    "interval_name", "collection_date", "manual_review_required", "manual_review_reason",
]
SPINE_PATH = ANALYTIC_DIR / "clinical_episode_spine_sjd.parquet"
VISITS_PATH = ANALYTIC_DIR / "visits_long.parquet"
LAB_ROOT = INTERMEDIATE_DIR / "BTRIS"
LAB_REFERENCE = LAB_ROOT / "20_lab_order_cluster_reference.csv"
LAB_PUBLICATION = ANALYTIC_DIR / "BTRIS" / "20_btris_lab_records_long.parquet"


def reference_paths() -> dict[str, Path]:
    """Resolve the published artifacts used for snapshot comparisons."""
    return {
        "visits": VISITS_PATH,
        "row_map": INTERMEDIATE_DIR / "clinical_episode_row_map.parquet",
        "manifest": ANALYTIC_DIR / "clinical_episode_manifest.parquet",
        "collapse": ANALYTIC_DIR / "visits_long_collapsed_by_clinical_episode_codebook_not_clean.parquet",
        "final": ANALYTIC_DIR / "visits_long_collapsed_by_clinical_episode_codebook_corrected.parquet",
        "conflicts": EPISODE_CONFLICT_PATH,
        "baseline": BASELINE_COMPARISON_PATH,
        "essdai_log": QC_DIR / "09d_finalize_clinical_episode_dataset" / "09d_essdai_resolution_log.csv",
        "sjd_spine": SPINE_PATH,
        "all_spine": ANALYTIC_DIR / "clinical_episode_spine_all.parquet",
        "lab_reference": LAB_REFERENCE,
        "labs": LAB_PUBLICATION,
        **{
            name: ANALYTIC_DIR / "BTRIS" / f"20b_{name}.parquet"
            for name in ("baseline_lab_selected_long", "baseline_labs_patient_level")
        },
        **{f"btris/{path.relative_to(LAB_ROOT)}": path for path in sorted(LAB_ROOT.rglob("Lab*.csv"))},
    }


@dataclass
class Episodes:
    """Products and QC evidence for one isolated reconstruction."""

    row_map: pd.DataFrame
    manifest: pd.DataFrame
    spine: pd.DataFrame
    sjd: pd.DataFrame
    essdai_log: pd.DataFrame
    qc: dict[str, int]


class ClinicalPipeline:
    """Hold the immutable preparation shared across all seven reconstructions."""

    def __init__(self, raw: pd.DataFrame) -> None:
        self.map = import_module("08c_build_clinical_episode_map")
        self.collapse = import_module("09c_clinical_episode_collapse")
        self.finalize = import_module("09d_finalize_clinical_episode_dataset")
        self.baseline = import_module("10_clinical_baseline_qc")
        self.spine = import_module("11_build_clinical_episode_spine")
        self.raw = raw
        self.source, provenance = self.map.prepare_visits(raw)
        self.flagged = self.map.add_presence_flags(self.source)
        self.units = self.map.build_atomic_activity_units(self.flagged, provenance)

    def run(
        self, window: int | None, work: Path, *, check_reference: bool = False,
    ) -> Episodes:
        assigned = self.map.assign_episodes(
            self.units, include_pair_records=False, max_episode_span_days=window,
        )
        rows = self.map.propagate_episode_assignments(self.flagged, assigned)
        rows.attrs = {}
        unassigned, multiplied = self.map.validate_final_assignments(self.source, rows)
        if unassigned or multiplied:
            raise ValueError("Assignment failed exact source coverage")
        manifest = self.map.build_manifest(rows)
        row_map = rows[MAP_FIELDS + [name for name in ("source_protocol", "anchor_rule") if name in rows]]
        qc = {"source_rows_unassigned": unassigned, "source_rows_multiplied": multiplied}
        source_calendar = self.source.set_index("row_id_raw")["collection_date"]
        mapped_calendar = row_map.set_index("row_id_raw")["collection_date"].reindex(source_calendar.index)
        if not mapped_calendar.equals(source_calendar):
            raise ValueError("Reconstruction changed source dates")
        lookup = row_map.merge(
            manifest[KEY + ["clinical_anchor_date", "clinical_visit", "episode_span_days"]],
            on=KEY, validate="many_to_one", how="left", indicator=True,
        )
        if not lookup["_merge"].eq("both").all() or len(lookup) != len(self.raw):
            raise ValueError("At least one source row lacks an episode manifest")
        if window is not None:
            relative = (lookup["collection_date"] - lookup["clinical_anchor_date"]).dt.days
            violations = lookup["clinical_visit"] & (
                relative.isna() | relative.abs().gt(window).fillna(False)
                | lookup["episode_span_days"].gt(window).fillna(False)
            )
            qc["bounded_clinical_source_row_violations"] = int(violations.sum())
            if violations.any():
                raise ValueError("Bounded clinical episode has missing or out-of-window source dates")

        patient, _ = self.collapse.validate_inputs(self.raw, row_map, manifest)
        joined = self.collapse.join_assignments(self.raw, row_map, patient)
        collapsed, conflicts = self.collapse.collapse_episodes(joined, manifest)
        del joined
        before = self.collapse.make_parquet_compatible(
            self.collapse.merge_ans_columns(self.collapse.add_manifest(collapsed, manifest))
        )
        del collapsed
        self.collapse.hard_qc(before, manifest)
        if check_reference:
            qc.update(compare("row_map", row_map, ["row_id_raw"]))
            qc.update(compare("manifest", manifest, KEY))
            qc.update(compare("collapse", before, KEY, check_columns=True))
            qc.update(compare("conflicts", conflicts, KEY + ["variable"], ordered=False))
        map_path, conflicts_path = work / "row_map.parquet", work / "conflicts.csv"
        row_map.to_parquet(map_path, index=False)
        conflicts.to_csv(conflicts_path, index=False)
        sources = self.finalize.load_sources(VISITS_PATH, map_path)
        if len(sources) != len(self.raw):
            raise ValueError("09d source join lost source rows")
        after, log, review, essdai_log = self.finalize.finalize(
            before, sources, pd.read_csv(conflicts_path),
        )
        self.finalize.hard_qc(before, after)
        self.finalize.validate_analytical_pipes(after)
        del sources, before
        final = self.finalize.parquet_compatible(self.finalize.strip_processing_metadata(after))
        del after
        # Run the baseline and spine producers against the same representation
        # used by their published Parquet inputs.
        final_path = work / "final.parquet"
        final.to_parquet(final_path, index=False)
        final = pd.read_parquet(final_path)
        dated = final.loc[final["episode_start_date"].notna()]
        qc["undated_episodes_outside_spine"] = len(final) - len(dated)
        if final.loc[final["episode_start_date"].isna(), "clinical_visit"].any() and window is not None:
            raise ValueError("An undated assignment was promoted to a clinical episode")
        baseline = self.baseline.build_comparison(dated)
        self.baseline.hard_qc(dated, baseline)
        if check_reference:
            qc.update(compare("final", final, KEY, check_columns=True))
            qc.update(compare("essdai_log", essdai_log, KEY + ["canonical_variable"]))
            qc.update(compare("baseline", baseline, ["patient_id"], check_columns=True))
        baseline_csv = pd.read_csv(
            StringIO(baseline.to_csv(index=False)),
            dtype={"patient_id": str, "clinical_baseline_episode_id": str,
                   "original_clinical_baseline_episode_id": str},
        )
        all_spine, sjd = self.spine.build_spines(dated, baseline_csv)
        if check_reference:
            qc.update(compare("sjd_spine", sjd, KEY, check_columns=True))
            qc.update(compare("all_spine", all_spine, KEY, check_columns=True))
        for frame in (all_spine, sjd):
            frame["clinical_baseline_date"] = pd.to_datetime(frame["clinical_baseline_date"], errors="coerce")
        qc.update(
            collapse_conflicts=len(conflicts), finalization_events=len(log),
            finalization_resolved=int(log["resolution_status"].eq("resolved").sum()),
            finalization_unresolved=int(log["resolution_status"].eq("unresolved").sum()),
            finalization_preserved_multiple=int(log["resolution_status"].eq("preserved_multiple_values").sum()),
            finalization_review=len(review),
        )
        return Episodes(row_map, manifest, all_spine, sjd, essdai_log, qc)


def _text(frame: pd.DataFrame) -> pd.DataFrame:
    # Producers store PRN fields as strings or numbers depending on the
    # round-trip. Missing tokens serialized by CSV have the same meaning here.
    return frame.astype("string").fillna("<missing>")


def compare(
    name: str, actual: pd.DataFrame, keys: list[str], *, check_columns: bool = False,
    ordered: bool = True,
) -> dict[str, int]:
    """Compare by key and content while ignoring physical column order."""
    path = reference_paths()[name]
    if not path.is_file():
        return {f"reference_{name}_missing": 1}
    if path.suffix == ".parquet":
        expected = pd.read_parquet(path)
    else:
        actual = pd.read_csv(StringIO(actual.to_csv(index=False)), dtype=str, keep_default_na=False)
        expected = pd.read_csv(path, dtype=str, keep_default_na=False)
    return compare_frames(name, actual, expected, keys, check_columns=check_columns, ordered=ordered)


def compare_frames(
    name: str, actual: pd.DataFrame, expected: pd.DataFrame, keys: list[str], *,
    check_columns: bool = False, ordered: bool = True,
) -> dict[str, int]:
    """Count snapshot discrepancies without returning patient-level values."""
    cols = [column for column in expected if column in actual]
    prefix = f"reference_{name}"
    if not set(keys).issubset(cols):
        return {f"{prefix}_missing_keys": 1}
    columns_differ = len(set(actual) ^ set(expected)) if check_columns else 0
    actual, expected = _text(actual[cols]), _text(expected[cols])
    if not ordered:
        # Compare as multisets for conflict/record logs that can repeat keys.
        left = actual.value_counts()
        right = expected.value_counts()
        differences = int(left.sub(right, fill_value=0).abs().sum())
        return {f"{prefix}_rows_differ": differences, f"{prefix}_columns_differ": columns_differ}
    actual, expected = actual.set_index(keys), expected.set_index(keys)
    if not actual.index.is_unique or not expected.index.is_unique:
        return {f"{prefix}_duplicate_keys": 1}
    common = expected.index.intersection(actual.index)
    differing = int(actual.loc[common].ne(expected.loc[common]).any(axis=1).sum())
    return {
        f"{prefix}_keys_differ": len(actual.index.symmetric_difference(expected.index)),
        f"{prefix}_rows_differ": differing,
        f"{prefix}_columns_differ": columns_differ,
    }


class LaboratoryPipeline:
    """Reuse step 20 inputs and rematch them independently to each fixed spine."""

    def __init__(self) -> None:
        self.match = import_module("20_btris_visit_date_match_report")
        self.baseline = import_module("20b_btris_baseline_labs")
        reference = self.match.load_reference(LAB_REFERENCE)
        source, _, _ = self.match._read_lab_files(LAB_ROOT)
        self.annotated = self.match.annotate_expected_pairs(source, reference)
        self.catalog = tuple(sorted(reference["canonical_analyte"].dropna().astype(str).unique()))
        if not self.catalog:
            raise ValueError("The canonical BTRIS reference contains no analytic analytes")
        self.reference_qc = self.check_snapshot()

    def check_snapshot(self) -> dict[str, int]:
        if not LAB_PUBLICATION.is_file():
            return {"reference_labs_missing": 1}
        fields = [
            "patient_id", "source_protocol", "order_name_original", "cluster_name_original",
            "lab_date", "lab_date_primary_source", "lab_date_is_fallback",
            "result_raw", "result_numeric_exact", "result_operator", "result_status",
            "unit", "reference_range_raw", "reference_low", "reference_high",
            "reported_interpretation", "canonical_analyte", "result_valid_for_analysis",
        ]
        published = pd.read_parquet(LAB_PUBLICATION)
        return compare_frames("labs", self.annotated[fields], published[fields], fields[:4], ordered=False)

    def run(
        self, spine: pd.DataFrame, work: Path, *, check_reference: bool = False,
    ) -> dict[str, int]:
        matched, ambiguous = self.match.attach_clinical_context(self.annotated, spine)
        matched = self.match.recover_optional_episode_labs(matched, spine)
        linked = matched["matched_clinical_episode_id"].dropna()
        if not linked.isin(spine["clinical_episode_id"]).all():
            raise ValueError("Step 20 selected an episode outside the fixed spine")
        patient_spine = self.baseline.build_patient_baseline_frame(spine)
        mismatches = self.baseline.validate_inputs(matched, patient_spine)
        long = self.baseline.derive_long(matched, patient_spine)
        wide = self.baseline.derive_wide(long, patient_spine)
        _, hard_qc = self.baseline.build_qc(long, wide, matched, patient_spine, mismatches)
        if hard_qc["n_violations"].sum():
            raise ValueError("Step 20b baseline lab QC failed")
        fields = list(dict.fromkeys(self.match.OUTPUT_COLUMNS + list(self.match.PRESERVED_METADATA)))
        matched[[column for column in fields if column in matched]].to_parquet(
            work / "matched_labs.parquet", index=False,
        )
        wide.to_parquet(work / "baseline_labs.parquet", index=False)
        qc = {
            "lab_source_records": len(matched), "lab_matched_records": len(linked),
            "lab_matching_ambiguous": len(ambiguous), "lab_baseline_features": len(long),
        }
        if check_reference:
            for name, actual, keys in (
                ("baseline_lab_selected_long", long, ["patient_id", "baseline_feature"]),
                ("baseline_labs_patient_level", wide, ["patient_id"]),
            ):
                path = reference_paths()[name]
                if path.is_file():
                    old = pd.read_parquet(path)
                    old = old.loc[old["patient_id"].isin(wide["patient_id"])]
                    qc.update(compare_frames(name, actual, old, keys))
                else:
                    qc[f"reference_{name}_missing"] = 1
        return qc
