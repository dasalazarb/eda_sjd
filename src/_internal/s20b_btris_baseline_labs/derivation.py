"""Validate inputs and derive patient baseline tables from selected evidence."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .config import FEATURES, REQUIRED_LAB_COLUMNS, STABLE_SOURCES, WIDE_NAMES
from .selection import derive_dynamic_feature, derive_stable_feature


def _normalize_patient_id(series: pd.Series) -> pd.Series:
    """Apply the step-20 patient identifier contract to a series.

    Step 20 writes normalized identifiers after removing common MRN separators
    and leading zeroes.  The episode spine remains authoritative but stores its
    original identifier representation, so its patient view must use the same
    key before it can be compared with the step-20 analytical table.
    """
    normalized = (
        series.astype("string")
        .str.strip()
        .str.replace(r"[-/\\\s]", "", regex=True)
        .str.replace(r"^0+", "", regex=True)
    )
    return normalized.mask(normalized.isin(["", "nan", "None"]))


def build_patient_baseline_frame(episode_spine: pd.DataFrame) -> pd.DataFrame:
    """Collapse an episode-level spine to coherent patient baseline metadata.

    Parameters
    ----------
    episode_spine : pd.DataFrame
        Clinical spine with one row per patient and clinical episode.

    Returns
    -------
    pd.DataFrame
        Exactly one row per patient after removing only fully equivalent
        patient-level baseline metadata.

    Raises
    ------
    ValueError
        If required columns are absent or one patient has conflicting baseline
        episode/date combinations.
    """
    required_spine = [
        "patient_id",
        "clinical_baseline_episode_id",
        "clinical_baseline_date",
    ]
    if missing_spine := set(required_spine) - set(episode_spine.columns):
        raise ValueError(f"Spine missing required columns: {sorted(missing_spine)}")

    patient_spine = episode_spine[required_spine].copy()
    patient_spine["patient_id"] = _normalize_patient_id(patient_spine["patient_id"])
    if patient_spine["patient_id"].isna().any():
        raise ValueError("Clinical episode spine contains missing patient identifiers")
    patient_spine["clinical_baseline_date"] = pd.to_datetime(
        patient_spine["clinical_baseline_date"], errors="coerce"
    )
    patient_spine = patient_spine.drop_duplicates()
    conflicts = patient_spine[patient_spine["patient_id"].duplicated(keep=False)]
    if not conflicts.empty:
        raise ValueError(
            "Clinical episode spine contains conflicting patient-level "
            "clinical baseline metadata"
        )
    return patient_spine.reset_index(drop=True)


def validate_inputs(labs: pd.DataFrame, patient_spine: pd.DataFrame) -> int:
    """Validate the lab schema and agreement with patient-level baselines."""
    missing = REQUIRED_LAB_COLUMNS - set(labs.columns)
    if missing:
        raise ValueError(f"Step 20 input missing required columns: {sorted(missing)}")
    required_spine = {
        "patient_id",
        "clinical_baseline_episode_id",
        "clinical_baseline_date",
    }
    if missing_spine := required_spine - set(patient_spine.columns):
        raise ValueError(f"Spine missing required columns: {sorted(missing_spine)}")
    if patient_spine["patient_id"].duplicated().any():
        raise ValueError("Patient baseline frame must contain one row per patient_id")
    lab_baselines = labs[
        ["patient_id", "clinical_baseline_episode_id", "clinical_baseline_date"]
    ].copy()
    lab_baselines["patient_id"] = _normalize_patient_id(lab_baselines["patient_id"])
    lab_baselines["clinical_baseline_date"] = pd.to_datetime(
        lab_baselines["clinical_baseline_date"], errors="coerce"
    )
    lab_baselines = lab_baselines.drop_duplicates()
    conflicting_labs = lab_baselines[lab_baselines["patient_id"].duplicated(keep=False)]
    if not conflicting_labs.empty:
        return int(conflicting_labs["patient_id"].nunique(dropna=False))

    check = lab_baselines.merge(
        patient_spine[list(required_spine)],
        on="patient_id",
        how="left",
        suffixes=("_lab", "_spine"),
    )
    dates_equal = pd.to_datetime(check["clinical_baseline_date_lab"]).eq(
        pd.to_datetime(check["clinical_baseline_date_spine"])
    ) | (
        check["clinical_baseline_date_lab"].isna()
        & check["clinical_baseline_date_spine"].isna()
    )
    ids_equal = check["clinical_baseline_episode_id_lab"].astype("string").eq(
        check["clinical_baseline_episode_id_spine"].astype("string")
    ) | (
        check["clinical_baseline_episode_id_lab"].isna()
        & check["clinical_baseline_episode_id_spine"].isna()
    )
    return int(check.loc[~dates_equal | ~ids_equal, "patient_id"].nunique(dropna=False))


def derive_long(labs: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """Build one explicit row per patient and core feature."""
    work = labs.copy()
    work["patient_id"] = _normalize_patient_id(work["patient_id"])
    for column in ["lab_date", "clinical_baseline_date", "specimen_datetime"]:
        if column in work:
            work[column] = pd.to_datetime(work[column], errors="coerce")
    valid = work[work["result_valid_for_analysis"].fillna(False).astype(bool)]
    rows: list[dict[str, Any]] = []
    patients_with_labs = set(work["patient_id"])
    for _, patient in spine.iterrows():
        patient_records = valid[valid["patient_id"] == patient["patient_id"]]
        has_labs = patient["patient_id"] in patients_with_labs
        for feature in FEATURES:
            if feature in STABLE_SOURCES:
                rows.append(
                    derive_stable_feature(patient, patient_records, feature, has_labs)
                )
            else:
                rows.append(
                    derive_dynamic_feature(patient, patient_records, feature, has_labs)
                )
    result = pd.DataFrame(rows)
    for column in [
        "primary_baseline_status",
        "ever_positive_prebaseline",
        "ever_abnormal_prebaseline",
        "closest_prebaseline_status",
        "postbaseline_90d_sensitivity_status",
    ]:
        result[column] = result[column].astype("boolean")
    return result


def derive_wide(long: pd.DataFrame, spine: pd.DataFrame) -> pd.DataFrame:
    """Build the patient-level core table with required provenance."""
    base_columns = [
        "patient_id",
        "clinical_baseline_episode_id",
        "clinical_baseline_date",
        "lab_baseline_eligible",
        "lab_baseline_exclusion_reason",
        "has_any_btris_lab",
    ]
    wide = long[long["baseline_feature"] == FEATURES[0]][base_columns].copy()
    provenance = {
        "selected_lab_date": "measurement_date",
        "days_from_clinical_baseline": "days_from_clinical_baseline",
        "temporal_window_category": "temporal_window_category",
        "selection_rule": "selection_rule",
        "interpretation_source": "interpretation_source",
        "n_prebaseline_measurements": "n_prebaseline_measurements",
        "n_total_measurements": "n_total_measurements",
        "same_day_conflict": "conflict_flag",
        "postbaseline_rescue": "postbaseline_rescue",
    }
    for feature in FEATURES:
        prefix = {
            "anti_ro_ssa": "ssa",
            "anti_la_ssb": "ssb",
            "rheumatoid_factor": "rf",
        }.get(feature, feature)
        subset = long[long["baseline_feature"] == feature].set_index("patient_id")
        wide[WIDE_NAMES[feature]] = wide["patient_id"].map(
            subset["primary_baseline_status"]
        )
        for source, suffix in provenance.items():
            wide[f"{prefix}_{suffix}"] = wide["patient_id"].map(subset[source])
        if feature in STABLE_SOURCES:
            wide[f"{prefix}_ever_positive_prebaseline"] = wide["patient_id"].map(
                subset["ever_positive_prebaseline"]
            )
            wide[f"{prefix}_closest_prebaseline_status"] = wide["patient_id"].map(
                subset["closest_prebaseline_status"]
            )
            wide[f"{prefix}_longitudinal_discordance"] = wide["patient_id"].map(
                subset["longitudinal_discordance"]
            )
    if (
        len(wide) != spine["patient_id"].nunique()
        or wide["patient_id"].duplicated().any()
    ):
        raise ValueError(
            "Wide output does not contain exactly one row per spine patient"
        )
    return wide
