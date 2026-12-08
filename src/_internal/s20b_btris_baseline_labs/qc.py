"""Build baseline laboratory QC and enforce publication checks."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import pandas as pd

from .config import (
    ANA_STATUS_SOURCES,
    CORE_INPUT_EVIDENCE_MODES,
    DYNAMIC_SOURCES,
    FEATURES,
    LOW,
    NEGATIVE,
    NORMAL_HIGH,
    POSITIVE,
    STABLE_SOURCES,
    WIDE_NAMES,
)
from .derivation import _normalize_patient_id
from .interpretation import interpret_result, _norm
from .selection import derive_dynamic_feature, resolve_day


def _status_changed(left: pd.Series, right: pd.Series) -> pd.Series:
    return ~(left.astype("string").fillna("NA") == right.astype("string").fillna("NA"))


def _nonmissing(series: pd.Series) -> pd.Series:
    """Identify populated values, treating blank strings as missing."""
    return series.notna() & series.astype("string").str.strip().ne("").fillna(False)


def reference_evidence_mask(records: pd.DataFrame) -> pd.Series:
    """Identify bilateral, one-sided, or qualitative reference evidence."""
    index = records.index

    def populated(column: str) -> pd.Series:
        if column not in records:
            return pd.Series(False, index=index)
        return _nonmissing(records[column])

    parse_status = records.get(
        "reference_range_parse_status", pd.Series(pd.NA, index=index)
    ).astype("string")
    return (
        populated("reference_low")
        | populated("reference_high")
        | (populated("reference_operator") & populated("reference_bound"))
        | parse_status.eq("qualitative_reference").fillna(False)
    )


def _explicit_qualitative_mask(records: pd.DataFrame) -> pd.Series:
    """Identify explicitly interpretable result text without using ranges."""
    result = pd.Series(False, index=records.index)
    for column in ["result_text", "result_raw"]:
        if column not in records:
            continue
        normalized = records[column].map(_norm)
        result |= normalized.isin(POSITIVE | NEGATIVE | LOW | NORMAL_HIGH)
        result |= normalized.str.contains(r"\b(?:positive|negative)\b", regex=True)
    return result


def build_core_input_evidence_qc(labs: pd.DataFrame) -> pd.DataFrame:
    """Summarize evidence available to interpret core laboratory analytes.

    Parameters
    ----------
    labs : pd.DataFrame
        Step-20 long laboratory records. Patient-level values and dates are used
        only to calculate aggregate counts and are never included in the output.

    Returns
    -------
    pd.DataFrame
        One aggregate row per core canonical analyte, including availability
        counts, row percentages, and expected interpretation mode.
    """
    rows: list[dict[str, Any]] = []
    evidence_columns = [
        "result_raw",
        "result_numeric",
        "result_text",
        "reported_interpretation",
        "reference_low",
        "reference_high",
        "reference_operator",
        "reference_bound",
        "unit",
    ]
    for analyte, mode in CORE_INPUT_EVIDENCE_MODES.items():
        group = labs[labs["canonical_analyte"] == analyte]
        n_rows = len(group)
        populated = {column: _nonmissing(group[column]) for column in evidence_columns}
        counts = {column: int(mask.sum()) for column, mask in populated.items()}
        structured_reference = reference_evidence_mask(group)
        explicit_qualitative = _explicit_qualitative_mask(group)
        any_interpretation = (
            populated["reported_interpretation"]
            | explicit_qualitative
            | structured_reference
        )
        parse_status = group["reference_range_parse_status"].astype("string")
        reference_parseable = parse_status.isin(
            ["parsed_low_high", "parsed_one_sided", "qualitative_reference"]
        )
        if mode == "positive":
            numeric_without_evidence = (
                populated["result_numeric"]
                & ~structured_reference
                & ~populated["reported_interpretation"]
                & ~explicit_qualitative
            )
        else:
            numeric_without_evidence = (
                populated["result_numeric"]
                & ~structured_reference
                & ~populated["reported_interpretation"]
                & ~explicit_qualitative
            )
        row: dict[str, Any] = {
            "canonical_analyte": analyte,
            "expected_interpretation_mode": mode,
            "n_rows": n_rows,
            "n_patients": int(group["patient_id"].nunique(dropna=True)),
        }
        for column in evidence_columns:
            row[f"n_{column}_nonmissing"] = counts[column]
            row[f"pct_{column}_nonmissing"] = (
                counts[column] / n_rows * 100 if n_rows else 0.0
            )
        row.update(
            {
                "n_rows_with_any_interpretation_evidence": int(
                    any_interpretation.sum()
                ),
                "pct_rows_with_any_interpretation_evidence": (
                    any_interpretation.mean() * 100 if n_rows else 0.0
                ),
                "n_rows_numeric_but_no_reference_or_interpretation": int(
                    numeric_without_evidence.sum()
                ),
                "n_reference_range_parseable": int(reference_parseable.sum()),
                "pct_reference_range_parseable": (
                    reference_parseable.mean() * 100 if n_rows else 0.0
                ),
                "n_rows_with_structured_reference_evidence": int(
                    structured_reference.sum()
                ),
                "pct_rows_with_structured_reference_evidence": (
                    structured_reference.mean() * 100 if n_rows else 0.0
                ),
                "core_reference_evidence_missing": bool(
                    n_rows > 0 and not any_interpretation.any()
                ),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _ana_status(row: pd.Series) -> str:
    """Return the three-level status used only by the ANA conflict audit."""
    interpreted = interpret_result(row, "positive").interpreted_status
    if pd.isna(interpreted):
        return "uninterpretable"
    return "positive" if bool(interpreted) else "negative"


def classify_ana_conflict_group(records: pd.DataFrame) -> dict[str, bool]:
    """Classify one same-patient/day ANA status group without resolving it."""
    status = records[records["canonical_analyte"].isin(ANA_STATUS_SOURCES)].copy()
    sources = set(status["canonical_analyte"])
    values = set(status.apply(_ana_status, axis=1))
    order_ids = status.get("order_identifier", pd.Series(pd.NA, index=status.index))
    order_ids = order_ids[_nonmissing(order_ids)]
    specimens = status.get("specimen_datetime", pd.Series(pd.NaT, index=status.index))
    specimens = specimens[specimens.notna()]
    same_assay = len(sources) == 1 and len(status) > 1
    same_order = len(order_ids) == len(status) and order_ids.nunique() == 1
    same_specimen = len(specimens) == len(status) and specimens.nunique() == 1
    strong_specimen = same_order or (same_specimen and same_assay)
    return {
        "contains_traditional_ana": "ana_status" in sources,
        "contains_hep2_status": "ana_hep2_status" in sources,
        "contains_both_traditional_and_hep2": sources == ANA_STATUS_SOURCES,
        "same_order_identifier": same_order,
        "different_order_identifier": len(order_ids) > 1 and order_ids.nunique() > 1,
        "same_specimen_datetime": same_specimen,
        "different_specimen_datetime_same_day": (
            len(specimens) > 1 and specimens.nunique() > 1
        ),
        "all_same_canonical_analyte": len(sources) == 1,
        "mixed_canonical_analytes": len(sources) > 1,
        "contains_positive": "positive" in values,
        "contains_negative": "negative" in values,
        "contains_uninterpretable": "uninterpretable" in values,
        "positive_negative_pair": {"positive", "negative"}.issubset(values),
        "positive_uninterpretable_pair": {"positive", "uninterpretable"}.issubset(
            values
        ),
        "negative_uninterpretable_pair": {"negative", "uninterpretable"}.issubset(
            values
        ),
        "same_assay": same_assay,
        "different_assay": len(sources) > 1,
        "duplicate_conflict": same_assay and strong_specimen and len(values) > 1,
        "assay_discordance": len(sources) > 1 and len(values) > 1,
        "same_canonical_analyte_same_order_id": same_assay and same_order,
        "same_canonical_analyte_different_order_id": (
            same_assay and len(order_ids) > 1 and order_ids.nunique() > 1
        ),
        "multiple_interpretable_same_status": (
            len(status) > 1 and len(values) == 1 and "uninterpretable" not in values
        ),
    }


def build_ana_conflict_qc(labs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build aggregate ANA same-day conflict characterization reports."""
    status = labs[labs["canonical_analyte"].isin(ANA_STATUS_SOURCES)].copy()
    status["lab_calendar_date"] = pd.to_datetime(status["lab_date"]).dt.normalize()
    groups: list[tuple[tuple[Any, Any], pd.DataFrame, dict[str, bool]]] = []
    for key, group in status.groupby(["patient_id", "lab_calendar_date"], dropna=False):
        if len(group) < 2 or not resolve_day(group, "positive", ana=True)["conflict"]:
            continue
        groups.append((key, group, classify_ana_conflict_group(group)))
    total = len(groups)
    characteristics = []
    characteristic_names = (
        list(groups[0][2])
        if groups
        else [
            "contains_traditional_ana",
            "contains_hep2_status",
            "contains_both_traditional_and_hep2",
            "same_order_identifier",
            "different_order_identifier",
            "same_specimen_datetime",
            "different_specimen_datetime_same_day",
            "all_same_canonical_analyte",
            "mixed_canonical_analytes",
            "contains_positive",
            "contains_negative",
            "contains_uninterpretable",
            "positive_negative_pair",
            "positive_uninterpretable_pair",
            "negative_uninterpretable_pair",
            "same_assay",
            "different_assay",
            "duplicate_conflict",
            "assay_discordance",
            "same_canonical_analyte_same_order_id",
            "same_canonical_analyte_different_order_id",
            "multiple_interpretable_same_status",
        ]
    )
    for name in characteristic_names:
        matched = [(key, flags) for key, _, flags in groups if flags[name]]
        characteristics.append(
            {
                "characteristic": name,
                "n_conflict_groups": len(matched),
                "n_patients": len({key[0] for key, _ in matched}),
                "pct": len(matched) / total * 100 if total else 0.0,
            }
        )
    summary_map = {
        "traditional_ana_vs_hep2": "contains_both_traditional_and_hep2",
        "same_canonical_analyte_same_order_id": "same_canonical_analyte_same_order_id",
        "same_canonical_analyte_different_order_id": "same_canonical_analyte_different_order_id",
        "same_specimen_datetime": "same_specimen_datetime",
        "different_specimen_datetime_same_day": "different_specimen_datetime_same_day",
        "positive_vs_negative": "positive_negative_pair",
        "positive_vs_uninterpretable": "positive_uninterpretable_pair",
        "negative_vs_uninterpretable": "negative_uninterpretable_pair",
        "multiple_interpretable_same_status": "multiple_interpretable_same_status",
    }
    summary = []
    for conflict_type, flag in summary_map.items():
        matched = [(key, flags) for key, _, flags in groups if flags[flag]]
        summary.append(
            {
                "conflict_type": conflict_type,
                "n_conflict_groups": len(matched),
                "n_patients": len({key[0] for key, _ in matched}),
                "pct_of_all_ana_conflict_groups": (
                    len(matched) / total * 100 if total else 0.0
                ),
            }
        )
    classified_flags = set(summary_map.values())
    unclassified = [
        (key, flags)
        for key, _, flags in groups
        if not any(flags[name] for name in classified_flags)
    ]
    summary.append(
        {
            "conflict_type": "unclassified",
            "n_conflict_groups": len(unclassified),
            "n_patients": len({key[0] for key, _ in unclassified}),
            "pct_of_all_ana_conflict_groups": (
                len(unclassified) / total * 100 if total else 0.0
            ),
        }
    )
    source_counts: dict[tuple[str, str], list[Any]] = {}
    pair_counts: dict[tuple[str, str], list[Any]] = {}
    for key, group, flags in groups:
        sources = sorted(set(group["canonical_analyte"]))
        source_pairs = (
            combinations(sources, 2) if len(sources) > 1 else [(sources[0], sources[0])]
        )
        for pair in source_pairs:
            source_counts.setdefault(pair, []).append(key[0])
        status_order = {"positive": 0, "negative": 1, "uninterpretable": 2}
        values = sorted(set(group.apply(_ana_status, axis=1)), key=status_order.get)
        status_pair = (
            "_".join(values) if len(values) > 1 else f"{values[0]}_{values[0]}"
        )
        assay_class = "same_assay" if flags["same_assay"] else "different_assay"
        pair_counts.setdefault((status_pair, assay_class), []).append(key[0])
    source_pair = [
        {
            "source_a": a,
            "source_b": b,
            "n_conflict_groups": len(patients),
            "n_patients": len(set(patients)),
        }
        for (a, b), patients in source_counts.items()
    ]
    status_pair = [
        {
            "status_pair": pair,
            "assay_relationship": assay,
            "n_groups": len(patients),
            "n_patients": len(set(patients)),
        }
        for (pair, assay), patients in pair_counts.items()
    ]
    return {
        "20b_ana_conflict_summary_qc.csv": pd.DataFrame(summary),
        "20b_ana_conflict_characteristics_qc.csv": pd.DataFrame(characteristics),
        "20b_ana_conflict_source_pair_qc.csv": pd.DataFrame(
            source_pair,
            columns=["source_a", "source_b", "n_conflict_groups", "n_patients"],
        ),
        "20b_ana_status_pair_qc.csv": pd.DataFrame(
            status_pair,
            columns=["status_pair", "assay_relationship", "n_groups", "n_patients"],
        ),
    }


def _build_hard_qc(
    long: pd.DataFrame,
    wide: pd.DataFrame,
    mismatches: int,
    labs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build invariant checks for derived baseline laboratory statuses."""
    long = long.copy()
    for column in [
        "selected_reference_range_parse_status",
        "selected_result_operator",
        "selected_reference_low",
    ]:
        if column not in long:
            long[column] = pd.NA
    dynamic = long[long["baseline_feature"].isin(DYNAMIC_SOURCES)]
    stable = long[long["baseline_feature"].isin(STABLE_SOURCES)]
    one_sided_missed = 0
    if labs is not None:
        operator_and_bound = _nonmissing(labs["reference_operator"]) & _nonmissing(
            labs["reference_bound"]
        )
        missing_reference_evidence = ~reference_evidence_mask(labs)
        one_sided_missed = int((operator_and_bound & missing_reference_evidence).sum())
    hard = {
        "more_than_one_primary_per_patient_feature": int(
            long.duplicated(["patient_id", "baseline_feature"]).sum()
        ),
        "ineligible_patient_with_selected_primary": int(
            (
                ~long["lab_baseline_eligible"] & long["primary_baseline_status"].notna()
            ).sum()
        ),
        "baseline_mismatch_vs_spine": mismatches,
        "stable_primary_from_postbaseline_only": int(
            (
                long["baseline_feature"].isin(STABLE_SOURCES)
                & long["primary_baseline_status"].notna()
                & (long["n_interpretable_prebaseline_measurements"] == 0)
            ).sum()
        ),
        "stable_primary_positive_without_positive_prebaseline": int(
            (
                stable["primary_baseline_status"].eq(True)
                & stable["n_positive_prebaseline"].eq(0)
            ).sum()
        ),
        "stable_primary_negative_without_negative_prebaseline": int(
            (
                stable["primary_baseline_status"].eq(False)
                & stable["n_negative_prebaseline"].eq(0)
            ).sum()
        ),
        "stable_primary_negative_despite_positive_prebaseline": int(
            (
                stable["primary_baseline_status"].eq(False)
                & stable["n_positive_prebaseline"].gt(0)
            ).sum()
        ),
        "dynamic_prebaseline_older_than_365d": int(
            (
                (dynamic["days_from_clinical_baseline"] < -365)
                & dynamic["selected_lab_date"].notna()
            ).sum()
        ),
        "dynamic_rescue_after_30d": int(
            (
                dynamic["postbaseline_rescue"]
                & (dynamic["days_from_clinical_baseline"] > 30)
            ).sum()
        ),
        "dynamic_rescue_with_eligible_prebaseline": int(
            (
                dynamic["postbaseline_rescue"]
                & (dynamic["n_eligible_prebaseline_measurements"] > 0)
            ).sum()
        ),
        "conflict_with_nonmissing_primary": int(
            (long["same_day_conflict"] & long["result_interpretation"].notna()).sum()
        ),
        "ssa_from_ro52_ro60": int(
            (
                (long["baseline_feature"] == "anti_ro_ssa")
                & long["source_canonical_analyte"].isin(["anti_ro52", "anti_ro60"])
            ).sum()
        ),
        "ana_from_titer_pattern_only": int(
            (
                (long["baseline_feature"] == "ana")
                & long["source_canonical_analyte"].isin(
                    [
                        "ana_hep2_titer",
                        "ana_hep2_pattern",
                        "ana_hep2_cytoplasmic_pattern",
                    ]
                )
            ).sum()
        ),
        "cryoglobulinemia_from_ife_only": int(
            (
                (long["baseline_feature"] == "cryoglobulinemia")
                & (long["source_canonical_analyte"] == "cryoglobulins_ife")
            ).sum()
        ),
        "low_c4_without_evidence": int(
            (
                (long["baseline_feature"] == "low_c4")
                & long["primary_baseline_status"].notna()
                & ~long["interpretation_source"].isin(
                    [
                        "reported_interpretation",
                        "reference_range_exact_numeric",
                        "reference_range_censored",
                        "prespecified_cutoff",
                    ]
                )
            ).sum()
        ),
        "leukopenia_without_evidence": int(
            (
                (long["baseline_feature"] == "leukopenia")
                & long["primary_baseline_status"].notna()
                & ~long["interpretation_source"].isin(
                    [
                        "reported_interpretation",
                        "reference_range_exact_numeric",
                        "reference_range_censored",
                        "prespecified_cutoff",
                    ]
                )
            ).sum()
        ),
        "missing_uninterpretable_converted_to_negative": int(
            (
                long["baseline_feature"].isin(DYNAMIC_SOURCES)
                & long["interpretation_source"].eq("uninterpretable")
                & long["primary_baseline_status"].eq(False)
            ).sum()
        ),
        "reference_range_interpretation_without_parsed_range": int(
            (
                long["interpretation_source"].isin(
                    ["reference_range_exact_numeric", "reference_range_censored"]
                )
                & ~long["selected_reference_range_parse_status"].isin(
                    ["parsed_low_high", "parsed_one_sided"]
                )
            ).sum()
        ),
        "censored_result_forced_through_ambiguous_threshold": int(
            (
                long["selected_result_operator"].notna()
                & long["interpretation_source"].eq("reference_range_ambiguous")
                & long["primary_baseline_status"].notna()
            ).sum()
        ),
        "low_status_without_reference_low_or_explicit_interpretation": int(
            (
                long["baseline_feature"].isin(["low_c4", "leukopenia"])
                & long["primary_baseline_status"].notna()
                & long["selected_reference_low"].isna()
                & ~long["interpretation_source"].isin(
                    ["reported_interpretation", "raw_qualitative_result"]
                )
            ).sum()
        ),
        "positive_status_from_one_sided_range_without_decisive_relation": int(
            (
                long["primary_baseline_status"].eq(True)
                & long["selected_reference_range_parse_status"].eq("parsed_one_sided")
                & long["interpretation_source"].eq("reference_range_ambiguous")
            ).sum()
        ),
        "one_sided_reference_not_counted_as_evidence": one_sided_missed,
        "duplicate_patient_rows_wide": int(wide["patient_id"].duplicated().sum()),
    }
    return pd.DataFrame(
        [
            {
                "qc_rule": key,
                "n_violations": value,
                "status": "PASS" if value == 0 else "FAIL",
            }
            for key, value in hard.items()
        ]
    )


def build_qc(
    long: pd.DataFrame,
    wide: pd.DataFrame,
    labs: pd.DataFrame,
    spine: pd.DataFrame,
    mismatches: int,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Build selection, missingness, sensitivity, and hard-QC tables."""
    labs = labs.copy()
    labs["patient_id"] = _normalize_patient_id(labs["patient_id"])
    summaries, temporal, missingness, sensitivity = [], [], [], []
    for feature, group in long.groupby("baseline_feature", sort=False):
        selected = group["primary_baseline_status"].notna()
        measured = group["n_total_measurements"] > 0
        days = pd.to_numeric(
            group["days_from_clinical_baseline"], errors="coerce"
        ).dropna()
        summaries.append(
            {
                "baseline_feature": feature,
                "n_patients_total": len(group),
                "n_patients_eligible": int(group["lab_baseline_eligible"].sum()),
                "n_with_any_measurement": int(measured.sum()),
                "n_with_interpretable_measurement": int(
                    (group["n_interpretable_prebaseline_measurements"] > 0).sum()
                ),
                "n_with_primary_status": int(selected.sum()),
                "coverage_pct": selected.mean() * 100,
                "coverage_eligible_pct": (
                    selected[group["lab_baseline_eligible"]].mean() * 100
                    if group["lab_baseline_eligible"].any()
                    else 0.0
                ),
                "n_missing_eligible": int(
                    group["lab_baseline_eligible"].sum()
                    - selected[group["lab_baseline_eligible"]].sum()
                ),
                **{
                    f"n_{cat}": int((group["temporal_window_category"] == cat).sum())
                    for cat in [
                        "same_day",
                        "1_30d_pre",
                        "31_90d_pre",
                        "91_365d_pre",
                        "gt365d_pre",
                    ]
                },
                "n_postbaseline_rescue": int(group["postbaseline_rescue"].sum()),
                "median_days_from_baseline": days.median(),
                "q1_days_from_baseline": days.quantile(0.25),
                "q3_days_from_baseline": days.quantile(0.75),
                "n_same_day_conflicts": int(group["same_day_conflict"].sum()),
                "n_longitudinal_discordance": int(
                    group["longitudinal_discordance"].sum()
                ),
                "n_missing": int((~selected).sum()),
            }
        )
        counts = group["temporal_window_category"].value_counts(dropna=False)
        temporal.extend(
            {
                "baseline_feature": feature,
                "temporal_window_category": key,
                "n": int(value),
                "pct": value / len(group) * 100,
            }
            for key, value in counts.items()
        )
        eligible = group[group["lab_baseline_eligible"]]
        missingness.append(
            {
                "baseline_feature": feature,
                "n_eligible_patients": len(eligible),
                "n_tested": int((eligible["n_total_measurements"] > 0).sum()),
                "n_not_tested_or_not_available": int(
                    (eligible["n_total_measurements"] == 0).sum()
                ),
                "n_tested_but_uninterpretable": int(
                    (
                        (eligible["n_total_measurements"] > 0)
                        & eligible["primary_baseline_status"].isna()
                    ).sum()
                ),
                "n_selected": int(eligible["primary_baseline_status"].notna().sum()),
                "pct_selected": (
                    eligible["primary_baseline_status"].notna().mean() * 100
                    if len(eligible)
                    else 0
                ),
            }
        )
    valid = labs[labs["result_valid_for_analysis"].fillna(False).astype(bool)]
    for feature in DYNAMIC_SOURCES:
        alternative_rows = []
        no_rescue_rows = []
        for _, patient in spine.iterrows():
            patient_records = valid[valid["patient_id"] == patient["patient_id"]]
            has_labs = bool((labs["patient_id"] == patient["patient_id"]).any())
            alternative_rows.append(
                derive_dynamic_feature(
                    patient, patient_records, feature, has_labs, 90, True
                )
            )
            no_rescue_rows.append(
                derive_dynamic_feature(
                    patient, patient_records, feature, has_labs, 365, False
                )
            )
        primary = long[long["baseline_feature"] == feature][
            "primary_baseline_status"
        ].reset_index(drop=True)
        for analysis, rows in [
            ("dynamic_90d", alternative_rows),
            ("prebaseline_only", no_rescue_rows),
        ]:
            alt = pd.Series(
                [row["primary_baseline_status"] for row in rows], dtype="boolean"
            )
            sensitivity.append(
                {
                    "baseline_feature": feature,
                    "analysis": analysis,
                    "primary_n_available": int(primary.notna().sum()),
                    "sensitivity_n_available": int(alt.notna().sum()),
                    "n_status_changed": int(_status_changed(primary, alt).sum()),
                    "n_became_missing": int((primary.notna() & alt.isna()).sum()),
                }
            )
    for feature in STABLE_SOURCES:
        group = long[long["baseline_feature"] == feature]
        ever, closest = (
            group["primary_baseline_status"],
            group["closest_prebaseline_status"],
        )
        sensitivity.append(
            {
                "baseline_feature": feature,
                "analysis": "ever_vs_closest",
                "n_concordant": int(
                    (
                        ever.notna() & closest.notna() & ~_status_changed(ever, closest)
                    ).sum()
                ),
                "n_ever_positive_but_closest_negative": int(
                    (ever.fillna(False) & ~closest.fillna(True)).sum()
                ),
                "n_closest_positive": int(closest.fillna(False).sum()),
                "n_uninterpretable": int(closest.isna().sum()),
            }
        )
    hard_qc = _build_hard_qc(long, wide, mismatches, labs)
    core_input_evidence_qc = build_core_input_evidence_qc(labs)
    ana_conflict_reports = build_ana_conflict_qc(labs)
    interpretation = (
        long.groupby(["baseline_feature", "interpretation_source"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
    )
    interpretation["pct"] = (
        interpretation["n"]
        / interpretation.groupby("baseline_feature")["n"].transform("sum")
        * 100
    )
    audit_columns = [
        "patient_id",
        "lab_baseline_eligible",
        "has_any_btris_lab",
        *WIDE_NAMES.values(),
    ]
    audit = wide[audit_columns].copy()
    audit["n_core_features_available"] = (
        audit[list(WIDE_NAMES.values())].notna().sum(axis=1)
    )
    audit["n_core_features_missing"] = (
        len(FEATURES) - audit["n_core_features_available"]
    )
    reports = {
        "20b_baseline_lab_selection_summary.csv": pd.DataFrame(summaries),
        "20b_baseline_lab_temporal_distribution.csv": pd.DataFrame(temporal),
        "20b_baseline_lab_conflicts.csv": long[long["same_day_conflict"]],
        "20b_baseline_lab_postbaseline_rescue.csv": long[long["postbaseline_rescue"]][
            [
                "patient_id",
                "baseline_feature",
                "clinical_baseline_date",
                "selected_lab_date",
                "days_from_clinical_baseline",
                "selection_rule",
            ]
        ],
        "20b_baseline_lab_discordant_serology.csv": long[
            long["longitudinal_discordance"]
        ][
            [
                "patient_id",
                "baseline_feature",
                "ever_positive_prebaseline",
                "closest_prebaseline_status",
                "n_positive_prebaseline",
                "n_negative_prebaseline",
            ]
        ],
        "20b_baseline_lab_interpretation_qc.csv": interpretation,
        "20b_reference_range_interpretation_qc.csv": interpretation.copy(),
        "20b_baseline_lab_patient_audit.csv": audit,
        "20b_baseline_lab_missingness.csv": pd.DataFrame(missingness),
        "20b_baseline_lab_sensitivity_summary.csv": pd.DataFrame(sensitivity),
        "20b_baseline_lab_hard_qc.csv": hard_qc,
        "20b_core_input_evidence_qc.csv": core_input_evidence_qc,
    }
    reports.update(ana_conflict_reports)
    return reports, hard_qc
