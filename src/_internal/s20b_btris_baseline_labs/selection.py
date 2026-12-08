"""Select stable and dynamic laboratory evidence around clinical baseline."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from .config import DYNAMIC_SOURCES, FINAL, STABLE_SOURCES
from .interpretation import (
    _all_same_identity,
    interpret_result,
    _norm,
    _result_signature,
    _same_identity,
)


def temporal_window(days: Any, stable: bool = False) -> str:
    """Return the inclusive methodological time-window category."""
    if pd.isna(days):
        return "missing"
    day = int(days)
    if day == 0:
        return "same_day"
    if -30 <= day <= -1:
        return "1_30d_pre"
    if -90 <= day <= -31:
        return "31_90d_pre"
    if -365 <= day <= -91:
        return "91_365d_pre"
    if stable and day < -365:
        return "gt365d_pre"
    if 1 <= day <= 30:
        return "1_30d_post_rescue"
    if stable and 31 <= day <= 90:
        return "1_90d_post_sensitivity"
    return "missing"


def resolve_day(records: pd.DataFrame, kind: str, ana: bool = False) -> dict[str, Any]:
    """Resolve equivalent, preliminary/final, or conflicting same-day rows."""
    if records.empty:
        return {
            "row": None,
            "conflict": False,
            "deduplicated": False,
            "selected_final": False,
            "source_priority": False,
            "provenance": "[]",
        }
    work = records.copy()
    provenance = sorted(
        work.get("observation_identifier", work.index.to_series()).astype(str).tolist()
    )
    signatures = work.apply(lambda row: _result_signature(row, kind), axis=1)
    if signatures.nunique(dropna=False) == 1:
        sort_columns = [
            column
            for column in [
                "order_identifier",
                "specimen_datetime",
                "assay",
                "order_name_original",
                "cluster_name_original",
                "observation_identifier",
            ]
            if column in work
        ]
        chosen = (
            work.sort_values(by=sort_columns, kind="stable") if sort_columns else work
        )
        return {
            "row": chosen.iloc[0],
            "conflict": False,
            "deduplicated": len(work) > 1 and _all_same_identity(work),
            "selected_final": False,
            "source_priority": False,
            "provenance": json.dumps(provenance),
        }
    statuses = work["result_status"].map(_norm)
    final = work[statuses.isin(FINAL)]
    if len(final) == 1 and all(
        _same_identity(final.iloc[0], row)
        for _, row in work[~work.index.isin(final.index)].iterrows()
    ):
        return {
            "row": final.iloc[0],
            "conflict": False,
            "deduplicated": False,
            "selected_final": True,
            "source_priority": False,
            "provenance": json.dumps(provenance),
        }
    if (
        ana
        and len(work) == 2
        and set(work["canonical_analyte"]) == {"ana_status", "ana_hep2_status"}
    ):
        a, b = work.iloc[0], work.iloc[1]
        if _same_identity(a, b):
            selected = work[work["canonical_analyte"] == "ana_hep2_status"].iloc[0]
            return {
                "row": selected,
                "conflict": False,
                "deduplicated": True,
                "selected_final": False,
                "source_priority": True,
                "provenance": json.dumps(provenance),
            }
    return {
        "row": None,
        "conflict": True,
        "deduplicated": False,
        "selected_final": False,
        "source_priority": False,
        "provenance": json.dumps(provenance),
    }


def _blank(patient: pd.Series, feature: str, has_labs: bool) -> dict[str, Any]:
    eligible = pd.notna(patient["clinical_baseline_date"])
    return {
        "patient_id": patient["patient_id"],
        "clinical_baseline_episode_id": patient["clinical_baseline_episode_id"],
        "clinical_baseline_date": patient["clinical_baseline_date"],
        "lab_baseline_eligible": bool(eligible),
        "lab_baseline_exclusion_reason": pd.NA if eligible else "no_clinical_baseline",
        "has_any_btris_lab": bool(has_labs),
        "baseline_feature": feature,
        "source_canonical_analyte": pd.NA,
        "source_order_name": pd.NA,
        "source_cluster_name": pd.NA,
        "primary_baseline_status": pd.NA,
        "selected_result_raw": pd.NA,
        "selected_result_numeric": pd.NA,
        "selected_result_text": pd.NA,
        "selected_unit": pd.NA,
        "selected_lab_date": pd.NaT,
        "days_from_clinical_baseline": pd.NA,
        "temporal_window_category": "missing",
        "selection_rule": "none",
        "interpretation_source": "uninterpretable",
        "result_interpretation": pd.NA,
        "interpretation_qc": "not_tested_or_not_available",
        "reference_low": pd.NA,
        "reference_high": pd.NA,
        "selected_reference_range_raw": pd.NA,
        "selected_reference_low": pd.NA,
        "selected_reference_high": pd.NA,
        "selected_reference_operator": pd.NA,
        "selected_reference_bound": pd.NA,
        "selected_reference_range_parse_status": pd.NA,
        "selected_result_operator": pd.NA,
        "selected_result_numeric_bound": pd.NA,
        "n_prebaseline_measurements": 0,
        "n_eligible_prebaseline_measurements": 0,
        "n_interpretable_prebaseline_measurements": 0,
        "n_postbaseline_measurements": 0,
        "n_total_measurements": 0,
        "n_positive_prebaseline": 0,
        "n_negative_prebaseline": 0,
        "ever_positive_prebaseline": pd.NA,
        "ever_abnormal_prebaseline": pd.NA,
        "same_day_conflict": False,
        "longitudinal_discordance": False,
        "postbaseline_rescue": False,
        "deduplicate_same_specimen": False,
        "selected_from_final_verified": False,
        "source_row_ids": "[]",
        "closest_prebaseline_status": pd.NA,
        "closest_prebaseline_value": pd.NA,
        "closest_prebaseline_date": pd.NaT,
        "postbaseline_90d_sensitivity_status": pd.NA,
        "postbaseline_90d_sensitivity_date": pd.NaT,
        "qc_status": "not_tested_or_not_available",
    }


def _populate_selected(
    out: dict[str, Any], resolved: dict[str, Any], kind: str, stable: bool
) -> None:
    row = resolved["row"]
    out["same_day_conflict"] = resolved["conflict"]
    out["deduplicate_same_specimen"] = resolved["deduplicated"]
    out["selected_from_final_verified"] = resolved["selected_final"]
    out["source_row_ids"] = resolved["provenance"]
    out["ana_source_priority_used"] = resolved["source_priority"]
    if row is None:
        if resolved["conflict"]:
            out["qc_status"] = "same_day_unresolved_conflict"
        return
    interpreted = interpret_result(row, kind)
    out.update(
        {
            "source_canonical_analyte": row["canonical_analyte"],
            "source_order_name": row["order_name_original"],
            "source_cluster_name": row["cluster_name_original"],
            "selected_result_raw": row["result_raw"],
            "selected_result_numeric": row["result_numeric"],
            "selected_result_text": row["result_text"],
            "selected_unit": row["unit"],
            "selected_lab_date": row["lab_date"],
            "days_from_clinical_baseline": row["days_from_clinical_baseline"],
            "temporal_window_category": temporal_window(
                row["days_from_clinical_baseline"], stable
            ),
            "interpretation_source": interpreted.interpretation_source,
            "result_interpretation": interpreted.interpreted_status,
            "interpretation_qc": interpreted.interpretation_qc,
            "reference_low": row["reference_low"],
            "reference_high": row["reference_high"],
            "selected_reference_range_raw": row.get("reference_range_raw", pd.NA),
            "selected_reference_low": row.get("reference_low", pd.NA),
            "selected_reference_high": row.get("reference_high", pd.NA),
            "selected_reference_operator": row.get("reference_operator", pd.NA),
            "selected_reference_bound": row.get("reference_bound", pd.NA),
            "selected_reference_range_parse_status": row.get(
                "reference_range_parse_status", pd.NA
            ),
            "selected_result_operator": row.get("result_operator", pd.NA),
            "selected_result_numeric_bound": row.get("result_numeric_bound", pd.NA),
            "qc_status": (
                "selected_interpretable"
                if pd.notna(interpreted.interpreted_status)
                else "selected_but_uninterpretable"
            ),
        }
    )


def derive_stable_feature(
    patient: pd.Series, records: pd.DataFrame, feature: str, has_labs: bool
) -> dict[str, Any]:
    """Derive historical and closest stable-serology concepts separately."""
    out = _blank(patient, feature, has_labs)
    if not out["lab_baseline_eligible"]:
        out["qc_status"] = "no_clinical_baseline"
        return out
    source = records[records["canonical_analyte"].isin(STABLE_SOURCES[feature])].copy()
    pre = source[source["days_from_clinical_baseline"] <= 0]
    post = source[source["days_from_clinical_baseline"].between(1, 90)]
    pre_interpretations = pre.apply(
        lambda r: interpret_result(r, "positive").interpreted_status, axis=1
    )
    interpretable = pre_interpretations.notna()
    positives = int((pre_interpretations == True).sum())  # noqa: E712
    negatives = int((pre_interpretations == False).sum())  # noqa: E712
    out.update(
        {
            "n_prebaseline_measurements": len(pre),
            "n_interpretable_prebaseline_measurements": int(interpretable.sum()),
            "n_postbaseline_measurements": len(
                source[source["days_from_clinical_baseline"] > 0]
            ),
            "n_total_measurements": len(source),
            "n_positive_prebaseline": positives,
            "n_negative_prebaseline": negatives,
            "ever_positive_prebaseline": (
                True if positives else (False if negatives else pd.NA)
            ),
            "longitudinal_discordance": bool(positives and negatives),
            "selection_rule": "ever_positive_on_or_before_baseline",
        }
    )
    out["primary_baseline_status"] = out["ever_positive_prebaseline"]
    if not pre.empty:
        nearest_day = pre["days_from_clinical_baseline"].max()
        resolved = resolve_day(
            pre[pre["days_from_clinical_baseline"] == nearest_day],
            "positive",
            feature == "ana",
        )
        _populate_selected(out, resolved, "positive", True)
        if resolved["row"] is not None:
            out["closest_prebaseline_status"] = out["result_interpretation"]
            out["closest_prebaseline_value"] = out["selected_result_numeric"]
            out["closest_prebaseline_date"] = out["selected_lab_date"]
            if (
                feature == "ana"
                and resolved["row"]["canonical_analyte"] == "ana_hep2_status"
            ):
                _attach_ana_components(out, resolved["row"], records)
    if not interpretable.any() and not post.empty:
        nearest_day = post["days_from_clinical_baseline"].min()
        sensitivity = resolve_day(
            post[post["days_from_clinical_baseline"] == nearest_day],
            "positive",
            feature == "ana",
        )
        if sensitivity["row"] is not None:
            value = interpret_result(sensitivity["row"], "positive").interpreted_status
            out["postbaseline_90d_sensitivity_status"] = value
            out["postbaseline_90d_sensitivity_date"] = sensitivity["row"]["lab_date"]
    if source.empty:
        out["qc_status"] = "not_tested_or_not_available"
    return out


def _attach_ana_components(
    out: dict[str, Any], status_row: pd.Series, records: pd.DataFrame
) -> None:
    """Attach unique HEp-2 components without using them to infer ANA status."""
    component_names = {
        "ana_hep2_titer": "ana_selected_titer",
        "ana_hep2_pattern": "ana_selected_pattern",
        "ana_hep2_cytoplasmic_pattern": "ana_selected_cytoplasmic_pattern",
    }
    out["ana_component_ambiguity"] = False
    for analyte, output_name in component_names.items():
        candidates = records[
            (records["canonical_analyte"] == analyte)
            & (records["lab_date"] == status_row["lab_date"])
        ]
        identity_matches = candidates[
            candidates.apply(lambda row: _same_identity(status_row, row), axis=1)
        ]
        if len(identity_matches) == 1:
            candidates = identity_matches
        elif identity_matches.empty:
            candidates = candidates[
                candidates["order_name_original"] == status_row["order_name_original"]
            ]
        if len(candidates) == 1:
            component = candidates.iloc[0]
            value = component["result_text"]
            if pd.isna(value):
                value = component["result_raw"]
            if pd.isna(value):
                value = component["result_numeric"]
            out[output_name] = value
        elif len(candidates) > 1:
            out["ana_component_ambiguity"] = True


def derive_dynamic_feature(
    patient: pd.Series,
    records: pd.DataFrame,
    feature: str,
    has_labs: bool,
    pre_days: int = 365,
    allow_rescue: bool = True,
) -> dict[str, Any]:
    """Select a directional dynamic result and interpret it conservatively."""
    out = _blank(patient, feature, has_labs)
    if not out["lab_baseline_eligible"]:
        out["qc_status"] = "no_clinical_baseline"
        return out
    source = records[records["canonical_analyte"] == DYNAMIC_SOURCES[feature]].copy()
    kind = "positive" if feature == "cryoglobulinemia" else "low"
    all_pre = source[source["days_from_clinical_baseline"] <= 0]
    eligible_pre = source[source["days_from_clinical_baseline"].between(-pre_days, 0)]
    rescue = source[source["days_from_clinical_baseline"].between(1, 30)]
    interpreted_pre = all_pre.apply(
        lambda r: interpret_result(r, kind).interpreted_status, axis=1
    )
    out.update(
        {
            "n_prebaseline_measurements": len(all_pre),
            "n_eligible_prebaseline_measurements": len(eligible_pre),
            "n_interpretable_prebaseline_measurements": int(
                interpreted_pre.notna().sum()
            ),
            "n_postbaseline_measurements": len(
                source[source["days_from_clinical_baseline"] > 0]
            ),
            "n_total_measurements": len(source),
            "selection_rule": f"closest_prebaseline_within_{pre_days}d_then_30d_rescue",
        }
    )
    if feature == "cryoglobulinemia":
        pos = int((interpreted_pre == True).sum())  # noqa: E712
        neg = int((interpreted_pre == False).sum())  # noqa: E712
        out["ever_positive_prebaseline"] = True if pos else (False if neg else pd.NA)
        out["cryoglobulin_tested_prebaseline"] = bool(len(all_pre))
        out["cryoglobulin_tested_in_primary_window"] = bool(len(eligible_pre))
        out["cryoglobulins_ife_available"] = bool(
            (records["canonical_analyte"] == "cryoglobulins_ife").any()
        )
    else:
        low = int((interpreted_pre == True).sum())  # noqa: E712
        normal = int((interpreted_pre == False).sum())  # noqa: E712
        out["ever_abnormal_prebaseline"] = True if low else (False if normal else pd.NA)
    candidates = eligible_pre
    if candidates.empty and allow_rescue:
        candidates = rescue
        out["postbaseline_rescue"] = not candidates.empty
    if not candidates.empty:
        selected_day = (
            candidates["days_from_clinical_baseline"].max()
            if not eligible_pre.empty
            else candidates["days_from_clinical_baseline"].min()
        )
        resolved = resolve_day(
            candidates[candidates["days_from_clinical_baseline"] == selected_day], kind
        )
        _populate_selected(out, resolved, kind, False)
        out["primary_baseline_status"] = out["result_interpretation"]
    elif source.empty:
        out["qc_status"] = "not_tested_or_not_available"
    return out
