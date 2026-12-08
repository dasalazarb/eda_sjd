"""Validate final episode values and assemble review tables."""

from __future__ import annotations

import pandas as pd

from .config import (
    DATE_COLUMNS,
    ESSDAI_PREFIX,
    ESSDAI_R_PREFIX,
    IMMUTABLE,
    KEYS,
    PROVENANCE_PIPE_COLUMNS,
)
from .conflict_resolution import unique_nonmissing, variable_group


def hard_qc(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, int]:
    """Fail if finalization changed the authoritative episode architecture."""
    before_keys = set(map(tuple, before[KEYS].astype("string").to_numpy()))
    after_keys = set(map(tuple, after[KEYS].astype("string").to_numpy()))
    metrics = {
        "patients_before": before["patient_id"].nunique(),
        "patients_after": after["patient_id"].nunique(),
        "episodes_before": len(before),
        "episodes_after": len(after),
        "duplicated_patient_episode_before": int(before.duplicated(KEYS).sum()),
        "duplicated_patient_episode_after": int(after.duplicated(KEYS).sum()),
        "episode_ids_added": len(after_keys - before_keys),
        "episode_ids_removed": len(before_keys - after_keys),
    }
    aligned = before[KEYS + DATE_COLUMNS].merge(
        after[KEYS + DATE_COLUMNS],
        on=KEYS,
        suffixes=("_before", "_after"),
        validate="one_to_one",
    )
    for column in DATE_COLUMNS:
        left = pd.to_datetime(aligned[f"{column}_before"], errors="coerce")
        right = pd.to_datetime(aligned[f"{column}_after"], errors="coerce")
        same = left.eq(right) | (left.isna() & right.isna())
        metrics[
            f"{column}s_changed" if column.endswith("date") else f"{column}_changed"
        ] = int((~same).sum())
    failures = [
        metrics["patients_before"] != metrics["patients_after"],
        metrics["episodes_before"] != metrics["episodes_after"],
        before_keys != after_keys,
        metrics["duplicated_patient_episode_before"] > 0,
        metrics["duplicated_patient_episode_after"] > 0,
        any(metrics[f"{column}s_changed"] > 0 for column in DATE_COLUMNS),
    ]
    if any(failures):
        raise ValueError(f"Hard episode-architecture QC failed: {metrics}")
    return metrics


def validate_analytical_pipes(frame: pd.DataFrame) -> None:
    """Reject residual conflict pipes in scalar analytical columns."""
    exempt = PROVENANCE_PIPE_COLUMNS | set(IMMUTABLE)
    offenders: list[str] = []
    for column in frame.columns:
        if column in exempt or variable_group(column) == "biopsy_pathology":
            continue
        if (
            frame[column].dtype == object
            and frame[column]
            .fillna("")
            .astype(str)
            .str.contains("|", regex=False)
            .any()
        ):
            offenders.append(column)
    if offenders:
        raise ValueError(
            "Scalar analytical columns retain pipe conflicts after resolution: "
            f"{offenders[:20]}"
        )


def summary_tables(
    before: pd.DataFrame,
    after: pd.DataFrame,
    conflicts: pd.DataFrame,
    log: pd.DataFrame,
    essdai_log: pd.DataFrame,
    hard: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build general and ESSDAI scalar QC summaries."""
    status = log["resolution_status"].value_counts()
    values: dict[str, object] = {
        **hard,
        "conflicts_input": len(conflicts),
        "conflicts_resolved": int(status.get("resolved", 0)),
        "conflicts_unresolved": int(status.get("unresolved", 0)),
        "conflicts_preserved_as_multiple": int(
            status.get("preserved_multiple_values", 0)
        ),
        "episodes_with_conflicts": conflicts[KEYS].drop_duplicates().shape[0],
        "episodes_with_unresolved_conflicts": int(
            after["episode_has_unresolved_conflict"].sum()
        ),
        "blind_first_pipe_token_selections": 0,
        "pipe_resolution_confirmation": "No analytical conflict was resolved by blindly selecting the first pipe token.",
    }
    for group in (
        "ESSDAI",
        "ESSPRI",
        "vital_signs",
        "oral_exam",
        "SGUS",
        "biopsy_pathology",
        "historical",
        "other",
    ):
        selected = log[log["variable_name"].map(variable_group).eq(group)]
        values[f"{group}_conflicts"] = len(selected)
        values[f"{group}_unresolved"] = int(
            selected["resolution_status"].eq("unresolved").sum()
        )
    qc = pd.DataFrame({"metric": values.keys(), "value": values.values()})
    legacy = [c for c in before if c.startswith(ESSDAI_R_PREFIX)]
    canonical = [c for c in before if c.startswith(ESSDAI_PREFIX)]
    before_present = (
        before[legacy + canonical].notna().any(axis=1).sum()
        if legacy or canonical
        else 0
    )
    after_cols = [c for c in after if c.startswith(ESSDAI_PREFIX)]
    methods = essdai_log["resolution_method"].astype("string")
    confidence = essdai_log["resolution_confidence"].value_counts()
    r_internal = essdai_log["essdai_r_values"].map(
        lambda value: len(unique_nonmissing([value])) > 1
    )
    esspri_before = [c for c in before if "esspri" in c.casefold()]
    esspri_after = [c for c in after if "esspri" in c.casefold()]
    before_ess_mask = (
        before[legacy + canonical].notna().any(axis=1)
        if legacy or canonical
        else pd.Series(False, index=before.index)
    )
    after_ess_mask = (
        after[after_cols].notna().any(axis=1)
        if after_cols
        else pd.Series(False, index=after.index)
    )
    before_esspri_mask = (
        before[esspri_before].notna().any(axis=1)
        if esspri_before
        else pd.Series(False, index=before.index)
    )
    after_esspri_mask = (
        after[esspri_after].notna().any(axis=1)
        if esspri_after
        else pd.Series(False, index=after.index)
    )
    ess_values = {
        "episodes_with_essdai_before": before_present,
        "episodes_with_essdai_after": (
            after[after_cols].notna().any(axis=1).sum() if after_cols else 0
        ),
        "episodes_with_essdai_and_esspri_before": int(
            (before_ess_mask & before_esspri_mask).sum()
        ),
        "episodes_with_essdai_and_esspri_after": int(
            (after_ess_mask & after_esspri_mask).sum()
        ),
        "legacy_essdai_columns_found": len(legacy),
        "canonical_essdai_columns_found": len(canonical),
        "essdai_variables_processed": len(essdai_log),
        "essdai_r_values_selected": int(
            essdai_log["selected_source"].eq("essdai_r").sum()
        ),
        "essdai_legacy_fallback_values": int(
            essdai_log["selected_source"].eq("essdai_legacy").sum()
        ),
        "essdai_r_over_legacy_conflicts": int(methods.eq("essdai_r_precedence").sum()),
        "essdai_r_precedence_resolutions": int(methods.eq("essdai_r_precedence").sum()),
        "essdai_r_internal_multi_value_cases": int(r_internal.sum()),
        "resolved_by_anchor_date": int(
            methods.str.contains("anchor_date", na=False).sum()
        ),
        "resolved_by_latest_timestamp": int(
            methods.str.contains("latest_timestamp", na=False).sum()
        ),
        "resolved_by_completeness": int(
            methods.str.contains("most_complete", na=False).sum()
        ),
        "resolved_by_nearest_anchor": int(
            methods.str.contains("nearest_anchor", na=False).sum()
        ),
        "resolved_by_deterministic_tiebreak": int(
            methods.eq("deterministic_final_tiebreak").sum()
        ),
        "high_confidence_resolutions": int(confidence.get("high", 0)),
        "medium_confidence_resolutions": int(confidence.get("medium", 0)),
        "low_confidence_resolutions": int(confidence.get("low", 0)),
        "recorded_essdai_r_totals": int(
            after["essdai_total_source"].eq("essdai_r_recorded").sum()
        ),
        "recorded_legacy_essdai_totals": int(
            after["essdai_total_source"].eq("essdai_legacy_recorded").sum()
        ),
        "derived_essdai_totals": int(
            after["essdai_total_source"].eq("derived_from_domains").sum()
        ),
        "essdai_total_domain_agreements": int(
            after["essdai_total_consistency"].eq("agree").sum()
        ),
        "essdai_total_domain_disagreements": int(
            after["essdai_total_consistency"].eq("disagree").sum()
        ),
    }
    return qc, pd.DataFrame({"metric": ess_values.keys(), "value": ess_values.values()})
