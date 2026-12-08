"""Resolve ESSDAI assessments and derive domain-weighted totals."""

from __future__ import annotations

import pandas as pd

from .config import (
    ESSDAI_LOG_COLUMNS,
    ESSDAI_PREFIX,
    ESSDAI_R_PREFIX,
    ESSDAI_TOTAL,
    ESSDAI_WEIGHTS,
    KEYS,
)
from .conflict_resolution import is_missing, joined, unique_nonmissing


def numeric(value: object) -> float | None:
    """Parse one unambiguous numeric scalar."""
    values = unique_nonmissing([value])
    if len(values) != 1:
        return None
    try:
        return float(values[0])
    except (TypeError, ValueError):
        return None


def essdai_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    """Return source columns belonging to one ESSDAI form version."""
    return [column for column in frame if column.startswith(prefix)]


def add_assessment_scores(rows: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Add row-level completeness for one ESSDAI assessment version."""
    output = rows.copy()
    columns = essdai_columns(output, prefix)
    output["_essdai_completeness"] = (
        output[columns].apply(lambda row: sum(not is_missing(v) for v in row), axis=1)
        / len(columns)
        if columns
        else 0.0
    )
    return output


def value_candidates(rows: pd.DataFrame, variable: str) -> pd.DataFrame:
    """Expand cleaned pipe-delimited values while retaining row provenance."""
    records: list[dict[str, object]] = []
    if variable not in rows:
        return pd.DataFrame()
    for index, row in rows.iterrows():
        for value in unique_nonmissing([row[variable]]):
            record = row.to_dict()
            record["_source_index"] = index
            record["_value"] = value
            records.append(record)
    return pd.DataFrame(records)


def preferred_assessment(rows: pd.DataFrame, prefix: str, anchor: object) -> object:
    """Choose the coherent assessment row preferred for domain completion."""
    scored = add_assessment_scores(rows, prefix)
    columns = essdai_columns(scored, prefix)
    scored = (
        scored.loc[
            scored[columns].apply(
                lambda row: any(not is_missing(value) for value in row), axis=1
            )
        ]
        if columns
        else scored.iloc[0:0]
    )
    if scored.empty:
        return pd.NA
    anchor_date = pd.to_datetime(anchor, errors="coerce")
    scored["_at_anchor"] = (
        False
        if pd.isna(anchor_date)
        else scored["_collection_date"].eq(anchor_date.normalize())
    )
    scored["_distance"] = (
        (scored["_collection_date"] - anchor_date.normalize()).abs().dt.days
        if not pd.isna(anchor_date)
        else float("inf")
    )
    # Stable mergesort makes the last raw row the final deterministic tie-break.
    scored = scored.sort_values(
        [
            "_at_anchor",
            "_collection_datetime",
            "_essdai_completeness",
            "_clinical_anchor_support",
            "_distance",
            "_stable_order",
        ],
        ascending=[False, False, False, False, True, False],
        kind="mergesort",
        na_position="last",
    )
    return scored.iloc[0]["row_id_raw"]


def resolve_essdai_source(
    rows: pd.DataFrame,
    variable: str,
    prefix: str,
    anchor: object,
    preferred_row_id: object,
) -> dict[str, object] | None:
    """Resolve a variable within one ESSDAI source using temporal evidence."""
    candidates = value_candidates(add_assessment_scores(rows, prefix), variable)
    if candidates.empty:
        return None
    source_name = "essdai_r" if prefix == ESSDAI_R_PREFIX else "essdai_legacy"
    values = unique_nonmissing(candidates["_value"])
    method = f"{source_name}_single_value"
    confidence = "high"
    multiple_same_day = False
    pool = candidates
    anchor_date = pd.to_datetime(anchor, errors="coerce")
    if len(values) > 1:
        anchored = (
            pool.loc[pool["_collection_date"].eq(anchor_date.normalize())]
            if not pd.isna(anchor_date)
            else pool.iloc[0:0]
        )
        if not anchored.empty:
            pool = anchored
            anchor_values = unique_nonmissing(pool["_value"])
            if len(anchor_values) == 1:
                method = f"{source_name}_anchor_date"
                confidence = "high"
            else:
                multiple_same_day = True
                timed = pool.loc[pool["_time"].notna()]
                if not timed.empty:
                    latest = timed["_collection_datetime"].max()
                    pool = timed.loc[timed["_collection_datetime"].eq(latest)]
                    method = f"{source_name}_anchor_latest_timestamp"
                    confidence = "medium"
                else:
                    method = f"{source_name}_most_complete_assessment"
                    confidence = "medium"
        else:
            dated = pool.dropna(subset=["_collection_date"])
            if not dated.empty and not pd.isna(anchor_date):
                distance = (
                    (dated["_collection_date"] - anchor_date.normalize()).abs().dt.days
                )
                pool = dated.loc[distance.eq(distance.min())]
                method = f"{source_name}_nearest_anchor"
                confidence = "medium"
                if len(unique_nonmissing(pool["_value"])) > 1:
                    method = f"{source_name}_nearest_anchor_tiebreak"
            else:
                method = "deterministic_final_tiebreak"
                confidence = "low"
    if len(pool) > 1 and pool["row_id_raw"].eq(preferred_row_id).any():
        preferred = pool.loc[pool["row_id_raw"].eq(preferred_row_id)]
        if not preferred.empty:
            pool = preferred
            if method.endswith(("anchor_latest_timestamp", "nearest_anchor_tiebreak")):
                pass
            elif len(values) > 1:
                method = f"{source_name}_most_complete_assessment"
                confidence = "medium"
    before = len(unique_nonmissing(pool["_value"]))
    pool = pool.sort_values(
        [
            "_essdai_completeness",
            "_clinical_anchor_support",
            "_collection_datetime",
            "_stable_order",
        ],
        ascending=[False, False, False, False],
        kind="mergesort",
        na_position="last",
    )
    chosen = pool.iloc[0]
    if before > 1 and len(pool) > 1:
        method = "deterministic_final_tiebreak"
        confidence = "low"
    return {
        "value": chosen["_value"],
        "date": chosen["_collection_date"],
        "timestamp": chosen["_collection_datetime"],
        "row_id": chosen["row_id_raw"],
        "method": method,
        "confidence": confidence,
        "multiple_same_day_values": multiple_same_day,
        "values": joined(candidates["_value"]),
        "dates": joined(candidates["_collection_date"]),
        "timestamps": joined(candidates["_collection_datetime"]),
        "row_ids": joined(candidates["row_id_raw"]),
    }


def apply_essdai(
    output: pd.DataFrame,
    sources: pd.DataFrame,
    log: list[dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply ESSDAI-R precedence and return explicit variable provenance."""
    result = output.copy()
    r_columns = essdai_columns(result, ESSDAI_R_PREFIX)
    suffixes = sorted(
        {c[len(ESSDAI_R_PREFIX) :] for c in r_columns}
        | {c[len(ESSDAI_PREFIX) :] for c in result if c.startswith(ESSDAI_PREFIX)}
        | {c[len(ESSDAI_R_PREFIX) :] for c in sources if c.startswith(ESSDAI_R_PREFIX)}
        | {c[len(ESSDAI_PREFIX) :] for c in sources if c.startswith(ESSDAI_PREFIX)}
    )
    for suffix in suffixes:
        target = f"{ESSDAI_PREFIX}{suffix}"
        if target not in result:
            result[target] = pd.NA
    source_groups = {key: rows for key, rows in sources.groupby(KEYS, sort=False)}
    audit: list[dict[str, object]] = []
    result["_essdai_resolution_method"] = ""
    result["_essdai_version"] = pd.NA
    result["_essdai_total_version"] = pd.NA
    result["preferred_essdai_r_raw_row"] = pd.NA
    for idx, episode in result.iterrows():
        key = (episode["patient_id"], episode["clinical_episode_id"])
        rows = source_groups.get(key)
        if rows is None:
            continue
        anchor = episode["clinical_anchor_date"]
        preferred_r = preferred_assessment(rows, ESSDAI_R_PREFIX, anchor)
        preferred_legacy = preferred_assessment(rows, ESSDAI_PREFIX, anchor)
        result.at[idx, "preferred_essdai_r_raw_row"] = preferred_r
        methods: list[str] = []
        for suffix in suffixes:
            target = f"{ESSDAI_PREFIX}{suffix}"
            r = resolve_essdai_source(
                rows, f"{ESSDAI_R_PREFIX}{suffix}", ESSDAI_R_PREFIX, anchor, preferred_r
            )
            legacy = resolve_essdai_source(
                rows, target, ESSDAI_PREFIX, anchor, preferred_legacy
            )
            chosen = r or legacy
            if chosen is None:
                result.at[idx, target] = pd.NA
                continue
            selected_source = "essdai_r" if r else "essdai_legacy"
            conflict = bool(
                r
                and legacy
                and unique_nonmissing([r["value"], legacy["value"]]).__len__() > 1
            )
            method = "essdai_r_precedence" if conflict else chosen["method"]
            confidence = "high" if conflict else chosen["confidence"]
            result.at[idx, target] = chosen["value"]
            result.at[idx, "_essdai_version"] = "r" if r else "legacy"
            if target == ESSDAI_TOTAL:
                result.at[idx, "_essdai_total_version"] = "r" if r else "legacy"
            methods.append(method)
            record = {
                **dict(zip(KEYS, key)),
                "canonical_variable": target,
                "clinical_anchor_date": anchor,
                "essdai_r_values": r["values"] if r else "",
                "essdai_r_dates": r["dates"] if r else "",
                "essdai_r_timestamps": r["timestamps"] if r else "",
                "essdai_r_row_ids": r["row_ids"] if r else "",
                "essdai_legacy_values": legacy["values"] if legacy else "",
                "essdai_legacy_dates": legacy["dates"] if legacy else "",
                "essdai_legacy_timestamps": legacy["timestamps"] if legacy else "",
                "essdai_legacy_row_ids": legacy["row_ids"] if legacy else "",
                "selected_source": selected_source,
                "selected_value": chosen["value"],
                "selected_date": chosen["date"],
                "selected_timestamp": chosen["timestamp"],
                "selected_row_id": chosen["row_id"],
                "preferred_essdai_r_raw_row": preferred_r,
                "multiple_same_day_values": chosen["multiple_same_day_values"],
                "resolution_method": method,
                "resolution_confidence": confidence,
            }
            audit.append(record)
            if conflict or len(unique_nonmissing([chosen["values"]])) > 1:
                log.append(
                    {
                        **dict(zip(KEYS, key)),
                        "variable_name": target,
                        "original_collapsed_value": joined(
                            [
                                episode.get(target),
                                episode.get(f"{ESSDAI_R_PREFIX}{suffix}"),
                            ]
                        ),
                        "source_values": chosen["values"],
                        "source_dates": chosen["dates"],
                        "source_times": chosen["timestamps"],
                        "source_intervals": "",
                        "source_protocols": "",
                        "clinical_anchor_date": anchor,
                        "selected_value": chosen["value"],
                        "resolution_status": "resolved",
                        "resolution_method": method,
                        "source_conflict": conflict,
                        "conflict_origin": "essdai_harmonization",
                    }
                )
        result.at[idx, "_essdai_resolution_method"] = joined(methods)
    return result.drop(columns=r_columns), pd.DataFrame(
        audit, columns=ESSDAI_LOG_COLUMNS
    )


def add_essdai_totals(frame: pd.DataFrame) -> pd.DataFrame:
    """Use recorded totals first and assess agreement with complete domains."""
    output = frame.copy()
    derived_values: list[object] = []
    total_sources: list[str] = []
    consistency: list[str] = []
    for index, row in output.iterrows():
        levels = [
            numeric(row.get(f"{ESSDAI_PREFIX}{suffix}")) for suffix in ESSDAI_WEIGHTS
        ]
        derived: object = pd.NA
        if all(value is not None for value in levels):
            derived = sum(
                value * weight for value, weight in zip(levels, ESSDAI_WEIGHTS.values())
            )
            derived = int(derived) if float(derived).is_integer() else derived
        recorded = numeric(row.get(ESSDAI_TOTAL))
        version = row.get("_essdai_total_version")
        if recorded is not None:
            total_sources.append(
                "essdai_r_recorded" if version == "r" else "essdai_legacy_recorded"
            )
        elif not is_missing(derived):
            output.at[index, ESSDAI_TOTAL] = derived
            total_sources.append("derived_from_domains")
        else:
            total_sources.append("missing")
        if recorded is None or is_missing(derived):
            consistency.append("not_evaluable")
        else:
            consistency.append("agree" if recorded == float(derived) else "disagree")
        derived_values.append(derived)
    output["essdai_total_derived_from_domains"] = derived_values
    output["essdai_total_source"] = total_sources
    output["essdai_total_consistency"] = consistency
    return output
