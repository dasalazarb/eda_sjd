"""Normalize laboratory identifiers, dates, results, and reference ranges."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from .config import COLUMN_ALIASES, PRESERVED_METADATA
from btris_lab_harmonization import phase2b_recovery


def _norm(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).replace("\ufeff", " ").strip()).casefold()


def _resolve(columns: Iterable[object], candidates: Iterable[str]) -> str | None:
    by_normalized = {_norm(column): str(column) for column in columns}
    return next(
        (
            by_normalized[_norm(name)]
            for name in candidates
            if _norm(name) in by_normalized
        ),
        None,
    )


def _normalize_patient_id(series: pd.Series) -> pd.Series:
    normalized = (
        series.astype("string")
        .str.strip()
        .str.replace(r"[-/\\\s]", "", regex=True)
        .str.replace(r"^0+", "", regex=True)
    )
    return normalized.mask(normalized.isin(["", "nan", "None"]))


@dataclass(frozen=True)
class ParsedNumericResult:
    """Structured numeric evidence from one raw laboratory result."""

    exact: float | None
    operator: str | None
    bound: float | None


_NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_CENSORED_RESULT_PATTERN = re.compile(rf"^\s*(<=|>=|<|>|=)\s*({_NUMBER_PATTERN})\s*$")
_EXACT_RESULT_PATTERN = re.compile(rf"^\s*({_NUMBER_PATTERN})\s*$")
_LOW_HIGH_RANGE_PATTERN = re.compile(
    rf"^\s*({_NUMBER_PATTERN})\s*-\s*({_NUMBER_PATTERN})\s*$"
)
_ONE_SIDED_RANGE_PATTERN = re.compile(
    rf"^\s*(<=|>=|<|>)\s*({_NUMBER_PATTERN})(?:\s+\([^)]*\))?\s*$",
    re.IGNORECASE,
)
_TITER_REFERENCE_PATTERN = re.compile(r"^\s*(?:<=|>=|<|>)?\s*\d+\s*:\s*\d+")
_QUALITATIVE_REFERENCE_TOKENS = {
    "negative",
    "positive",
    "nonreactive",
    "reactive",
    "not detected",
    "not detectable",
}


def parse_numeric_result(value: object) -> ParsedNumericResult:
    """Parse exact or explicitly censored numeric laboratory evidence.

    Parameters
    ----------
    value : object
        Raw observation value. Mixed qualitative/numeric text is not parsed.

    Returns
    -------
    ParsedNumericResult
        Exact values and censored bounds are kept in mutually exclusive fields.
    """
    if pd.isna(value):
        return ParsedNumericResult(None, None, None)
    text = str(value)
    censored = _CENSORED_RESULT_PATTERN.fullmatch(text)
    if censored:
        return ParsedNumericResult(None, censored.group(1), float(censored.group(2)))
    exact = _EXACT_RESULT_PATTERN.fullmatch(text)
    if exact:
        return ParsedNumericResult(float(exact.group(1)), None, None)
    return ParsedNumericResult(None, None, None)


@dataclass(frozen=True)
class ParsedReferenceRange:
    """Structural fields parsed from one contemporaneous reference range."""

    low: float | None
    high: float | None
    operator: str | None
    bound: float | None
    status: str


def parse_reference_range(value: object) -> ParsedReferenceRange:
    """Parse reference-range structure without making a clinical interpretation."""
    empty = (None, None, None, None)
    if pd.isna(value) or not str(value).strip():
        return ParsedReferenceRange(*empty, "missing")
    text = str(value).strip()
    normalized = re.sub(r"\s+", " ", text).casefold()
    if _TITER_REFERENCE_PATTERN.match(text):
        return ParsedReferenceRange(*empty, "titer_reference")
    bilateral = _LOW_HIGH_RANGE_PATTERN.fullmatch(text)
    if bilateral:
        low, high = float(bilateral.group(1)), float(bilateral.group(2))
        if low <= high:
            return ParsedReferenceRange(low, high, None, None, "parsed_low_high")
        return ParsedReferenceRange(*empty, "ambiguous")
    one_sided = _ONE_SIDED_RANGE_PATTERN.fullmatch(text)
    if one_sided:
        return ParsedReferenceRange(
            None,
            None,
            one_sided.group(1),
            float(one_sided.group(2)),
            "parsed_one_sided",
        )
    if normalized in _QUALITATIVE_REFERENCE_TOKENS:
        return ParsedReferenceRange(*empty, "qualitative_reference")
    if not re.search(r"\d", text):
        return ParsedReferenceRange(*empty, "non_numeric_text")
    return ParsedReferenceRange(*empty, "ambiguous")


def classify_reference_range(value: object) -> str:
    """Return the closed-vocabulary structural parse status for a raw range."""
    return parse_reference_range(value).status


LAB_DATE_TYPES = {
    "Collected Date Time": "collection",
    "Collected Date": "collection",
    "Specimen Date Time": "specimen",
    "Result Date": "result",
    "Reported Date Time": "reported",
    "lab_date": "unknown",
}


def _parse_calendar_dates(values: pd.Series) -> pd.Series:
    """Parse mixed date formats independently of pandas' inferred column format.

    Preserve the source calendar day for timestamps with offsets; do not treat
    bare numeric values as Unix timestamps or Excel serial dates.
    """
    def parse(value):
        if pd.isna(value):
            return pd.NaT
        if isinstance(value, (int, float)) or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", str(value).strip()):
            return pd.NaT
        try:
            stamp = pd.to_datetime(value, errors="coerce")
            if pd.isna(stamp):
                return pd.NaT
            stamp = pd.Timestamp(stamp)
            if stamp.tzinfo is not None:
                stamp = stamp.tz_localize(None)
            return stamp.normalize()
        except (ValueError, TypeError, OverflowError):
            return pd.NaT

    # Parse each distinct raw value once for efficiency and mixed-format safety.
    strings = values.astype("string")
    lookup = {value: parse(value) for value in strings.dropna().unique()}
    return pd.to_datetime(strings.map(lookup), errors="coerce")


def resolve_lab_dates(raw: pd.DataFrame) -> pd.DataFrame:
    """Choose the first valid date per observation and retain date provenance."""
    dates = pd.DataFrame(index=raw.index)
    dates["lab_date"] = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    dates["lab_date_source"] = pd.Series(pd.NA, index=raw.index, dtype="string")
    dates["lab_date_type"] = pd.Series(pd.NA, index=raw.index, dtype="string")
    for name in ("lab_collection_date", "lab_specimen_date", "lab_result_date", "lab_reported_date"):
        dates[name] = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    primary = _resolve(raw.columns, COLUMN_ALIASES["lab_date"])
    dates["lab_date_primary_source"] = pd.Series(primary, index=raw.index, dtype="string")
    dates["lab_date_primary_valid"] = False
    parsed = {}
    for alias in COLUMN_ALIASES["lab_date"]:
        source = _resolve(raw.columns, [alias])
        if source is None:
            continue
        candidate = _parse_calendar_dates(raw[source])
        parsed[alias] = candidate
        if source == primary:
            dates["lab_date_primary_valid"] = candidate.notna()
        kind = LAB_DATE_TYPES[alias]
        if kind != "unknown":
            field = f"lab_{kind}_date"
            dates[field] = dates[field].combine_first(candidate)
        use = dates["lab_date"].isna() & candidate.notna()
        dates.loc[use, "lab_date"] = candidate.loc[use]
        dates.loc[use, "lab_date_source"] = source
        dates.loc[use, "lab_date_type"] = kind
    dates["lab_date_is_fallback"] = (
        dates["lab_date"].notna() & ~dates["lab_date_primary_valid"]
    )
    candidates = pd.DataFrame(parsed, index=raw.index)
    dates["lab_date_candidates_disagree"] = candidates.nunique(axis=1).gt(1)
    collection = dates["lab_collection_date"].combine_first(dates["lab_specimen_date"])
    dates["lab_result_before_collection"] = dates["lab_result_date"].lt(collection)
    dates["lab_report_before_collection"] = dates["lab_reported_date"].lt(collection)
    return dates


def normalize_lab_records(
    raw: pd.DataFrame, source_file: str = "", source_protocol: str = "", *, allow_empty: bool = False,
) -> pd.DataFrame:
    """Normalize a BTRIS Lab extract without discarding raw observations."""
    out = pd.DataFrame(index=raw.index)
    for target, aliases in COLUMN_ALIASES.items():
        if target == "lab_date":
            continue
        source = _resolve(raw.columns, aliases)
        out[target] = raw[source] if source else pd.NA
    out = pd.concat([out, resolve_lab_dates(raw)], axis=1)
    missing = [
        name
        for name in ("patient_id", "order_name")
        if (
            _resolve(raw.columns, COLUMN_ALIASES[name]) is None
            or (out[name].isna().all() and not (allow_empty and raw.empty))
        )
    ]
    if _resolve(raw.columns, COLUMN_ALIASES["lab_date"]) is None:
        missing.append("lab_date")
    if missing:
        raise KeyError(f"Lab extract lacks required fields: {missing}")
    out["patient_id"] = _normalize_patient_id(out["patient_id"])
    phase2b = phase2b_recovery(raw)
    recovered = phase2b["target_order"].notna()
    qualitative = phase2b["rule"].isin([
        "CATEGORICAL_BINARY", "SCREEN_NEGATIVE_BINARY", "HISTORICAL_ENA_EU"
    ])
    out["_phase2b_order"] = phase2b["target_order"]
    out["_phase2b_cluster"] = phase2b["target_cluster"]
    out["phase2b_recovery_rule"] = phase2b["rule"]
    out["unit_original"] = out["unit"].where(recovered).astype("string")
    original_result = _resolve(raw.columns, ["Observation Value Original", "Observation Value"])
    original_observation = _resolve(raw.columns, ["Observation Name"])
    out["result_raw_original"] = (
        raw[original_result].where(recovered).astype("string") if original_result else pd.NA
    )
    out["observation_name_original"] = (
        raw[original_observation].where(recovered).astype("string") if original_observation else pd.NA
    )
    # A qualitative state has no analytical measurement unit. Keep the source
    # unit separately so legacy EU/TODD U cannot invalidate quantitative U
    # results in downstream multi-unit comparisons.
    out["unit"] = out["unit"].mask(qualitative)
    quantitative = recovered & ~qualitative
    out.loc[quantitative, "unit"] = out.loc[quantitative, "unit"].replace(
        {"MG/DL": "mg/dL", "G/DL": "g/dL"}
    )
    out["result_raw"] = out["result_raw"].astype("string")
    out.loc[qualitative, "result_raw"] = phase2b.loc[qualitative, "category"]
    parsed_results = out["result_raw"].map(parse_numeric_result)
    out["result_numeric_exact"] = pd.to_numeric(
        parsed_results.map(lambda result: result.exact), errors="coerce"
    )
    out["result_operator"] = parsed_results.map(lambda result: result.operator).astype(
        "string"
    )
    out["result_numeric_bound"] = pd.to_numeric(
        parsed_results.map(lambda result: result.bound), errors="coerce"
    )
    # Compatibility contract: censored bounds are never exact measurements.
    out["result_numeric"] = out["result_numeric_exact"]
    out["result_text"] = out["result_raw"].where(out["result_numeric_exact"].isna())
    parsed_ranges = out["reference_range_raw"].map(parse_reference_range)
    out["reference_low"] = pd.to_numeric(
        parsed_ranges.map(lambda parsed: parsed.low), errors="coerce"
    )
    out["reference_high"] = pd.to_numeric(
        parsed_ranges.map(lambda parsed: parsed.high), errors="coerce"
    )
    out["reference_operator"] = parsed_ranges.map(
        lambda parsed: parsed.operator
    ).astype("string")
    out["reference_bound"] = pd.to_numeric(
        parsed_ranges.map(lambda parsed: parsed.bound), errors="coerce"
    )
    out["reference_range_parse_status"] = parsed_ranges.map(
        lambda parsed: parsed.status
    ).astype("string")
    invalid_text = (
        out["result_raw"]
        .fillna("")
        .str.cat(out["result_status"].astype("string").fillna(""), sep=" ")
        .str.casefold()
    )
    reasons = pd.Series(pd.NA, index=out.index, dtype="string")
    patterns = [
        ("administrative duplicate", "administrative_duplicate"),
        ("quantity insufficient|qns", "quantity_insufficient"),
        ("invalid specimen", "invalid_specimen"),
        ("not performed", "not_performed"),
        ("cancel", "cancelled"),
    ]
    for pattern, reason in patterns:
        reasons = reasons.mask(
            reasons.isna() & invalid_text.str.contains(pattern, regex=True), reason
        )
    out["invalid_result_reason"] = reasons
    out["result_valid_for_analysis"] = reasons.isna()
    out["source_protocol"] = source_protocol
    out["source_file"] = source_file
    for target, aliases in PRESERVED_METADATA.items():
        source = _resolve(raw.columns, aliases)
        if source:
            out[target] = raw[source]
    return out


def normalize_qualitative_token(value: object) -> object:
    """Normalize result text for aggregation without clinically classifying it.

    Parameters
    ----------
    value : object
        Raw textual result value.

    Returns
    -------
    object
        Case-folded, edge-stripped text or ``pd.NA`` for a missing value.
    """
    if pd.isna(value):
        return pd.NA
    return str(value).strip().casefold()


def normalize_normal_range(value: object) -> object:
    """Normalize whitespace and case for range-token QC without losing syntax."""
    if pd.isna(value):
        return pd.NA
    normalized = re.sub(r"\s+", " ", str(value).strip()).casefold()
    return normalized if normalized else pd.NA
