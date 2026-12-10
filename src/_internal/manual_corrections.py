"""Apply local corrections to standardized source rows before episode construction."""
from __future__ import annotations

from datetime import date
import json
import math
from pathlib import Path

import pandas as pd
from pandas.api import types as dt

KEYS = ("ids__patient_record_number", "ids__interval_name", "ids__visit_date")
FIELDS = set(KEYS) | {"variable_to_fix", "correct_value"}
EXACT_ROW_FIELDS = {"row_id_raw", "source_file", "source_sha256"}
AUDIT_COLUMNS = ["correction_number", *KEYS, "source_protocol", "source_file", "row_id_raw",
                 "variable_to_fix", "before_json", "after_json", "reason", "status"]


def load_corrections(path: Path) -> list:
    if not path.exists():
        return []
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise CorrectionValidationError("Duplicate JSON field")
            result[key] = value
        return result
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    except (ValueError, UnicodeError):
        raise CorrectionValidationError("Invalid manual corrections JSON") from None
    if not isinstance(data, dict) or set(data) != {"corrections"} or not isinstance(data["corrections"], list):
        raise CorrectionValidationError("Expected a JSON object with a corrections list")
    return data["corrections"]


class CorrectionValidationError(ValueError):
    """A safe diagnostic that never contains source identifiers or cell values."""


def _date(value):
    if not isinstance(value, str) or len(value) != 10:
        raise CorrectionValidationError("Use YYYY-MM-DD for visit dates")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise CorrectionValidationError("Use a valid calendar date in YYYY-MM-DD format") from None
    if parsed.isoformat() != value:
        raise CorrectionValidationError("Use YYYY-MM-DD for visit dates")
    return parsed


def _value(value, series, name):
    if value is not None and (type(value) not in (str, int, float, bool)
                              or (type(value) is float and not math.isfinite(value))):
        raise CorrectionValidationError("Expected a finite JSON scalar or null")
    if value is None:
        return None
    if name == KEYS[2]:
        _date(value)
    dtype = series.dtype
    if dt.is_datetime64_any_dtype(dtype):
        if not isinstance(value, str):
            raise CorrectionValidationError("Datetime correction must be a string")
        return pd.Timestamp(value)
    if dt.is_bool_dtype(dtype):
        if type(value) is not bool:
            raise CorrectionValidationError("Expected a boolean")
    elif dt.is_integer_dtype(dtype):
        if type(value) is not int:
            raise CorrectionValidationError("Expected an integer")
    elif dt.is_float_dtype(dtype):
        if type(value) not in (int, float):
            raise CorrectionValidationError("Expected a number")
    elif dt.is_object_dtype(dtype) or dt.is_string_dtype(dtype):
        # Ingest normalizes object columns to stripped strings before this step.
        return str(value).strip()
    else:
        raise CorrectionValidationError("Unsupported source column type")
    return value


def _json(value):
    if pd.isna(value):
        return "null"
    if hasattr(value, "item"):
        value = value.item()
    return json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)


def apply_manual_corrections(df11: pd.DataFrame, df15: pd.DataFrame, corrections: list, *, workbook_hashes=None):
    """Resolve all edits against the unmodified input; never mutate caller frames."""
    if not corrections:
        return df11, df15, pd.DataFrame(columns=AUDIT_COLUMNS)
    frames = (df11, df15)
    selectors = []
    for frame in frames:
        if not set(KEYS).issubset(frame.columns) or not frame.columns.is_unique:
            raise CorrectionValidationError("Missing or ambiguous source columns required by manual corrections")
        if not frame.index.is_unique:
            raise CorrectionValidationError("Source row index must be unique")
        selectors.append((frame[KEYS[0]].astype("string"), frame[KEYS[1]].astype("string"),
                          pd.to_datetime(frame[KEYS[2]], errors="coerce", format="mixed").dt.date))
    edits = []
    seen = {}
    for n, item in enumerate(corrections, 1):
        date_position = None
        try:
            if not isinstance(item, dict) or not FIELDS <= set(item) or set(item) - FIELDS - {"reason", "apply_to_all_matches"} - EXACT_ROW_FIELDS:
                raise CorrectionValidationError("Missing or unexpected fields")
            patient, interval, visit = (item[key] for key in KEYS)
            if not isinstance(patient, str) or not patient or not isinstance(interval, str) or not interval:
                raise CorrectionValidationError("Patient and original interval must be nonempty strings")
            dates = visit if isinstance(visit, list) else [visit]
            if not dates:
                raise CorrectionValidationError("Visit date list cannot be empty")
            parsed_dates = []
            for date_position, day in enumerate(dates, 1):
                parsed_dates.append(_date(day))
            dates = parsed_dates
            date_position = None
            if len(set(dates)) != len(dates):
                raise CorrectionValidationError("Duplicate visit date")
            name = item["variable_to_fix"]
            reason = item.get("reason", "")
            apply_all = item.get("apply_to_all_matches", False)
            if type(apply_all) is not bool:
                raise CorrectionValidationError("apply_to_all_matches must be a JSON boolean")
            exact = bool(EXACT_ROW_FIELDS & set(item))
            if exact:
                if not EXACT_ROW_FIELDS <= set(item) or any(not isinstance(item[k], str) or not item[k] for k in EXACT_ROW_FIELDS):
                    raise CorrectionValidationError("Exact row selector requires row ID, source file and workbook hash")
                if len(dates) != 1 or apply_all:
                    raise CorrectionValidationError("Exact row selector requires one date and no apply_to_all_matches")
                if workbook_hashes is None or workbook_hashes.get(item["source_file"]) != item["source_sha256"]:
                    raise CorrectionValidationError("Exact row selector workbook hash mismatch; regenerate review")
                if any(not {"row_id_raw", "source_file"} <= set(frame.columns) for frame in frames):
                    raise CorrectionValidationError("Exact row selector source metadata missing")
            if not isinstance(reason, str) or not isinstance(name, str) or "__" not in name or name == KEYS[0]:
                raise CorrectionValidationError("Expected an existing source field; patient identity is protected")
            for date_position, visit in enumerate(dates, 1):
                matches = [(i, idx) for i, (p, v, d) in enumerate(selectors)
                           for idx in p.index[(p.eq(patient) & v.eq(interval) & d.eq(visit)).fillna(False)]]
                if exact:
                    matches = [(i, idx) for i, idx in matches
                               if str(frames[i].at[idx, "row_id_raw"]) == item["row_id_raw"]
                               and str(frames[i].at[idx, "source_file"]) == item["source_file"]]
                    if len(matches) != 1:
                        raise CorrectionValidationError("Exact row selector must match one original source row")
                if not matches or (len(matches) > 1 and not apply_all):
                    patient_counts = [int(p.eq(patient).fillna(False).sum()) for p, v, d in selectors]
                    interval_counts = [int((p.eq(patient) & v.eq(interval)).fillna(False).sum())
                                       for p, v, d in selectors]
                    date_counts = [int((p.eq(patient) & d.eq(visit)).fillna(False).sum())
                                   for p, v, d in selectors]
                    match_counts = [sum(i == j for i, _ in matches) for j in range(len(frames))]
                    raise CorrectionValidationError(
                        f"Expected exactly one source row; found {len(matches)}. "
                        f"Counts (11D, 15D): patient={tuple(patient_counts)}, "
                        f"patient+interval={tuple(interval_counts)}, "
                        f"patient+date={tuple(date_counts)}, "
                        f"patient+interval+date={tuple(match_counts)}. "
                        "Use the original interval before 15D relabeling. "
                        "For reviewed multiple matches, set apply_to_all_matches to true")
                for i, idx in matches:
                    if name not in frames[i].columns:
                        raise CorrectionValidationError("Target source column does not exist in the matched workbook")
                    target = (i, idx, name)
                    if target in seen:
                        previous_n, previous_date_position = seen[target]
                        raise CorrectionValidationError(
                            f"Duplicate correction target; already requested by "
                            f"correction #{previous_n}, date #{previous_date_position}. "
                            "Review both entries and keep one correction per source cell")
                    value = _value(item["correct_value"], frames[i][name], name)
                    seen[target] = (n, date_position)
                    edits.append((n, i, idx, name, value, reason))
        except (ValueError, TypeError, OverflowError) as error:
            # Only emit messages explicitly constructed from safe text and counts.
            position = f", date #{date_position}" if date_position is not None else ""
            detail = str(error) if isinstance(error, CorrectionValidationError) else (
                "Incompatible source value or type")
            raise ValueError(f"Invalid manual correction #{n}{position}: {detail}") from None
    out = [frame.copy(deep=True) for frame in frames]
    audit = []
    for n, i, idx, name, value, reason in edits:
        try:
            series = out[i][name]
            if value is None and dt.is_integer_dtype(series.dtype) and not dt.is_extension_array_dtype(series.dtype):
                prefix = "UInt" if dt.is_unsigned_integer_dtype(series.dtype) else "Int"
                out[i][name] = series.astype(f"{prefix}{series.dtype.itemsize * 8}")
            elif value is None and dt.is_bool_dtype(series.dtype) and not dt.is_extension_array_dtype(series.dtype):
                out[i][name] = series.astype("boolean")
            before = _json(frames[i].at[idx, name])
            out[i].at[idx, name] = value
            after = _json(out[i].at[idx, name])
            audit.append({"correction_number": n, **{key: frames[i].at[idx, key] for key in KEYS},
                          **{key: frames[i].at[idx, key] for key in ("source_protocol", "source_file", "row_id_raw")},
                          "variable_to_fix": name, "before_json": before, "after_json": after,
                          "reason": reason, "status": "UNCHANGED" if before == after else "APPLIED"})
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"Invalid manual correction #{n}; incompatible source value") from None
    return out[0], out[1], pd.DataFrame(audit, columns=AUDIT_COLUMNS)
