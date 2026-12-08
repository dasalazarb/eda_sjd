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
AUDIT_COLUMNS = ["correction_number", *KEYS, "source_protocol", "source_file", "row_id_raw",
                 "variable_to_fix", "before_json", "after_json", "reason", "status"]


def load_corrections(path: Path) -> list:
    if not path.exists():
        return []
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON field")
            result[key] = value
        return result
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    except (ValueError, UnicodeError):
        raise ValueError("Invalid manual corrections JSON") from None
    if not isinstance(data, dict) or set(data) != {"corrections"} or not isinstance(data["corrections"], list):
        raise ValueError("Expected a JSON object with a corrections list")
    return data["corrections"]


def _date(value):
    if not isinstance(value, str) or len(value) != 10:
        raise ValueError("Use YYYY-MM-DD for visit dates")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("Use YYYY-MM-DD for visit dates")
    return parsed


def _value(value, series, name):
    if value is not None and (type(value) not in (str, int, float, bool)
                              or (type(value) is float and not math.isfinite(value))):
        raise ValueError("Expected a finite JSON scalar or null")
    if value is None:
        return None
    if name == KEYS[2]:
        _date(value)
    dtype = series.dtype
    if dt.is_datetime64_any_dtype(dtype):
        if not isinstance(value, str):
            raise ValueError("Datetime correction must be a string")
        return pd.Timestamp(value)
    if dt.is_bool_dtype(dtype):
        if type(value) is not bool:
            raise ValueError("Expected a boolean")
    elif dt.is_integer_dtype(dtype):
        if type(value) is not int:
            raise ValueError("Expected an integer")
    elif dt.is_float_dtype(dtype):
        if type(value) not in (int, float):
            raise ValueError("Expected a number")
    elif dt.is_object_dtype(dtype) or dt.is_string_dtype(dtype):
        # Ingest normalizes object columns to stripped strings before this step.
        return str(value).strip()
    else:
        raise ValueError("Unsupported source column type")
    return value


def _json(value):
    if pd.isna(value):
        return "null"
    if hasattr(value, "item"):
        value = value.item()
    return json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)


def apply_manual_corrections(df11: pd.DataFrame, df15: pd.DataFrame, corrections: list):
    """Resolve all edits against the unmodified input; never mutate caller frames."""
    if not corrections:
        return df11, df15, pd.DataFrame(columns=AUDIT_COLUMNS)
    frames = (df11, df15)
    selectors = []
    for frame in frames:
        if not set(KEYS).issubset(frame.columns) or not frame.columns.is_unique:
            raise ValueError("Missing or ambiguous source columns required by manual corrections")
        if not frame.index.is_unique:
            raise ValueError("Source row index must be unique")
        selectors.append((frame[KEYS[0]].astype("string"), frame[KEYS[1]].astype("string"),
                          pd.to_datetime(frame[KEYS[2]], errors="coerce", format="mixed").dt.date))
    edits = []
    seen = set()
    for n, item in enumerate(corrections, 1):
        try:
            if not isinstance(item, dict) or not FIELDS <= set(item) or set(item) - FIELDS - {"reason"}:
                raise ValueError("Missing or unexpected fields")
            patient, interval, visit = (item[key] for key in KEYS)
            if not isinstance(patient, str) or not patient or not isinstance(interval, str) or not interval:
                raise ValueError("Patient and original interval must be nonempty strings")
            dates = visit if isinstance(visit, list) else [visit]
            if not dates:
                raise ValueError("Visit date list cannot be empty")
            dates = [_date(day) for day in dates]
            if len(set(dates)) != len(dates):
                raise ValueError("Duplicate visit date")
            name = item["variable_to_fix"]
            reason = item.get("reason", "")
            if not isinstance(reason, str) or not isinstance(name, str) or "__" not in name or name == KEYS[0]:
                raise ValueError("Expected an existing source field; patient identity is protected")
            for visit in dates:
                matches = [(i, idx) for i, (p, v, d) in enumerate(selectors)
                           for idx in p.index[(p.eq(patient) & v.eq(interval) & d.eq(visit)).fillna(False)]]
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly one source row across both protocols; found {len(matches)}")
                i, idx = matches[0]
                if name not in frames[i].columns:
                    raise ValueError("Target source column does not exist in the matched workbook")
                if (i, idx, name) in seen:
                    raise ValueError("Duplicate correction target")
                value = _value(item["correct_value"], frames[i][name], name)
                seen.add((i, idx, name))
                edits.append((n, i, idx, name, value, reason))
        except (ValueError, TypeError, OverflowError):
            # Do not include source values or patient identifiers in scheduler logs.
            raise ValueError(f"Invalid manual correction #{n}; check fields, types and unique source match") from None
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
