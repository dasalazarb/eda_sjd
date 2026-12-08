from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
MODULE_PATH = REPO_ROOT / "src" / "09_interval_collapse_audit.py"
spec = importlib.util.spec_from_file_location("interval_collapse_audit", MODULE_PATH)
interval_collapse_audit = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = interval_collapse_audit
assert spec.loader is not None
spec.loader.exec_module(interval_collapse_audit)


def test_merge_same_date_intervals_prefers_non_natural_history_values() -> None:
    collapsed = pd.DataFrame(
        {
            "ids__patient_record_number": ["P1", "P1"],
            "ids__interval_name": [
                "Natural History Protocol 478 Interval",
                "Year 1",
            ],
            "ids__visit_date": ["2015-05-13", "2015-05-13 | 2015-05-18"],
            "vital_signs__pulse": ["70", "80"],
            "lab__result": ["positive", "negative"],
        }
    )

    result, report = interval_collapse_audit._merge_same_date_intervals(
        collapsed,
        subject_col="ids__patient_record_number",
        interval_col="ids__interval_name",
        visit_date_col="ids__visit_date",
    )

    assert len(result) == 1
    merged = result.iloc[0]
    assert merged["ids__interval_name"] == "Year 1"
    assert merged["vital_signs__pulse"] == "80"
    assert merged["lab__result"] == "negative | positive"
    assert report.loc[0, "action"] == "merged_prefer_non_natural_history"


def test_merge_same_date_intervals_keeps_two_natural_history_rows() -> None:
    collapsed = pd.DataFrame(
        {
            "ids__patient_record_number": ["P1", "P1"],
            "ids__interval_name": [
                "Natural History Protocol 478 Interval",
                "Natural History Protocol 478 Interval",
            ],
            "ids__visit_date": ["2015-05-13", "05/13/2015"],
        }
    )

    result, report = interval_collapse_audit._merge_same_date_intervals(
        collapsed,
        subject_col="ids__patient_record_number",
        interval_col="ids__interval_name",
        visit_date_col="ids__visit_date",
    )

    assert len(result) == 2
    assert set(report["action"]) == {"not_merged_both_natural_history"}


def test_merge_same_date_intervals_ignores_invalid_dates() -> None:
    collapsed = pd.DataFrame(
        {
            "ids__patient_record_number": ["P1", "P1"],
            "ids__interval_name": [
                "Natural History Protocol 478 Interval",
                "Year 1",
            ],
            "ids__visit_date": ["not a date", "2015-05-13"],
        }
    )

    result, report = interval_collapse_audit._merge_same_date_intervals(
        collapsed,
        subject_col="ids__patient_record_number",
        interval_col="ids__interval_name",
        visit_date_col="ids__visit_date",
    )

    assert len(result) == 2
    assert report.empty


def _legacy_audits(frame, keys, excluded, limit=25):
    """Small reference using the original group-wise definitions."""
    mod = interval_collapse_audit
    repeated = frame.groupby(keys).size().gt(1)
    rows, examples = [], []
    for col in frame:
        if col in excluded:
            continue
        grouped = mod._normalize_missing_values(frame[col]).groupby([frame[k] for k in keys])
        n = grouped.apply(lambda s: s.notna().sum())
        distinct = grouped.apply(lambda s: s.dropna().nunique())
        affected = int((repeated & (n > 0)).sum())
        conflicts = int((repeated & (distinct > 1)).sum())
        complementary = int((repeated & (n > 0) & (distinct == 1)).sum())
        rows.append(dict(variable=col, groups_with_repeated_rows=int(repeated.sum()),
                         affected_groups=affected, complementary_groups=complementary,
                         conflict_groups=conflicts,
                         pct_conflict_among_affected=round(100 * conflicts / affected if affected else 0.0, 2),
                         pct_complementary_among_affected=round(100 * complementary / affected if affected else 0.0, 2)))
        count = 0
        for key, group in frame.groupby(keys, sort=False):
            if len(group) <= 1:
                continue
            unique = sorted({str(v).strip() for v in mod._normalize_missing_values(group[col]).dropna()})
            if len(unique) > 1:
                examples.append({**dict(zip(keys, key)), "variable": col,
                                 "observed_values": " | ".join(unique),
                                 "collapsed_value": mod._collapse_column(group[col])})
                count += 1
                if count >= limit:
                    break
    return (pd.DataFrame(rows).sort_values(
        ["conflict_groups", "complementary_groups", "affected_groups"], ascending=False),
        pd.DataFrame(examples, columns=[*keys, "variable", "observed_values", "collapsed_value"]))


def _mixed_visits():
    return pd.DataFrame({
        "patient": ["B", "A", "B", "B", "A", "B", "C", None],
        "interval": ["2", "1", "1", "2", "1", "1", "1", "1"],
        "text": [" yes ", "NA", "x", "no", "yes", "y", "single", "ignored"],
        "number": [0.0, 1.0, 5.0, -0.0, 1.0, 8.0, 2.0, 3.0],
        "nullable": pd.Series([1, pd.NA, 3, 2, 4, pd.NA, 1, 9], dtype="Int64"),
        "date": pd.to_datetime(["2020-01-01", None, "2020-01-01", "2020-01-02",
                                "2020-01-03", "2020-01-01", None, "2020-02-01"]),
        "string": pd.Series(["a", "N/A", "b", "c", "x", "b", pd.NA, "z"], dtype="string"),
        "ids__age_at_visit": ["10", "20", "7,5", "11 | 12", "unknown", "9", "?", "99"],
        "empty": [None] * 8,
    })


def test_optimized_audits_equal_original_with_mixed_types():
    frame = _mixed_visits()
    keys = ["patient", "interval"]
    for limit in (1, 25):
        expected = _legacy_audits(frame, keys, set(keys), limit)
        actual = interval_collapse_audit._build_audits(frame, keys, set(keys), limit)
        for a, b in zip(actual, expected):
            pd.testing.assert_frame_equal(a, b)


def test_optimized_audits_equal_original_without_repeated_groups():
    keys = ["patient", "interval"]
    frame = _mixed_visits().drop_duplicates(keys)
    for a, b in zip(interval_collapse_audit._build_audits(frame, keys, set(keys)),
                    _legacy_audits(frame, keys, set(keys))):
        pd.testing.assert_frame_equal(a, b)


def test_optimized_collapse_equal_original():
    mod = interval_collapse_audit
    keys = ["patient", "interval"]
    frame = _mixed_visits().sort_values(keys)
    agg = {col: mod._collapse_age_at_visit_column if col.endswith("age_at_visit")
           else mod._collapse_column for col in frame if col not in keys}
    expected = frame.groupby(keys, as_index=False).agg(agg)
    pd.testing.assert_frame_equal(mod._collapse_visits(frame, keys), expected)
