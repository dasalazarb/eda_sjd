import json
from pathlib import Path

import pandas as pd
import pytest

from src._internal.manual_corrections import apply_manual_corrections, load_corrections


def source(protocol, patient="001", interval="Original"):
    return pd.DataFrame({"ids__patient_record_number": [patient], "ids__interval_name": [interval],
                         "ids__visit_date": ["2020-01-15 12:00:00"],
                         "essdai__essdai_total_score": ["3"],
                         "esspri_questionnaire__dryness": [7], "source_protocol": [protocol],
                         "source_file": [f"{protocol}.xlsx"], "row_id_raw": [f"{protocol}_0000000"]})


def edit(name="essdai__essdai_total_score", value=12, **kwargs):
    return {"ids__patient_record_number": "001", "ids__interval_name": "Original",
            "ids__visit_date": "2020-01-15", "variable_to_fix": name,
            "correct_value": value, **kwargs}


def test_batch_preserves_sources_and_uses_original_selectors():
    a, b = source("11D"), source("15D", "002")
    edits = [edit("ids__interval_name", "Corrected"), edit(),
             edit("esspri_questionnaire__dryness", None, ids__patient_record_number="002")]
    x, y, audit = apply_manual_corrections(a, b, edits)
    assert x["ids__interval_name"].tolist() == ["Corrected"]
    assert x["essdai__essdai_total_score"].tolist() == ["12"]
    assert y["esspri_questionnaire__dryness"].isna().all()
    assert list(x.columns) == list(a.columns) and list(y.columns) == list(b.columns)
    assert audit.source_protocol.tolist() == ["11D", "11D", "15D"]
    assert audit.status.tolist() == ["APPLIED"] * 3
    pd.testing.assert_frame_equal(a, source("11D"))
    pd.testing.assert_frame_equal(b, source("15D", "002"))


@pytest.mark.parametrize("bad", [edit(ids__patient_record_number="1"), edit("unknown__field"),
    edit("ids__patient_record_number", "002"), edit("esspri_questionnaire__dryness", "bad"),
    edit(value=float("inf")), edit(ids__visit_date="2020-99-15"), edit()])
def test_invalid_batch_is_rejected(bad):
    a, b = source("11D"), source("15D", "002")
    with pytest.raises(ValueError, match="correction #2"):
        apply_manual_corrections(a, b, [edit(), bad])
    pd.testing.assert_frame_equal(a, source("11D"))


def test_ambiguous_across_protocols():
    with pytest.raises(ValueError, match="correction #1"):
        apply_manual_corrections(source("11D"), source("15D"), [edit()])


def test_absent_empty_and_invalid_json(tmp_path: Path):
    path = tmp_path / "manual_corrections.local.json"
    assert load_corrections(path) == []
    path.write_text(json.dumps({"corrections": []}))
    assert load_corrections(path) == []
    a, b = source("11D"), source("15D")
    x, y, audit = apply_manual_corrections(a, b, [])
    assert x is a and y is b and audit.empty
    path.write_text('{"corrections": [], "corrections": []}')
    with pytest.raises(ValueError):
        load_corrections(path)


def multiple_dates():
    a = source("11D")
    b = source("15D")
    b["ids__visit_date"] = "2020-01-16 09:00:00"
    return a, b


def test_multiple_dates_across_protocols():
    a, b = multiple_dates()
    x, y, audit = apply_manual_corrections(a, b, [
        edit("esspri_questionnaire__dryness", 4,
             ids__visit_date=["2020-01-15", "2020-01-16"])
    ])
    assert x["esspri_questionnaire__dryness"].tolist() == [4]
    assert y["esspri_questionnaire__dryness"].tolist() == [4]
    assert audit.correction_number.tolist() == [1, 1]
    assert audit.source_protocol.tolist() == ["11D", "15D"]
    assert audit.status.tolist() == ["APPLIED", "APPLIED"]
    assert a["esspri_questionnaire__dryness"].tolist() == [7]
    assert b["esspri_questionnaire__dryness"].tolist() == [7]


def test_multiple_dates_within_protocol_and_null():
    a, b = multiple_dates()
    second = a.copy()
    second["ids__visit_date"] = "2020-01-17"
    second["row_id_raw"] = "11D_0000001"
    a = pd.concat([a, second], ignore_index=True)
    x, y, audit = apply_manual_corrections(a, b, [
        edit("esspri_questionnaire__dryness", None,
             ids__visit_date=["2020-01-15", "2020-01-17"])
    ])
    assert x["esspri_questionnaire__dryness"].isna().all()
    pd.testing.assert_frame_equal(y, b)
    assert len(audit) == 2


@pytest.mark.parametrize("dates", [[], ["2020-01-15", "2020-01-15"],
    ["2020-01-15", "2020-01-18"], ["2020-01-15", "invalid"],
    ["2020-01-15", None]])
def test_invalid_date_list_rejects_entire_batch(dates):
    a, b = multiple_dates()
    before_a, before_b = a.copy(), b.copy()
    with pytest.raises(ValueError, match="correction #1"):
        apply_manual_corrections(a, b, [edit(ids__visit_date=dates)])
    pd.testing.assert_frame_equal(a, before_a)
    pd.testing.assert_frame_equal(b, before_b)


def test_ambiguous_date_in_list_rejects_entire_batch():
    a, b = multiple_dates()
    a = pd.concat([a, b], ignore_index=True)
    with pytest.raises(ValueError, match="correction #1"):
        apply_manual_corrections(a, b, [
            edit(ids__visit_date=["2020-01-15", "2020-01-16"])
        ])


def test_overlapping_date_list_and_single_date_rejected():
    a, b = multiple_dates()
    with pytest.raises(ValueError, match="correction #2"):
        apply_manual_corrections(a, b, [
            edit(ids__visit_date=["2020-01-15", "2020-01-16"]), edit()
        ])


def test_diagnostic_reports_match_counts_without_identifiers():
    a, b = multiple_dates()
    with pytest.raises(ValueError) as error:
        apply_manual_corrections(a, b, [
            edit(ids__visit_date=["2020-01-15", "2020-01-18"])
        ])
    message = str(error.value)
    assert "correction #1, date #2" in message
    assert "found 0" in message
    assert "patient=(1, 1)" in message
    assert "patient+interval=(1, 1)" in message
    assert "patient+date=(0, 0)" in message
    assert "2020-01-18" not in message and "001" not in message


def test_diagnostic_reports_ambiguous_date_counts():
    a, b = source("11D"), source("15D")
    with pytest.raises(ValueError, match=r"found 2.*patient\+interval\+date=\(1, 1\)"):
        apply_manual_corrections(a, b, [edit()])


def test_diagnostic_reports_missing_target_without_echoing_input():
    a, b = multiple_dates()
    with pytest.raises(ValueError) as error:
        apply_manual_corrections(a, b, [edit("sensitive__unknown")])
    assert "Target source column does not exist" in str(error.value)
    assert "sensitive__unknown" not in str(error.value)


def test_explicit_all_matches_across_dates_and_protocols():
    a, b = multiple_dates()
    duplicate = b.copy()
    duplicate["row_id_raw"] = "15D_0000001"
    b = pd.concat([b, duplicate], ignore_index=True)
    x, y, audit = apply_manual_corrections(a, b, [
        edit("esspri_questionnaire__dryness", 4,
             ids__visit_date=["2020-01-15", "2020-01-16"],
             apply_to_all_matches=True)
    ])
    assert x["esspri_questionnaire__dryness"].tolist() == [4]
    assert y["esspri_questionnaire__dryness"].tolist() == [4, 4]
    assert audit.row_id_raw.tolist() == ["11D_0000000", "15D_0000000", "15D_0000001"]
    assert audit.status.tolist() == ["APPLIED"] * 3
    assert audit.correction_number.tolist() == [1] * 3
    assert a["esspri_questionnaire__dryness"].tolist() == [7]
    assert b["esspri_questionnaire__dryness"].tolist() == [7, 7]


def test_explicit_all_matches_same_date_both_protocols():
    a, b = source("11D"), source("15D")
    x, y, audit = apply_manual_corrections(a, b, [edit(apply_to_all_matches=True)])
    assert x["essdai__essdai_total_score"].tolist() == ["12"]
    assert y["essdai__essdai_total_score"].tolist() == ["12"]
    assert len(audit) == 2


@pytest.mark.parametrize("flag", [False, "true", 1, None])
def test_all_matches_requires_explicit_boolean_true(flag):
    with pytest.raises(ValueError, match="correction #1"):
        apply_manual_corrections(source("11D"), source("15D"),
                                 [edit(apply_to_all_matches=flag)])


def test_all_matches_still_rejects_missing_date():
    a, b = source("11D"), source("15D")
    with pytest.raises(ValueError, match="date #2.*found 0"):
        apply_manual_corrections(a, b, [
            edit(ids__visit_date=["2020-01-15", "2020-01-18"],
                 apply_to_all_matches=True)
        ])
    assert a["essdai__essdai_total_score"].tolist() == ["3"]
    assert b["essdai__essdai_total_score"].tolist() == ["3"]


def test_all_matches_still_rejects_overlapping_targets():
    a, b = source("11D"), source("15D")
    with pytest.raises(ValueError, match="correction #2.*Duplicate correction target"):
        apply_manual_corrections(a, b, [
            edit(apply_to_all_matches=True), edit(apply_to_all_matches=True)
        ])


def test_duplicate_target_reports_previous_entry_and_date():
    a, b = multiple_dates()
    with pytest.raises(ValueError) as error:
        apply_manual_corrections(a, b, [
            edit(ids__visit_date=["2020-01-15", "2020-01-16"]),
            edit(value=8, ids__visit_date="2020-01-16"),
        ])
    message = str(error.value)
    assert "correction #2, date #1" in message
    assert "already requested by correction #1, date #2" in message
    assert "001" not in message and "2020-01-16" not in message
    assert a["essdai__essdai_total_score"].tolist() == ["3"]
    assert b["essdai__essdai_total_score"].tolist() == ["3"]
