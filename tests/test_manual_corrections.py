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
