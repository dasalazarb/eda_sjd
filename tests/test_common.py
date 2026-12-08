"""Tests for shared pipeline utilities."""

from pathlib import Path

import pandas as pd
import pytest

from src.common import merge_sheet_dicts, write_eda_sheets_xlsx


def test_workbook_combines_current_datasets_and_replaces_previous_run(tmp_path: Path) -> None:
    workbook = tmp_path / "eda_summary.xlsx"
    first = {"data_summary": pd.DataFrame({"value": [1]}), "old": pd.DataFrame()}
    write_eda_sheets_xlsx(workbook, first)

    sheets = merge_sheet_dicts(
        {"data_summary": pd.DataFrame({"value": [2]})},
        {"data_summary": pd.DataFrame({"value": [3]})},
    )
    write_eda_sheets_xlsx(workbook, sheets)
    assert list(pd.read_excel(workbook, sheet_name=None)) == ["data_summary"]
    assert pd.read_excel(workbook, sheet_name="data_summary")["value"].tolist() == [2, 3]


def test_empty_workbook_does_not_create_output_directory(tmp_path: Path) -> None:
    workbook = tmp_path / "tables" / "eda_summary.xlsx"
    assert write_eda_sheets_xlsx(workbook, {}) == workbook
    assert not workbook.parent.exists()


def test_workbook_keeps_original_if_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workbook = tmp_path / "eda_summary.xlsx"
    sheets = {"data_summary": pd.DataFrame({"value": [1]})}
    write_eda_sheets_xlsx(workbook, sheets)
    original_content = workbook.read_bytes()

    original_write = pd.DataFrame.to_excel

    def fail_after_writing(frame, *args, **kwargs) -> None:
        original_write(frame, *args, **kwargs)
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(pd.DataFrame, "to_excel", fail_after_writing)
    with pytest.raises(RuntimeError, match="simulated write failure"):
        write_eda_sheets_xlsx(workbook, sheets)
    assert workbook.read_bytes() == original_content
    assert list(tmp_path.iterdir()) == [workbook]


def test_batch_rolls_back_replaced_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src import common

    first = tmp_path / "first.csv"
    second = tmp_path / "second.parquet"
    first.write_bytes(b"old first")
    second.write_bytes(b"old second")
    replace = common.os.replace

    def fail_on_second(source: Path, destination: Path) -> None:
        if destination == second:
            raise OSError("simulated replace failure")
        replace(source, destination)

    monkeypatch.setattr(common.os, "replace", fail_on_second)
    with common.OutputBatch() as files:
        files.stage(first, "datasets", lambda path: path.write_bytes(b"new first"))
        files.stage(second, "datasets", lambda path: path.write_bytes(b"new second"))
        with pytest.raises(OSError, match="simulated replace failure"):
            files.publish()

    assert first.read_bytes() == b"old first"
    assert second.read_bytes() == b"old second"
    assert set(tmp_path.iterdir()) == {first, second}


def test_workbook_preserves_evidence_when_replacing_a_corrupt_file(tmp_path: Path) -> None:
    workbook = tmp_path / "eda_summary.xlsx"
    workbook.write_bytes(b"corrupt workbook")
    with pytest.warns(RuntimeWarning, match="Preserved the corrupt workbook"):
        write_eda_sheets_xlsx(workbook, {"data_summary": pd.DataFrame({"value": [1]})})
    assert (tmp_path / "eda_summary.xlsx.corrupt").read_bytes() == b"corrupt workbook"
    assert pd.read_excel(workbook)["value"].tolist() == [1]
