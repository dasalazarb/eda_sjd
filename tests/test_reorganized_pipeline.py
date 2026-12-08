"""Verify the reorganized pipeline using only generated inputs in a temporary copy."""

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from cleanup_fixture import write_fixture

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic_pipeline(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("reorganized")
    shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    write_fixture(root)
    return root


def cli(root: Path, name: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args] if name == "-c" else [sys.executable, f"src/{name}.py", *args],
        cwd=root, capture_output=True, text=True,
        env={**os.environ, "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
    )


def test_import_and_help_are_read_only(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    result = cli(tmp_path, "-c", "-c", """
import importlib
from pathlib import Path
import sys
sys.path.insert(0, "src")
for path in sorted(Path("src").glob("*.py")):
    importlib.import_module(path.stem)
""")
    assert result.returncode == 0, result.stderr
    result = cli(tmp_path, "20b_btris_baseline_labs", "--help")
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.iterdir()) == [tmp_path / "src"]
    assert not (tmp_path / "src/__pycache__").exists()


def test_rerun_and_hard_qc_preserve_outputs(synthetic_pipeline: Path) -> None:
    root = synthetic_pipeline
    outputs = root / "outputs"
    result = cli(root, "00_super_main")
    assert result.returncode == 0, result.stderr
    workbooks = sorted((outputs / "tables").glob("*/eda_summary.xlsx"))
    assert len(workbooks) == 4
    expected = {path: pd.read_excel(path, sheet_name=None) for path in workbooks}
    for sheets in expected.values():
        assert {"data_summary", "missing", "cat_dist", "visit_dist", "date_stats"} <= set(sheets)

    log_paths = sorted((outputs / "logs").glob("*/execution.log"))
    assert len(log_paths) == 15
    log_paths[0].write_text("old execution\n")
    result = cli(root, "00_super_main")
    assert result.returncode == 0, result.stderr
    for path, sheets in expected.items():
        second = pd.read_excel(path, sheet_name=None)
        assert list(sheets) == list(second)
        for name, first in sheets.items():
            pd.testing.assert_frame_equal(first, second[name], check_exact=True)
    for path in log_paths:
        log = path.read_text()
        assert f"Script: {path.parent.name}" in log
        assert "Mode: DEFAULT" in log
        assert "old execution" not in log
        assert not any(token in log for token in ("P1001", "P2002", "P3003"))
        assert log.count("| Status: ") == 1
        paths = [
            line.split("] ", 1)[1]
            for line in log.splitlines() if "  [published; " in line
        ]
        assert len(paths) == len(set(paths))
        assert all(Path(path).is_file() for path in paths)
        totals = ast.literal_eval(log.split("Datasets / tables / figures / reports / QC: ")[1].splitlines()[0])
        assert sum(totals.values()) == len(paths) - 1
    assert not (root / "reports").exists()
    assert not (root / "logs").exists()
    assert not list((outputs / "qc/20b_btris_baseline_labs").glob("20_core*"))

    btris = root / "data_analytic/BTRIS"
    qc = outputs / "qc/20b_btris_baseline_labs"
    published = [
        btris / "20b_baseline_lab_selected_long.parquet",
        btris / "20b_baseline_labs_patient_level.parquet",
        *sorted(qc.glob("*.csv")),
        outputs / "qc/20_btris_visit_date_match_report/20_core_interpretation_evidence_qc.csv",
    ]
    valid = {path: path.read_bytes() for path in published}
    bad_labs = root / "mismatched-labs.parquet"
    labs = pd.read_parquet(btris / "20_btris_lab_records_long.parquet")
    labs["clinical_baseline_date"] += pd.offsets.Day(1)
    labs.to_parquet(bad_labs, index=False)

    result = cli(root, "20b_btris_baseline_labs", "--labs", str(bad_labs))
    assert result.returncode != 0
    assert "hard QC failed" in result.stderr
    assert {path: path.read_bytes() for path in published} == valid
    assert set(qc.glob("*.csv")) == {path for path in valid if path.parent == qc} | {qc / "failed_qc.csv"}
    assert pd.read_csv(qc / "failed_qc.csv")["n_violations"].sum() > 0
    failed_log = (outputs / "logs/20b_btris_baseline_labs/execution.log").read_text()
    assert "Status: FAILED" in failed_log
    assert "[failed diagnostic; QC]" in failed_log


@pytest.mark.parametrize("alias", ["parquet", "csv", "companion", "symlink", "hardlink", "workbook"])
def test_codebook_rejects_every_route_to_public_files(tmp_path: Path, alias: str) -> None:
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    analytic = tmp_path / "data_analytic"
    analytic.mkdir()
    (analytic / "nested").mkdir()
    base = analytic / "visits_long_collapsed_by_interval_codebook_corrected"
    parquet, csv = (base.with_suffix(extension) for extension in (".parquet", ".csv"))
    parquet.write_bytes(b"published parquet")
    csv.write_bytes(b"published csv")
    flag = "--corrected-output-path"
    if alias == "parquet":
        attempted = analytic / "nested" / ".." / parquet.name
    elif alias == "csv":
        attempted = csv
    elif alias == "companion":
        attempted = base.with_suffix(".xlsx")
    elif alias in {"symlink", "hardlink"}:
        attempted = tmp_path / "alias.parquet"
        if alias == "symlink":
            attempted.symlink_to(parquet)
        else:
            attempted.hardlink_to(parquet)
    else:
        flag, attempted = "--output-path", csv
    result = cli(tmp_path, "11_codebook_value_audit", flag, str(attempted))
    assert result.returncode != 0
    assert "reserved for 09b_merge_essdai_versions.py" in result.stderr
    assert parquet.read_bytes() == b"published parquet"
    assert csv.read_bytes() == b"published csv"


def test_codebook_writes_candidate_and_reports_missing_history(tmp_path: Path) -> None:
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    result = cli(tmp_path, "11_codebook_value_audit")
    assert result.returncode != 0
    assert "Missing historical Codebook input" in result.stderr

    history = tmp_path / "history.parquet"
    pd.DataFrame({"form__question": ["Yes"]}).to_parquet(history, index=False)
    rules = tmp_path / "codebook.xlsx"
    pd.DataFrame({
        "FORM_NAME__QUESTION_NAME": ["form__question"],
        "DISPLAY": ["Yes"], "CODEVALUE": ["1"], "ANSWER_RANGE": [None],
    }).to_excel(rules, sheet_name="Consolidated_Codebook", index=False)
    result = cli(
        tmp_path, "11_codebook_value_audit", "--collapsed-path", str(history), "--codebook-path", str(rules),
    )
    assert result.returncode == 0, result.stderr
    candidate = tmp_path / "outputs/qc/11_codebook_value_audit"
    assert sorted(path.suffix for path in candidate.iterdir()) == [".csv", ".parquet", ".xlsx"]
    assert not (tmp_path / "data_analytic").exists()
