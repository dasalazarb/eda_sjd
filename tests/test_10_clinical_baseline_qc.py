"""Synthetic tests for the diagnostic clinical-baseline QC step."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pandas as pd
import pytest

MODULE_PATH = Path(__file__).parents[1] / "src" / "10_clinical_baseline_qc.py"
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("clinical_baseline_10", MODULE_PATH)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(module)


def episodes() -> pd.DataFrame:
    """Return synthetic episodes covering shifted, same, and absent baselines."""
    return pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p2", "p3"],
            "clinical_episode_id": ["p1_e1", "p1_e2", "p2_e1", "p3_e1"],
            "episode_start_date": [
                "2024-01-01",
                "2024-01-05",
                "2024-02-01",
                "2024-03-01",
            ],
            "clinical_anchor_date": [pd.NaT, "2024-01-06", "2024-02-01", pd.NaT],
            "visit_type": [
                "research_or_procedure_only_candidate",
                "clinical_candidate",
                "clinical_candidate",
                "ambiguous",
            ],
            "clinical_visit": [False, True, True, False],
            "manual_review_required": [False, False, True, False],
            "essdai__essdai_total_score": [pd.NA, 4, 2, pd.NA],
            "esspri_questionnaire__pain": [pd.NA, 3, pd.NA, pd.NA],
            "esspri_questionnaire__dryness": [pd.NA, 4, pd.NA, pd.NA],
            "esspri_questionnaire__fatigue": [pd.NA, 5, pd.NA, pd.NA],
            "visit_summary_form__sjogrens_class": [pd.NA, 1, 2, pd.NA],
        }
    )


def test_build_comparison_uses_first_clinical_anchor() -> None:
    result = module.build_comparison(episodes()).set_index("patient_id")

    assert result.loc["p1", "clinical_baseline_episode_id"] == "p1_e2"
    assert result.loc["p1", "clinical_baseline_date"] == pd.Timestamp("2024-01-06")
    assert result.loc["p1", "days_shifted"] == 5
    assert result.loc["p1", "reason_for_shift"] == "first_episode_research_only"
    assert result.loc["p1", "baseline_pop_classifiable"]
    assert result.loc["p2", "reason_for_shift"] == "same_date"


def test_missing_clinical_baseline_is_flagged_for_review() -> None:
    result = module.build_comparison(episodes()).set_index("patient_id")

    assert pd.isna(result.loc["p3", "clinical_baseline_episode_id"])
    assert result.loc["p3", "reason_for_shift"] == "no_clinical_baseline"
    assert result.loc["p3", "baseline_manual_review_required"]


def test_duplicate_episode_identifier_is_rejected() -> None:
    duplicated = pd.concat([episodes(), episodes().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate patient/episode"):
        module.build_comparison(duplicated)


def test_summary_reports_requested_counts_and_reasons() -> None:
    summary = module.build_summary(module.build_comparison(episodes())).iloc[0]

    assert summary["n_patients"] == 3
    assert summary["n_shifted_baseline"] == 1
    assert summary["n_baseline_with_both"] == 1
    assert summary["n_clinical_but_not_pop_classifiable"] == 1
    assert summary["n_without_clinical_baseline"] == 1
    assert summary["n_reason_first_episode_research_only"] == 1


@pytest.mark.parametrize(
    ("scores", "expected", "status"),
    [
        ([(0, None), (7, 5)], 0, "Unclassified_low_ESSDAI_missing_ESSPRI"),
        ([(None, 0), (7, 5)], 0, "Unclassified_missing_ESSDAI"),
        ([(None, None), (5, None)], 1, "Pop1"),
        ([(None, None), (None, 6), (3, 6), (7, 5)], 1, "Unclassified_missing_ESSDAI"),
        ([(None, None), (124, 11), (3, 4)], 2, "Pop3"),
        ([(-1, 10), (5, 1)], 0, "Unclassified_missing_ESSDAI"),
        ([(None, (0, 0, 11)), (4, 6)], 1, "Pop2"),
        ([(None, None), ("bad", -1)], None, None),
    ],
)
def test_selects_first_clinical_episode_with_a_valid_scale(scores, expected, status):
    template = episodes().iloc[1].to_dict()
    rows = []
    for index, (essdai, esspri) in enumerate(scores):
        components = esspri if isinstance(esspri, tuple) else (esspri,) * 3
        date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=index)
        rows.append({
            **template,
            "clinical_episode_id": f"e{index}",
            "episode_start_date": date,
            "clinical_anchor_date": date,
            module.ESSDAI_TOTAL_COL: essdai,
            **dict(zip(module.ESSPRI_COMPONENT_COLS, components)),
        })
    source = pd.DataFrame(rows[::-1])
    original = source.copy(deep=True)
    result = module.build_comparison(source).iloc[0]
    pd.testing.assert_frame_equal(source, original)
    assert result["original_clinical_baseline_episode_id"] == "e0"
    assert result["n_episodes"] == len(scores)
    if expected is None:
        assert pd.isna(result["clinical_baseline_episode_id"])
        assert result["clinical_baseline_selection_reason"] == "no_eligible_clinical_evaluation"
        assert result["baseline_manual_review_required"]
    else:
        assert result["clinical_baseline_episode_id"] == f"e{expected}"
        assert result["days_shifted_from_original_clinical_baseline"] == expected
        assert result["baseline_pop_status_detailed"] == status


def test_same_day_episodes_use_existing_id_tiebreaker():
    template = episodes().iloc[1].to_dict()
    source = pd.DataFrame([
        {**template, "clinical_episode_id": "e3"},
        {**template, "clinical_episode_id": "e2"},
        {
            **template,
            "clinical_episode_id": "e1",
            module.ESSDAI_TOTAL_COL: None,
            **dict.fromkeys(module.ESSPRI_COMPONENT_COLS),
        },
    ])
    result = module.build_comparison(source).iloc[0]
    assert result["original_clinical_baseline_episode_id"] == "e1"
    assert result["clinical_baseline_episode_id"] == "e2"
    assert result["days_shifted_from_original_clinical_baseline"] == 0
    assert not result["has_later_eligible_clinical_evaluation"]
