"""Episode reconstruction constants and QC filenames."""

from __future__ import annotations

from common import MISSING_TOKENS


MERGE_AUDIT_FILENAME = "08c_merge_decision_audit.csv"
VALUE_CONFLICTS_FILENAME = "08c_value_conflicts.csv"
MERGE_INCOMPATIBILITIES_FILENAME = "08c_merge_incompatibilities.csv"
MERGE_SUMMARY_FILENAME = "08c_merge_summary.csv"
LONG_SPANS_FILENAME = "08c_long_interval_spans.csv"
OPTIONAL_PAIRS_FILENAME = "08c_optional_pair_candidates.csv"
OPTIONAL_CLUSTERS_FILENAME = "08c_optional_clusters.csv"
OPTIONAL_ADJUDICATION_FILENAME = "08c_optional_adjudication.csv"
UNRESOLVED_FILENAME = "08c_unresolved_assignments.csv"
PROVENANCE_FILENAME = "08c_source_value_provenance.parquet"
DATE_DISCREPANCIES_FILENAME = "08c_date_discrepancies.csv"
PERFORMANCE_FILENAME = "08c_performance_metrics.json"
NATURAL_HISTORY = "natural history protocol 478 interval"
OPTIONAL_NEAR_DAYS = 14
OPTIONAL_COMPATIBLE_DAYS = 180
OPTIONAL_LONG_GAP_DAYS = 365
PHASE_ORDER = {
    "Phase 1: Initial Full Evaluation": 1,
    "Phase 1: Second Full Evaluation": 2,
    "Phase 1: Final Full (Third Full) Evaluation": 3,
    "Phase 2: 4th Full Evaluation": 4,
    "Phase 2: 5th Full Evaluation": 5,
}
NORMALIZED_PHASE_ORDER = {name.casefold(): order for name, order in PHASE_ORDER.items()}
MISSING_UPPER = {str(value).strip().upper() for value in MISSING_TOKENS}
DATE_TERMS = ("date", "datetime", "time_24_hour", "timestamp")
TECHNICAL_COLUMNS = {
    "patient_id", "row_id_raw", "interval_name", "interval_normalized",
    "collection_date", "collection_year", "clinical_episode_id", "_source_order",
    "atomic_activity_unit_id", "daily_activity_unit_id", "row_ids_involved",
    "interval_names_involved", "assignment_rule", "merge_stage", "merge_rule",
    "manual_review_required", "manual_review_reason", "representative_interval",
    "representative_date", "episode_precedence", "optional_cluster_id",
    "optional_adjudication", "visit_type", "clinical_visit", "source_file",
    "source_protocol", "origin",
}
COMPONENT_PATTERNS = {
    "essdai": ("essdai",), "esspri": ("esspri",),
    "systems_review": ("systems_review", "systems review"),
    "visit_summary": ("visit_summary", "visit summary"),
    "eye_examination": ("eye_examination", "eye exam", "ocular"),
    "salivary_flow": ("salivary_flow", "salivary flow"),
    "oral_examination": ("oral_examination", "oral exam"),
    "physical_examination": ("physical_examination", "physical exam"),
}
MANIFEST_FLAG_COLUMNS = (
    "cross_interval_merge", "cross_year_merge", "long_interval_span_warning",
    "possible_date_entry_error", "optional_adjudication", "optional_cluster_ids",
    "episode_span_days", "manual_review_required", "manual_review_reason",
    "visit_type", "clinical_visit",
)
