"""Baseline laboratory features, sources, and result vocabularies."""

from __future__ import annotations


REQUIRED_LAB_COLUMNS = {
    "patient_id",
    "has_clinical_baseline",
    "clinical_baseline_episode_id",
    "clinical_baseline_date",
    "days_from_clinical_baseline",
    "order_name_original",
    "order_name_canonical",
    "cluster_name_original",
    "cluster_name_canonical",
    "mapping_status",
    "canonical_analyte",
    "lab_family",
    "analytic_role",
    "semantic_mapping_status",
    "lab_date",
    "result_raw",
    "result_numeric",
    "result_text",
    "unit",
    "reference_low",
    "reference_high",
    "reference_operator",
    "reference_bound",
    "reference_range_raw",
    "reference_range_parse_status",
    "reported_interpretation",
    "result_status",
    "result_valid_for_analysis",
    "invalid_result_reason",
    "source_protocol",
    "source_file",
}
OPTIONAL_PROVENANCE = [
    "specimen_datetime",
    "specimen_type",
    "order_identifier",
    "assay",
    "observation_identifier",
    "result_numeric_exact",
    "result_operator",
    "result_numeric_bound",
    "observation_comment",
    "observation_note",
]
FEATURES = (
    "anti_ro_ssa",
    "anti_la_ssb",
    "ana",
    "rheumatoid_factor",
    "cryoglobulinemia",
    "low_c4",
    "leukopenia",
)
STABLE_SOURCES = {
    "anti_ro_ssa": ("anti_ro_ssa",),
    "anti_la_ssb": ("anti_la_ssb",),
    "ana": ("ana_status", "ana_hep2_status"),
    "rheumatoid_factor": ("rheumatoid_factor",),
}
DYNAMIC_SOURCES = {
    "cryoglobulinemia": "cryoglobulins",
    "low_c4": "complement_c4",
    "leukopenia": "wbc",
}
CORE_INPUT_EVIDENCE_MODES = {
    "anti_ro_ssa": "positive",
    "anti_la_ssb": "positive",
    "ana_status": "positive",
    "ana_hep2_status": "positive",
    "rheumatoid_factor": "positive",
    "cryoglobulins": "positive",
    "complement_c4": "low",
    "wbc": "low",
}
WIDE_NAMES = {
    "anti_ro_ssa": "baseline_anti_ro_ssa",
    "anti_la_ssb": "baseline_anti_la_ssb",
    "ana": "baseline_ana",
    "rheumatoid_factor": "baseline_rf",
    "cryoglobulinemia": "baseline_cryoglobulinemia",
    "low_c4": "baseline_low_c4",
    "leukopenia": "baseline_leukopenia",
}
POSITIVE = {"positive", "pos", "detected", "reactive"}
NEGATIVE = {
    "negative",
    "neg",
    "not detected",
    "not detectable",
    "nonreactive",
    "non reactive",
}
LOW = {"low", "below normal", "decreased"}
NORMAL_HIGH = {"normal", "high", "within normal limits", "within range"}
FINAL = {"final", "verified"}

ANA_STATUS_SOURCES = {"ana_status", "ana_hep2_status"}
