"""Resolve laboratory semantics against the approved pair reference."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from btris_lab_harmonization import CLUSTER_NAME_ALIASES, ORDER_NAME_ALIASES, recovery_order_aliases, raw_lab_units

from .config import EXPECTED_PAIR_COUNT
from .normalization import _resolve


# Semantic assignments are deliberately exact pair mappings.  The authoritative
# 256-row pair inventory is supplied separately so additions never require fuzzy
# matching or silently change analyte meaning.
SEMANTIC_OVERRIDES = {
    ("Anti-Nuclear Antibody", "Antinuclear Antibody (ANA) (Blood)"): (
        "ana_status",
        "stable_autoimmune",
        "core",
    ),
    (
        "ANA Hep-2 Substrate, IgG",
        "Antinuclear Antibody (ANA) HEp-2 Substrate (Blood)",
    ): ("ana_hep2_status", "stable_autoimmune", "core"),
    (
        "ANA Hep-2 Substrate, IgG",
        "Antinuclear Antibody (ANA) HEp-2 Substrate Titer (Blood)",
    ): ("ana_hep2_titer", "stable_autoimmune", "core"),
    (
        "ANA Hep-2 Substrate, IgG",
        "Antinuclear Antibody (ANA) HEp-2 Substrate Pattern (Blood)",
    ): ("ana_hep2_pattern", "stable_autoimmune", "core"),
    (
        "ANA Hep-2 Substrate, IgG",
        "Antinuclear Antibody (ANA) HEp-2 Cytoplasmic Pattern (Blood)",
    ): ("ana_hep2_cytoplasmic_pattern", "stable_autoimmune", "supporting"),
    ("ENA Evaluation", "SS-A/Ro Ab, IgG (Blood)"): (
        "anti_ro_ssa",
        "stable_autoimmune",
        "core",
    ),
    ("ENA Evaluation", "SS-B/La Ab, IgG (Blood)"): (
        "anti_la_ssb",
        "stable_autoimmune",
        "core",
    ),
    ("C3/C4", "Complement C4 (Blood)"): (
        "complement_c4",
        "dynamic_immunologic",
        "core",
    ),
    ("C3/C4", "Complement C3 (Blood)"): (
        "complement_c3",
        "dynamic_immunologic",
        "supporting",
    ),
    ("CBC + Diff", "WBC (Blood)"): ("wbc", "dynamic_hematologic", "core"),
    ("Rheumatoid Factor", "Rheumatoid Factor (Blood)"): (
        "rheumatoid_factor",
        "stable_autoimmune",
        "core",
    ),
    ("Cryoglobulins", "Cryoglobulins (Blood)"): (
        "cryoglobulins",
        "dynamic_immunologic",
        "core",
    ),
    ("Ro52 & Ro60 Antibodies, IgG", "SS-Ro52 Ab, IgG (Blood)"): (
        "anti_ro52",
        "stable_autoimmune",
        "supporting",
    ),
    ("Ro52 & Ro60 Antibodies, IgG", "SS-Ro60 Ab, IgG (Blood)"): (
        "anti_ro60",
        "stable_autoimmune",
        "supporting",
    ),
}
# Exact cluster semantics may be shared by several approved order/source pairs.  They
# are applied only after an exact reference-pair match; they never make a pair valid.
CLUSTER_SEMANTICS = {
    "Neutrophil Abs (Blood)": ("anc", "dynamic_hematologic", "supporting"),
    "Lymphocytes Abs (Blood)": (
        "lymphocyte_count",
        "dynamic_hematologic",
        "supporting",
    ),
    "Hemoglobin (Blood)": ("hemoglobin", "dynamic_hematologic", "supporting"),
    "Platelet Count (Blood)": ("platelet_count", "dynamic_hematologic", "supporting"),
    "Hematocrit (Blood)": ("hematocrit", "dynamic_hematologic", "supporting"),
    "RBC (Blood)": ("rbc", "dynamic_hematologic", "supporting"),
    "Creatinine (Blood)": ("creatinine", "dynamic_renal_metabolic", "supporting"),
    "eGFR CKD-EPI 2021 Creatinine-Based (Blood)": (
        "egfr_ckd_epi_2021",
        "dynamic_renal_metabolic",
        "supporting",
    ),
    "eGFR (African-American) (Blood)": (
        "egfr_legacy_african_american",
        "dynamic_renal_metabolic",
        "context",
    ),
    "eGFR (non-African-American) (Blood)": (
        "egfr_legacy_non_african_american",
        "dynamic_renal_metabolic",
        "context",
    ),
    "BUN (Blood)": ("bun", "dynamic_renal_metabolic", "supporting"),
    "Glucose (Blood)": ("glucose", "dynamic_renal_metabolic", "context"),
    "Protein, Qualitative (Urinalysis)": (
        "urine_protein_qualitative",
        "dynamic_renal_urinary",
        "supporting",
    ),
    "RBC (Urinalysis)": ("urine_rbc", "dynamic_renal_urinary", "supporting"),
    "WBC (Urinalysis)": ("urine_wbc", "dynamic_renal_urinary", "supporting"),
    "Hemoglobin (Urinalysis)": (
        "urine_hemoglobin",
        "dynamic_renal_urinary",
        "supporting",
    ),
    "Specific Gravity (Urinalysis)": (
        "urine_specific_gravity",
        "dynamic_renal_urinary",
        "supporting",
    ),
    "WBC Casts (Urinalysis)": (
        "urine_wbc_casts",
        "dynamic_renal_urinary",
        "supporting",
    ),
    "Granular Casts (Urinalysis)": (
        "urine_granular_casts",
        "dynamic_renal_urinary",
        "supporting",
    ),
    "IgG (Blood)": ("igg", "dynamic_immunologic", "supporting"),
    "IgA (Blood)": ("iga", "dynamic_immunologic", "supporting"),
    "IgM (Blood)": ("igm", "dynamic_immunologic", "supporting"),
    "Cryoglobulins, IFE (Blood)": (
        "cryoglobulins_ife",
        "dynamic_immunologic",
        "supporting",
    ),
}
# Clinically useful non-core analytes. Pair-specific entries take precedence over
# cluster entries where the same observation label has a different assay meaning.
PAIR_SEMANTICS = {
    ("ESR", "ESR (Blood)"): ("esr", "dynamic_inflammatory", "exploratory"),
    (
        "CRP, High Sensitivity, Comprehensive",
        "C-Reactive Protein, High Sensitivity (Blood)",
    ): ("crp_high_sensitivity", "dynamic_inflammatory", "exploratory"),
    ("Mineral Panel", "Albumin (Blood)"): (
        "albumin",
        "dynamic_renal_metabolic",
        "supporting",
    ),
    ("Protein, Total", "Protein Total (Blood)"): (
        "protein_total",
        "dynamic_metabolic",
        "context",
    ),
    ("Immunofixation Electrophoresis, Serum", "Protein Total (Blood)"): (
        "protein_total",
        "dynamic_immunologic",
        "supporting",
    ),
    ("Anti-Endomysial IgA Antibody", "Endomysial IgA Ab, serum (Blood)"): (
        "anti_endomysial_iga",
        "stable_autoimmune",
        "context",
    ),
    ("Angiotensin Converting Enzyme", "Angiotensin Conv.Enzyme (Blood)"): (
        "angiotensin_converting_enzyme",
        "dynamic_diagnostic_context",
        "exploratory",
    ),
    ("Thyroid Stimulating Hormone", "TSH (Blood)"): (
        "tsh",
        "chronic_endocrine",
        "context",
    ),
    ("Vitamin D, 25 Hydroxy, Total", "Vitamin D 25-Hydroxy Total (Blood)"): (
        "vitamin_d_25oh_total",
        "chronic_nutritional",
        "context",
    ),
}


CLUSTER_SEMANTICS.update(
    {
        "ALT (Blood)": ("alt", "dynamic_hepatic", "supporting"),
        "AST (Blood)": ("ast", "dynamic_hepatic", "supporting"),
        "Alkaline Phosphatase (Blood)": (
            "alkaline_phosphatase",
            "dynamic_hepatic",
            "supporting",
        ),
        "Bilirubin Direct (Blood)": (
            "bilirubin_direct",
            "dynamic_hepatic",
            "supporting",
        ),
        "Bilirubin Total (Blood)": ("bilirubin_total", "dynamic_hepatic", "supporting"),
        "Calcium (Blood)": ("calcium", "dynamic_renal_metabolic", "supporting"),
        "Magnesium (Blood)": ("magnesium", "dynamic_renal_metabolic", "supporting"),
        "Phosphorus (Blood)": ("phosphorus", "dynamic_renal_metabolic", "supporting"),
        "Hemoglobin A1C (Blood)": ("hemoglobin_a1c", "chronic_metabolic", "context"),
        "Est. Avg. Glucose (Blood)": (
            "estimated_average_glucose",
            "chronic_metabolic",
            "supporting",
        ),
        "Cholesterol (Blood)": ("total_cholesterol", "chronic_metabolic", "context"),
        "HDL Cholesterol (Blood)": ("hdl_cholesterol", "chronic_metabolic", "context"),
        "LDL Cholesterol Calculated (Blood)": (
            "ldl_cholesterol_calculated",
            "chronic_metabolic",
            "context",
        ),
        "LDL Cholesterol Direct (Blood)": (
            "ldl_cholesterol_direct",
            "chronic_metabolic",
            "context",
        ),
        "Triglycerides (Blood)": ("triglycerides", "chronic_metabolic", "context"),
        "Creatine Kinase (Blood)": ("creatine_kinase", "dynamic_muscle", "supporting"),
        "Lactate Dehydrogenase (LDH) (Blood)": (
            "lactate_dehydrogenase",
            "dynamic_hematologic",
            "context",
        ),
        "Amylase (Blood)": ("amylase", "dynamic_organ_specific", "exploratory"),
        "Uric Acid (Blood)": ("uric_acid", "dynamic_metabolic", "context"),
        "Ferritin (Blood)": ("ferritin", "chronic_nutritional", "context"),
        "Iron % Saturation (Blood)": (
            "iron_saturation",
            "chronic_nutritional",
            "context",
        ),
        "Iron (Blood)": ("serum_iron", "chronic_nutritional", "context"),
        "Transferrin (Blood)": ("transferrin", "chronic_nutritional", "context"),
        "IgG Total (Blood)": ("igg_total", "dynamic_immunologic", "supporting"),
        **{
            f"IgG Subclass {n} (Blood)": (
                f"igg_subclass_{n}",
                "dynamic_immunologic",
                "supporting",
            )
            for n in range(1, 5)
        },
        "Albumin [Ord, Pro or IFE] (Blood)": (
            "ife_albumin",
            "dynamic_immunologic",
            "supporting",
        ),
        "Alpha 1 Globulin (Blood)": (
            "alpha1_globulin",
            "dynamic_immunologic",
            "supporting",
        ),
        "Alpha 2 Globulin (Blood)": (
            "alpha2_globulin",
            "dynamic_immunologic",
            "supporting",
        ),
        "Beta 1 (Blood)": ("beta1_globulin", "dynamic_immunologic", "supporting"),
        "Beta 2 (Blood)": ("beta2_globulin", "dynamic_immunologic", "supporting"),
        "Beta Globulin (Blood)": ("beta_globulin", "dynamic_immunologic", "supporting"),
        "Gamma Globulin (Blood)": (
            "gamma_globulin",
            "dynamic_immunologic",
            "supporting",
        ),
        "Immunofixation Electrophoresis Serum (Blood)": (
            "immunofixation_serum_interpretation",
            "dynamic_immunologic",
            "supporting",
        ),
        "Monoclonal Band (M-Spike) Serum Electrophoresis (Blood)": (
            "monoclonal_band_m_spike",
            "dynamic_immunologic",
            "supporting",
        ),
        "Protein Total [Ord:  Electroph., Serum] (Blood)": (
            "protein_total_electrophoresis",
            "dynamic_immunologic",
            "supporting",
        ),
        "Anti-CCP Ab (Blood)": ("anti_ccp", "stable_autoimmune", "context"),
        "DNA Double-Stranded Ab (Blood)": (
            "anti_dsdna",
            "stable_autoimmune",
            "context",
        ),
        "DNA Double-Stranded Ab, IgG (Blood)": (
            "anti_dsdna_igg",
            "stable_autoimmune",
            "context",
        ),
        "Anti-Cardiolipin IgG Quant (Blood)": (
            "anticardiolipin_igg",
            "stable_autoimmune",
            "context",
        ),
        "Anti-Cardiolipin IgM Quant (Blood)": (
            "anticardiolipin_igm",
            "stable_autoimmune",
            "context",
        ),
        "Anti-Thyroglobulin (Blood)": (
            "anti_thyroglobulin",
            "stable_autoimmune",
            "context",
        ),
        "Anti-Thyroglobulin Index (Blood)": (
            "anti_thyroglobulin_index",
            "stable_autoimmune",
            "context",
        ),
        "Anti-Thyroid Peroxidase (Blood)": ("anti_tpo", "stable_autoimmune", "context"),
        "Jo 1 Ab, IgG (Blood)": ("anti_jo1", "stable_autoimmune", "context"),
        "RNP Ab, IgG (Blood)": ("anti_rnp", "stable_autoimmune", "context"),
        "Scl 70 Ab, IgG (Blood)": ("anti_scl70", "stable_autoimmune", "context"),
        "Sm Ab, IgG (Blood)": ("anti_sm", "stable_autoimmune", "context"),
        "HLA-A* (Blood)": ("hla_a", "fixed_genetic", "exploratory"),
        "HLA-B* (Blood)": ("hla_b", "fixed_genetic", "exploratory"),
        "HLA-Cw* (Blood)": ("hla_c", "fixed_genetic", "exploratory"),
        "HLA-DQB1* / DQ* (Blood)": ("hla_dqb1", "fixed_genetic", "exploratory"),
        "HLA-DRB1* (Blood)": ("hla_drb1", "fixed_genetic", "exploratory"),
        "HLA-DRB_* (Blood)": ("hla_drb", "fixed_genetic", "exploratory"),
        "HLA-DPB* (Sequenced Based) (Blood)": (
            "hla_dpb",
            "fixed_genetic",
            "exploratory",
        ),
        "HBc (HepB core) Ab (Blood)": (
            "hepatitis_b_core_antibody",
            "infection_screening",
            "context",
        ),
        "HBs (HepB surface) Ab (Blood)": (
            "hepatitis_b_surface_antibody",
            "infection_screening",
            "context",
        ),
        "HBs (HepB surface) Ab Not Reported (Blood)": (
            "hepatitis_b_surface_antibody_not_reported",
            "infection_screening",
            "context",
        ),
        "HBs (HepB surface) Ag (Blood)": (
            "hepatitis_b_surface_antigen",
            "infection_screening",
            "context",
        ),
        "HCV (HepC) Ab (Blood)": (
            "hepatitis_c_antibody",
            "infection_screening",
            "context",
        ),
        "HTLV-I/II Ab (Blood)": ("htlv_1_2_antibody", "infection_screening", "context"),
        "Coronavirus SARS-CoV-2 Anti-N Antibody (Blood)": (
            "sars_cov2_anti_n",
            "infection_screening",
            "context",
        ),
        "VZV Ab IgG Numeric (Blood)": (
            "varicella_zoster_igg",
            "infection_screening",
            "context",
        ),
        "PT (Blood)": ("prothrombin_time", "procedural", "context"),
        "PT INR (Blood)": ("inr", "procedural", "context"),
        "PTT (Blood)": ("partial_thromboplastin_time", "procedural", "context"),
        "PTT Comment (Blood)": ("ptt_comment", "procedural", "currently_unused"),
        "Beta HCG Pregnancy (Blood)": (
            "beta_hcg_pregnancy",
            "pregnancy_time_specific",
            "context",
        ),
        "Pregnancy Test (Urine)": (
            "urine_pregnancy_test",
            "pregnancy_time_specific",
            "context",
        ),
        "Protein Comment (Urine)": (
            "pregnancy_test_protein_comment",
            "pregnancy_time_specific",
            "currently_unused",
        ),
    }
)


for cluster, analyte in {
    "Mycobacterium Tuberculosis Antigen 1 minus Nil, GoldPlus (Blood)": "quantiferon_tb1_minus_nil",
    "Mycobacterium Tuberculosis Antigen 2 minus Nil, GoldPlus (Blood)": "quantiferon_tb2_minus_nil",
    "Mycobacterium Tuberculosis Mitogen minus Nil, GoldPlus (Blood)": "quantiferon_mitogen_minus_nil",
    "Mycobacterium Tuberculosis Nil Value, GoldPlus (Blood)": "quantiferon_nil",
    "Mycobacterium Tuberculosis QuantiFERON, GoldPlus (Blood)": "quantiferon_final_interpretation",
}.items():
    CLUSTER_SEMANTICS[cluster] = (analyte, "infection_screening", "context")


for cluster, analyte in {
    "Basophil % (Blood)": "basophil_percent",
    "Basophil Abs (Blood)": "basophil_absolute",
    "Eosinophil % (Blood)": "eosinophil_percent",
    "Eosinophil Abs (Blood)": "eosinophil_absolute",
    "Immature Granulocytes % (Blood)": "immature_granulocyte_percent",
    "Immature Granulocytes Abs (Blood)": "immature_granulocyte_absolute",
    "Lymphocytes % (Blood)": "lymphocyte_percent",
    "MCH (Blood)": "mch",
    "MCHC (Blood)": "mchc",
    "MCV (Blood)": "mcv",
    "MPV (Blood)": "mpv",
    "Monocytes % (Blood)": "monocyte_percent",
    "Monocytes Abs (Blood)": "monocyte_absolute",
    "Neutrophil % (Blood)": "neutrophil_percent",
    "Nucleated RBC % (Blood)": "nucleated_rbc_percent",
    "Nucleated RBC Abs (Blood)": "nucleated_rbc_absolute",
    "RDW (Blood)": "rdw",
}.items():
    CLUSTER_SEMANTICS[cluster] = (analyte, "dynamic_hematologic", "supporting")


for cluster, analyte in {
    "Appearance (Urinalysis)": "urine_appearance",
    "Bacteria (Urinalysis)": "urine_bacteria",
    "Bilirubin (Urinalysis)": "urine_bilirubin",
    "Color (Urinalysis)": "urine_color",
    "Glucose, Qualitative (Urinalysis)": "urine_glucose_qualitative",
    "Ketones (Urinalysis)": "urine_ketones",
    "Leukocyte Esterase (Urinalysis)": "urine_leukocyte_esterase",
    "Microscopic Exam (Urinalysis)": "urine_microscopic_exam",
    "Nitrite (Urinalysis)": "urine_nitrite",
    "pH (Urinalysis)": "urine_ph",
    "Squamous Cells (Urinalysis)": "urine_squamous_cells",
    "Urobilinogen (Urinalysis)": "urine_urobilinogen",
}.items():
    CLUSTER_SEMANTICS[cluster] = (analyte, "dynamic_renal_urinary", "supporting")


def _semantic_assignment(order_name: object, cluster_name: object):
    """Return the exact pair assignment before an approved cluster fallback."""
    pair = (order_name, cluster_name)
    return (
        SEMANTIC_OVERRIDES.get(pair)
        or PAIR_SEMANTICS.get(pair)
        or CLUSTER_SEMANTICS.get(cluster_name)
    )


def load_reference(path: Path, require_complete: bool = True) -> pd.DataFrame:
    """Load and validate the authoritative exact Order Name/Cluster Name inventory."""
    if not path.exists():
        raise FileNotFoundError(f"Authoritative laboratory reference not found: {path}")
    reference = (
        pd.read_excel(path)
        if path.suffix.lower() in {".xlsx", ".xls"}
        else pd.read_csv(path)
    )
    rename = {}
    for target in [
        "order_name",
        "cluster_name",
        "canonical_analyte",
        "lab_family",
        "analytic_role",
    ]:
        source = _resolve(reference.columns, [target, target.replace("_", " ")])
        if source:
            rename[source] = target
    reference = reference.rename(columns=rename)
    required = {"order_name", "cluster_name"}
    if not required.issubset(reference.columns):
        raise KeyError(
            f"Reference is missing columns: {sorted(required - set(reference.columns))}"
        )
    reference = reference.dropna(subset=["order_name", "cluster_name"]).copy()
    reference["cluster_name"] = reference["cluster_name"].replace(CLUSTER_NAME_ALIASES)
    if reference.duplicated(["order_name", "cluster_name"]).any():
        raise ValueError(
            "Reference contains duplicate exact Order Name/Cluster Name pairs"
        )
    if require_complete and len(reference) != EXPECTED_PAIR_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PAIR_COUNT} exact pairs; found {len(reference)}"
        )
    for column, default in [
        ("canonical_analyte", pd.NA),
        ("lab_family", "other"),
        ("analytic_role", "currently_unused"),
    ]:
        if column not in reference:
            reference[column] = default
    for index, row in reference.iterrows():
        pair = (row["order_name"], row["cluster_name"])
        override = _semantic_assignment(*pair)
        if override:
            reference.loc[
                index, ["canonical_analyte", "lab_family", "analytic_role"]
            ] = override
    return reference


def annotate_expected_pairs(
    labs: pd.DataFrame, reference: pd.DataFrame
) -> pd.DataFrame:
    """Attach exact/explicit-alias metadata while preserving source names."""
    out = labs.copy()
    out["order_name_original"] = out["order_name"]
    out["cluster_name_original"] = out["cluster_name"]
    recovered_order = recovery_order_aliases(
        out["order_name_original"], out["cluster_name_original"], raw_lab_units(out)
    )
    original_alias = out["order_name_original"].replace(ORDER_NAME_ALIASES)
    out["order_name_canonical"] = original_alias.where(recovered_order.isna(), recovered_order)
    out["cluster_name_canonical"] = out["cluster_name_original"].replace(CLUSTER_NAME_ALIASES)
    if "_phase2b_order" in out:
        out["order_name_canonical"] = out["order_name_canonical"].where(
            out["_phase2b_order"].isna(), out["_phase2b_order"]
        )
        out["cluster_name_canonical"] = out["cluster_name_canonical"].where(
            out["_phase2b_cluster"].isna(), out["_phase2b_cluster"]
        )
        out = out.drop(columns=["_phase2b_order", "_phase2b_cluster"])
    metadata = reference[
        [
            "order_name",
            "cluster_name",
            "canonical_analyte",
            "lab_family",
            "analytic_role",
        ]
    ].rename(
        columns={
            "order_name": "order_name_canonical",
            "cluster_name": "cluster_name_canonical",
        }
    )
    metadata["cluster_name_canonical"] = metadata["cluster_name_canonical"].replace(
        CLUSTER_NAME_ALIASES
    )
    for index, row in metadata.iterrows():
        override = _semantic_assignment(
            row["order_name_canonical"], row["cluster_name_canonical"]
        )
        if override:
            metadata.loc[
                index, ["canonical_analyte", "lab_family", "analytic_role"]
            ] = override
    out = out.merge(
        metadata,
        how="left",
        on=["order_name_canonical", "cluster_name_canonical"],
        indicator=True,
        validate="many_to_one",
    )
    matched = out.pop("_merge").eq("both")
    alias_used = (
        out["order_name_original"].isin(ORDER_NAME_ALIASES)
        | out["order_name_canonical"].ne(out["order_name_original"]).fillna(False)
        | out["cluster_name_original"].isin(CLUSTER_NAME_ALIASES)
    )
    out["mapping_status"] = "unexpected_unmapped"
    out.loc[matched & ~alias_used, "mapping_status"] = "exact_reference"
    out.loc[matched & alias_used, "mapping_status"] = "explicit_alias"
    out["unexpected_cluster_name"] = ~matched
    out.loc[~matched, ["canonical_analyte", "lab_family", "analytic_role"]] = pd.NA
    # Remaining rows are members of the reviewed 256-pair inventory rather than
    # accidental discoveries. Classify their provenance explicitly even when no
    # current analysis consumes the textual/rare descriptive result.
    reviewed_unused = matched & out["analytic_role"].eq("currently_unused")
    hematology_unused = reviewed_unused & out["order_name_canonical"].str.contains(
        "CBC|Diff", case=False, na=False
    )
    urinary_unused = reviewed_unused & out["cluster_name_canonical"].str.contains(
        "Urine|Urinalysis", case=False, na=False
    )
    out.loc[reviewed_unused, "lab_family"] = "documentary_support"
    out.loc[hematology_unused, "lab_family"] = "dynamic_hematologic"
    out.loc[urinary_unused, "lab_family"] = "dynamic_renal_urinary"
    active_roles = {"core", "supporting", "context", "exploratory"}
    out["semantic_mapping_status"] = "deliberately_unused"
    for role in active_roles:
        out.loc[matched & out["analytic_role"].eq(role), "semantic_mapping_status"] = (
            f"mapped_{role}"
        )
    out.loc[~matched, "semantic_mapping_status"] = "unexpected_unmapped"
    return out


def _suggest_unmapped_semantic(
    order_name: object, cluster_name: object
) -> tuple[object, object, object, str]:
    """Return an informational semantic suggestion without changing lab mappings."""
    pair = (order_name, cluster_name)
    if pair in SEMANTIC_OVERRIDES:
        return (*SEMANTIC_OVERRIDES[pair], "semantic_override")
    if pair in PAIR_SEMANTICS:
        return (*PAIR_SEMANTICS[pair], "pair_semantic")
    if cluster_name in CLUSTER_SEMANTICS:
        return (*CLUSTER_SEMANTICS[cluster_name], "cluster_semantic_fallback")
    return (pd.NA, pd.NA, pd.NA, "unresolved")


def _is_likely_qualitative_serology(order_name: object, cluster_name: object) -> bool:
    """Identify likely serologies so text-only results are not labeled administrative."""
    label = f"{order_name} {cluster_name}"
    return bool(
        re.search(
            r"antibod|antigen|serolog|immunoglob|\b(?:ab|igg|igm|iga|ana|hiv|"
            r"htlv|hcv|hbs|hbc)\b",
            label,
            flags=re.IGNORECASE,
        )
    )
