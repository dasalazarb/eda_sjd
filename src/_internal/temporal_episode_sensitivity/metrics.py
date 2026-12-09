"""Evaluate reconstruction coverage, source timing, and baseline shifts."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from _internal.s08c_clinical_episode_map.preparation import _data_columns, has_information
from .pipeline import COOBSERVATION, ESSDAI, KEY, WINDOWS, Episodes

SOURCE_COMPONENTS = [
    "esspri_questionnaire__dryness", "esspri_questionnaire__fatigue", "esspri_questionnaire__pain",
]
CATALOG_GROUPS = {
    "ESSDAI": ("essdai",),
    "ESSPRI": ("esspri",),
    "SF-36": ("sf-36", "sf36"),
    "PROFAD": ("profad",),
    "MAF": ("assessment_of_fatigue", "mdafs"),
    "Ocular": ("ocular", "eye_examination", "ophthalm", "schirmer"),
    "Oral/salival": ("oral", "saliva", "dental"),
    "SGUS": ("sgus", "ultrasound", "sonograph"),
    "Manifestaciones": ("systems_review", "physical_exam", "manifest", "visit_summary"),
    "Comorbilidades": ("comorbid", "medical_history", "medicalhistory"),
    "Medicación": ("medication", "treatment"),
    "Labs/serología CRF": ("laboratory", "labs", "serolog", "blood_chemistry"),
}
POP_LEVELS = ["Pop1", "Pop2", "Pop3", "Unclassifiable", "No baseline"]
MISSING_TOKENS = {"unknown", "not done", "not applicable", "missing", "not available", "not assessed"}


def fixed_catalog(columns: Iterable[str]) -> tuple[dict[str, str], list[str]]:
    """Select analytical variables from the canonical finalized schema."""
    columns = list(columns)
    included = {}
    for column in _data_columns(pd.DataFrame(columns=columns)):
        group, _, leaf = column.partition("__")
        if not leaf or group in {"ids", "demographics_ids", "metadata", "administrative"}:
            continue
        if any(term in leaf for term in (
            "patient_record_number", "visit_number", "evaluation_id", "encounter_id",
            "record_id", "event_id", "visit_id", "accession", "labs_done", "form_complete",
            "form_present", "not_done", "performed_flag", "data_entry", "free_text",
        )):
            continue
        included[column] = next(
            (name for name, terms in CATALOG_GROUPS.items() if any(term in column.casefold() for term in terms)),
            "Otras clínicas",
        )
    return included, sorted(set(columns) - set(included))


def measured(series: pd.Series, name: str) -> pd.Series:
    """Apply source missingness and the existing instrument score ranges."""
    valid = has_information(series) & ~series.astype("string").str.strip().str.casefold().isin(MISSING_TOKENS)
    if name == ESSDAI or name in SOURCE_COMPONENTS:
        valid &= pd.to_numeric(series, errors="coerce").between(0, 123 if name == ESSDAI else 10)
    return valid.fillna(False)


def summary_stats(values: pd.Series) -> dict:
    """Summarize observed timing and counts using only finite numeric data."""
    values = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "n_observed": len(values),
        **{name: float(values.quantile(q)) if len(values) else np.nan
           for name, q in (("p25", .25), ("median", .5), ("p75", .75), ("p90", .9), ("p95", .95), ("max", 1), ("min", 0))},
    }


def coverage(visit: pd.DataFrame, population: pd.Index, masks: dict, metric: str) -> list[dict]:
    """Get visit, baseline, and any-visit patient coverage for each measure."""
    baseline = visit["is_clinical_baseline"]
    patients = visit["patient_id"]
    denominators = {"visit": len(visit), "baseline": len(population), "patient": len(population)}
    records = []
    for name, mask in masks.items():
        counts = (
            {"visit": int(mask.sum()), "baseline": int((mask & baseline).sum()),
             "patient": int(patients.loc[mask].nunique())}
            if mask is not None else {scope: None for scope in denominators}
        )
        for scope, n in counts.items():
            denominator = denominators[scope]
            records.append({
                "scope": scope, metric: name, "n": n, "N": denominator,
                "pct": 100 * n / denominator if n is not None and denominator else np.nan,
                "status": "evaluated" if n is not None else "not_evaluable",
            })
    return records


def find_origins(source: pd.DataFrame, name: str, selected: object) -> pd.DataFrame:
    """Find plausible source rows for an observed final value."""
    if name not in source or pd.isna(selected):
        return source.iloc[:0]
    values = source[name]
    valid = measured(values, name)
    numeric = pd.to_numeric(pd.Series([selected]), errors="coerce").iloc[0]
    if pd.notna(numeric):
        matches = pd.to_numeric(values, errors="coerce").eq(numeric)
    else:
        matches = values.astype("string").str.strip().eq(str(selected).strip())
    return source.loc[valid & matches.fillna(False)]


def esspri_provenance(source: pd.DataFrame, selected: pd.Series) -> tuple[str, tuple, tuple]:
    """Identify component dates and provenance without reconstructing ESSPRI."""
    if pd.isna(selected["esspri_total_observed"]):
        return "incomplete", (), ()
    matches = [find_origins(source, name, selected.get(name)) for name in SOURCE_COMPONENTS]
    dates = [frame["collection_date"] for frame in matches]
    if any(series.empty or series.isna().any() or series.nunique() != 1 for series in dates):
        return "indeterminate", (), ()
    row_sets = [set(frame["row_id_raw"]) for frame in matches]
    component_dates = tuple(series.iloc[0] for series in dates)
    if all(len(ids) == 1 for ids in row_sets):
        rows = tuple(next(iter(ids)) for ids in row_sets)
        return ("same_form" if len(set(rows)) == 1 else "mixed_rows"), component_dates, rows
    # A date can be known even when selection among multiple forms is unknown.
    if len(set(component_dates)) > 1:
        return "mixed_dates", component_dates, ()
    return "indeterminate", component_dates, ()


def _analysis_timing(
    visit: pd.DataFrame, lab_dates: pd.DataFrame | None,
) -> tuple[dict[str, pd.Series | None], pd.DataFrame | None]:
    masks = {}
    starts = pd.to_datetime(visit["esspri_dates"].map(lambda value: min(value) if value else pd.NaT))
    ends = pd.to_datetime(visit["esspri_dates"].map(lambda value: max(value) if value else pd.NaT))
    essdai = visit["essdai_date"]
    joint = pd.concat([starts, ends, essdai], axis=1)
    span = (joint.max(axis=1) - joint.min(axis=1)).dt.days.where(joint.notna().all(axis=1))
    if lab_dates is not None:
        labs = lab_dates.join(
            pd.DataFrame({"essdai_date": essdai, "joint_start": joint.min(axis=1),
                          "joint_end": joint.max(axis=1), "joint_known": span.notna()},
                         index=visit.index), on="episode_index",
        )
        measurements = pd.to_datetime(labs["measurement_date"])
        labs["essdai_span"] = (measurements - labs["essdai_date"]).dt.days.abs()
        labs["joint_span"] = pd.concat(
            [(measurements - labs["joint_start"]).dt.days.abs(),
             (measurements - labs["joint_end"]).dt.days.abs(),
             (labs["joint_end"] - labs["joint_start"]).dt.days],
            axis=1,
        ).max(axis=1).where(measurements.notna() & labs["joint_known"])
    else:
        labs = None
    masks["ESSDAI + ESSPRI | procedencia conocida"] = span.notna()
    masks["ESSDAI + ESSPRI | procedencia desconocida"] = (
        visit["essdai_total"].notna() & visit["esspri_total_observed"].notna() & span.isna()
    )
    for window in COOBSERVATION:
        masks[f"ESSDAI + ESSPRI ≤{window} d"] = span.le(window).fillna(False)
        for metric, column in (("ESSDAI + labs", "essdai_span"), ("ESSDAI + ESSPRI + labs", "joint_span")):
            key = f"{metric} ≤{window} d"
            masks[key] = (
                pd.Series(visit.index.isin(labs.loc[labs[column].le(window), "episode_index"]), index=visit.index)
                if labs is not None else None
            )
    for metric, column in (("ESSDAI + labs", "essdai_span"), ("ESSDAI + ESSPRI + labs", "joint_span")):
        masks[f"{metric} | procedencia conocida"] = (
            pd.Series(visit.index.isin(labs.loc[labs[column].notna(), "episode_index"]), index=visit.index)
            if labs is not None else None
        )
    return masks, labs


def evaluate(
    episodes: Episodes, pop: pd.DataFrame, population: pd.Index, roster: pd.DataFrame,
    source: pd.DataFrame, catalog: dict[str, str], analytes: tuple[str, ...],
    selected_labs: pd.DataFrame | None, baseline_lab_features: pd.DataFrame | None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict]:
    """Build all aggregate coverage tables and the compact baseline comparison input."""
    in_cohort = episodes.spine["patient_id"].isin(population)
    all_episodes = episodes.spine.loc[in_cohort]
    visit = all_episodes.loc[all_episodes["clinical_visit"]].merge(
        pop, on=KEY, how="left", validate="one_to_one", indicator=True,
    )
    if not visit["_merge"].eq("both").all() or len(visit) != len(pop):
        raise ValueError("OBJ1 POP differs from the experiment's clinical visit keys")
    row_dates = episodes.row_map["patient_id"].isin(population)
    mapped = episodes.row_map.loc[row_dates, KEY + ["row_id_raw", "collection_date"]]
    archive = mapped.merge(source, on="row_id_raw", validate="one_to_one")
    groups = {key: frame for key, frame in archive.groupby(KEY, sort=False)}
    exact = episodes.essdai_log.loc[episodes.essdai_log["canonical_variable"].eq(ESSDAI),
                                   KEY + ["selected_date", "selected_row_id"]].rename(
        columns={"selected_date": "essdai_date", "selected_row_id": "essdai_row"},
    )
    visit = visit.drop(columns="_merge").merge(exact, on=KEY, how="left", validate="one_to_one")
    visit["essdai_date"] = pd.to_datetime(visit["essdai_date"], errors="coerce").where(visit["essdai_total"].notna())
    provenance = [
        esspri_provenance(groups[(row["patient_id"], row["clinical_episode_id"])], row)
        for _, row in visit.iterrows()
    ]
    visit[["esspri_origin", "esspri_dates", "esspri_rows"]] = pd.DataFrame(
        provenance, index=visit.index, columns=["origin", "dates", "rows"],
    ).to_numpy()
    visit["esspri_dates"] = visit["esspri_dates"].astype(object)

    variable_masks = {
        name: measured(visit[name], name) if name in visit else pd.Series(False, index=visit.index)
        for name in catalog
    }
    modalities: dict[str, pd.Series | None] = {}
    for group in CATALOG_GROUPS:
        masks = [mask for name, mask in variable_masks.items() if catalog[name] == group]
        modalities[group] = pd.concat(masks, axis=1).any(axis=1) if masks else pd.Series(False, index=visit.index)
    e, p = visit["essdai_total"].notna(), visit["esspri_total_observed"].notna()
    modalities.update({
        "ESSDAI válido": e, "ESSPRI completo": p, "ESSDAI + ESSPRI": e & p,
        "ESSPRI + PROs": p & (modalities["SF-36"] | modalities["PROFAD"] | modalities["MAF"]),
        "Ocular + salival": modalities["Ocular"] & modalities["Oral/salival"],
        "SF-36 puntuable": visit["sf36_scoring_valid"], "PROFAD puntuable": visit["profad_scoring_valid"],
        "MAF puntuable": visit["mdafs_scoring_valid"], "POP clasificable": visit["pop_status"].isin(POP_LEVELS[:3]),
        "ESSPRI mismo formulario": visit["esspri_origin"].eq("same_form"),
        "ESSPRI procedencia mixta": visit["esspri_origin"].isin(["mixed_rows", "mixed_dates"]),
        "ESSPRI procedencia indeterminada": visit["esspri_origin"].eq("indeterminate"),
        "POP2/3 ESSDAI–ESSPRI separados": visit["pop_status"].isin(["Pop2", "Pop3"]) & pd.Series(
            [pd.notna(date) and bool(dates) and any(day != date for day in dates)
             for date, dates in zip(visit["essdai_date"], visit["esspri_dates"])], index=visit.index, dtype=bool,
        ),
    })
    lab_counts, lab_dates = None, None
    if selected_labs is not None:
        selected_labs = selected_labs.loc[selected_labs["canonical_analyte"].isin(analytes)]
        lab_dates = selected_labs.merge(
            visit[KEY].assign(episode_index=visit.index), on=KEY, validate="many_to_one",
        )
        lab_counts = lab_dates.groupby("episode_index")["canonical_analyte"].nunique().reindex(visit.index, fill_value=0)
    for threshold in (1, 3, 5, 10):
        key = "ESSDAI + labs" if threshold == 1 else f"ESSDAI + ≥{threshold} analitos"
        modalities[key] = e & lab_counts.ge(threshold) if lab_counts is not None else None
    modalities["ESSDAI + ESSPRI + labs"] = e & p & lab_counts.gt(0) if lab_counts is not None else None
    modalities["≥1 analito válido"] = lab_counts.gt(0) if lab_counts is not None else None
    temporal_masks, labs = _analysis_timing(visit, lab_dates)
    modalities.update(temporal_masks)
    for metric in ("ESSDAI + labs", "ESSDAI + ESSPRI + labs"):
        known = modalities[f"{metric} | procedencia conocida"]
        modalities[f"{metric} | procedencia desconocida"] = modalities[metric] & ~known if known is not None else None
    baseline = baseline_details(visit, population, episodes.sjd)
    pop_rows = pop_counts(visit, baseline, population)

    lab_rows = laboratory_coverage(visit, population, analytes, labs, baseline_lab_features)
    temporal = temporal_summary(visit, all_episodes, mapped, archive, catalog, labs, lab_counts)
    variables = pd.DataFrame(coverage(visit, population, variable_masks, "variable"))
    if not variables.empty:
        variables["group"] = variables["variable"].map(catalog)
    modality = pd.DataFrame(coverage(visit, population, modalities, "measure"))
    modality["definition"] = modality["scope"].map({
        "visit": "Episodios clínicos",
        "baseline": "Evaluación en el baseline clínico de la población fija",
        "patient": "Al menos una visita clínica de la población fija",
    })
    summary = {
        "patients": len(population),
        "patients_with_source_rows": mapped["patient_id"].nunique(),
        "patients_with_visit": visit["patient_id"].nunique(),
        "patients_with_baseline": int(baseline["baseline_date"].notna().sum()),
        "patients_no_baseline": int(baseline["baseline_date"].isna().sum()),
        "patients_with_pop": int(baseline["pop_baseline_episode"].notna().sum()),
        "patients_never_classifiable": int(baseline["pop_baseline_episode"].isna().sum()),
        "patients_first_pop_differs_from_clinical_baseline": int(
            (baseline["baseline_episode"].notna() & baseline["pop_baseline_episode"].notna()
             & baseline["baseline_episode"].ne(baseline["pop_baseline_episode"])).sum()
        ),
        "patients_fixed_still_sjd": int(baseline["sjd_ever_1_2_4"].sum()),
        "patients_fixed_leave_sjd": int((~baseline["sjd_ever_1_2_4"]).sum()),
        "longitudinal_new_sjd": int(episodes.sjd.loc[
            episodes.sjd["patient_id"].isin(roster["patient_id"]) & ~episodes.sjd["patient_id"].isin(population),
            "patient_id",
        ].nunique()),
        "episodes": len(all_episodes), "visits": len(visit), "nonclinical": len(all_episodes) - len(visit),
        "partial_episodes": int(all_episodes["visit_type"].str.contains("partial").sum()),
        "ambiguous_episodes": int(all_episodes["visit_type"].str.contains("ambiguous|unresolved").sum()),
        "source_rows_fixed": len(mapped), "source_rows_all": len(episodes.row_map),
        "source_rows_undated": int(mapped["collection_date"].isna().sum()),
        "analytic_variables": len(catalog), "canonical_analytes": len(analytes),
        **{f"visits_per_patient_{key}": value for key, value in summary_stats(
            visit.groupby("patient_id").size().reindex(population, fill_value=0)
        ).items()},
    }
    for metric in ("ESSDAI válido", "ESSPRI completo", "ESSDAI + ESSPRI", "ESSDAI + labs",
                   "ESSDAI + ESSPRI + labs", "POP clasificable"):
        subset = modality.loc[modality["measure"].eq(metric)]
        for row in subset.itertuples():
            summary[f"{row.scope}:{metric}:n"] = row.n
            summary[f"{row.scope}:{metric}:N"] = row.N
    return {
        "variable_coverage": variables, "modality_coverage": modality,
        "lab_coverage": lab_rows, "temporal_alignment": temporal,
        "population_baseline_summary": pop_rows,
    }, baseline, summary


def baseline_details(visit: pd.DataFrame, population: pd.Index, sjd: pd.DataFrame) -> pd.DataFrame:
    """Keep a baseline state for every fixed patient, including absent visits."""
    baselines = visit.loc[visit["is_clinical_baseline"]].set_index("patient_id")
    first = visit.loc[visit["clinical_visit_number"].eq(1)].set_index("patient_id")
    result = baselines.reindex(population)[[
        "clinical_episode_id", "clinical_anchor_date", "pop_status", "pop_status_detailed",
        "essdai_total", "esspri_total_observed", "essdai_row", "esspri_rows",
    ]].rename(columns={
        "clinical_episode_id": "baseline_episode", "clinical_anchor_date": "baseline_date",
        "pop_status": "baseline_pop", "pop_status_detailed": "baseline_pop_detail",
    })
    result["baseline_pop"] = result["baseline_pop"].fillna("No baseline")
    result["baseline_pop_detail"] = result["baseline_pop_detail"].fillna("No baseline")
    result["first_episode"] = first["clinical_episode_id"]
    result["first_date"] = pd.to_datetime(first["clinical_anchor_date"])
    pop_base = visit.loc[visit["is_pop_baseline"]].set_index("patient_id")
    result["pop_baseline_episode"] = pop_base["clinical_episode_id"]
    result["pop_baseline_date"] = pd.to_datetime(pop_base["clinical_anchor_date"])
    result["pop_baseline_status"] = pop_base["pop_status"].fillna("Never classifiable")
    result["pop_baseline_status"] = result["pop_baseline_status"].fillna("Never classifiable")
    result["pop_baseline_delay_days"] = (result["pop_baseline_date"] - result["baseline_date"]).dt.days
    result["sjd_ever_1_2_4"] = result.index.isin(sjd["patient_id"])
    return result


def pop_counts(visit: pd.DataFrame, baseline: pd.DataFrame, population: pd.Index) -> pd.DataFrame:
    """Aggregate clinical and first-classifiable POP states independently."""
    records = []
    details = ["Unclassified_low_ESSDAI_missing_ESSPRI", "Unclassified_missing_ESSDAI"]
    for scope, values, labels, denominator in (
        ("visit", visit["pop_status"], POP_LEVELS[:-1], len(visit)),
        ("visit_reason", visit["pop_status_detailed"], details, len(visit)),
        ("baseline", baseline["baseline_pop"], POP_LEVELS, len(population)),
        ("baseline_reason", baseline["baseline_pop_detail"], details, len(population)),
        ("patient_first_pop", baseline["pop_baseline_status"], POP_LEVELS[:3] + ["Never classifiable"], len(population)),
        ("pop_baseline_timing", pd.Series(np.select(
            [baseline["pop_baseline_delay_days"].lt(0), baseline["pop_baseline_delay_days"].eq(0),
             baseline["pop_baseline_delay_days"].gt(0)], ["before", "same_day", "after"], default="unavailable",
        )), ["before", "same_day", "after", "unavailable"], len(population)),
    ):
        for label in labels:
            n = int(values.eq(label).sum())
            records.append({"scope": scope, "category": label, "n": n, "N": denominator,
                            "pct": 100 * n / denominator if denominator else np.nan})
    return pd.DataFrame(records)


def laboratory_coverage(
    visit: pd.DataFrame, population: pd.Index, analytes: tuple[str, ...],
    labs: pd.DataFrame | None, features: pd.DataFrame | None,
) -> pd.DataFrame:
    """Report fixed analyte coverage and per-measurement clinical co-observation."""
    masks = {}
    units = {}
    for name in analytes:
        group = labs.loc[labs["canonical_analyte"].eq(name)] if labs is not None else None
        sample = pd.Series(visit.index.isin(group["episode_index"]), index=visit.index) if group is not None else None
        masks[(name, "observed")] = sample
        if group is not None:
            units[name] = " | ".join(sorted(group["selected_unit"].dropna().unique().astype(str)))
        for window in COOBSERVATION:
            for definition, column in (("ESSDAI", "essdai_span"), ("ESSDAI+ESSPRI", "joint_span")):
                key = name, f"{definition} ≤{window} d"
                masks[key] = (
                    pd.Series(visit.index.isin(group.loc[group[column].le(window), "episode_index"]), index=visit.index)
                    if group is not None else None
                )
    table = pd.DataFrame(coverage(visit, population, masks, "measure"))
    if table.empty:
        return pd.DataFrame([{
            "scope": "visit", "analyte": pd.NA, "method": "observed", "n": pd.NA,
            "N": len(visit), "pct": np.nan, "status": "not_evaluable", "units": "",
        }])
    table[["analyte", "method"]] = pd.DataFrame(table.pop("measure").tolist(), index=table.index)
    table["units"] = table["analyte"].map(units)
    if features is not None:
        extra = []
        for name in features.columns.difference(KEY):
            n = int(measured(features[name], name).sum())
            extra.append({"scope": "baseline", "analyte": name, "method": "20b baseline feature",
                          "n": n, "N": len(population), "pct": 100 * n / len(population), "status": "evaluated"})
        table = pd.concat([table, pd.DataFrame(extra)], ignore_index=True)
    return table


def temporal_summary(
    visit: pd.DataFrame, episodes: pd.DataFrame, mapped: pd.DataFrame, source: pd.DataFrame,
    catalog: dict[str, str], labs: pd.DataFrame | None, lab_counts: pd.Series | None,
) -> pd.DataFrame:
    """Summarize source dates, selected measurement dates, and temporal exceptions."""
    rows = []

    def add(scope: str, measure: str, values: pd.Series, denominator: int | None = None,
            *, status: str = "evaluated") -> None:
        metrics = summary_stats(values)
        n = metrics["n_observed"]
        size = len(values) if denominator is None else denominator
        rows.append({"scope": scope, "measure": measure, **metrics, "N": size,
                     "n_unknown": size - n, "pct_known": 100 * n / size if size else np.nan, "status": status})

    def count(scope: str, measure: str, n: int, denominator: int) -> None:
        rows.append({"scope": scope, "measure": measure, "n_observed": n, "N": denominator,
                     "pct": 100 * n / denominator if denominator else np.nan, "status": "evaluated"})

    anchor_fields = KEY + ["clinical_anchor_date", "clinical_baseline_date", "is_pre_clinical_baseline"]
    relative = mapped.merge(episodes[anchor_fields], on=KEY, validate="many_to_one")
    source_gap = (relative["collection_date"] - relative["clinical_anchor_date"]).dt.days
    add("source_row", "Fecha fuente − anclaje (d)", source_gap)
    add("source_row", "Distancia absoluta fuente − anclaje (d)", source_gap.abs())
    count("source_row", "Fechas fuente posteriores al anclaje", int(source_gap.gt(0).sum()), len(relative))
    prior = relative["is_pre_clinical_baseline"].fillna(False)
    count("source_row", "Fecha fuente posterior al baseline en episodio ordinal anterior",
          int((prior & relative["collection_date"].gt(relative["clinical_baseline_date"])).sum()), int(prior.sum()))
    count("source_row", "Separación fuente–ancla ±365/366 días", int(source_gap.abs().isin([365, 366]).sum()), len(relative))
    for scope, frame in (
        ("episode", episodes), ("nonclinical", episodes.loc[~episodes["clinical_visit"]]),
        ("visit", visit), ("baseline", visit.loc[visit["is_clinical_baseline"]]),
    ):
        span = pd.to_numeric(frame["episode_span_days"], errors="coerce")
        add(scope, "Extensión de episodio (d)", span)
        for window in (*WINDOWS, 365):
            count(scope, f"Extensión >{window} d", int(span.gt(window).sum()), len(span))
    for scope, frame in (("visit", visit), ("baseline", visit.loc[visit["is_clinical_baseline"]])):
        anchor = frame["clinical_anchor_date"]
        e_gap = (frame["essdai_date"] - anchor).dt.days.loc[frame["essdai_total"].notna()]
        add(scope, "ESSDAI seleccionado − anclaje (d)", e_gap)
        add(scope, "Distancia absoluta ESSDAI − anclaje (d)", e_gap.abs())
        count(scope, "ESSDAI seleccionado ≥365 d después del anclaje",
              int(e_gap.ge(365).sum()), len(e_gap))
        count(scope, "ESSDAI seleccionado después del baseline",
              int(frame["essdai_date"].gt(frame["clinical_baseline_date"]).sum()), len(e_gap))
        component_deltas = []
        separations = []
        for row in frame.itertuples():
            dates = row.esspri_dates
            component_deltas.extend((date - row.clinical_anchor_date).days for date in dates)
            if dates and pd.notna(row.essdai_date):
                separations.append(max(abs((date - row.essdai_date).days) for date in dates))
        complete = int(frame["esspri_total_observed"].notna().sum())
        d = pd.Series(component_deltas, dtype=float)
        add(scope, "Componentes ESSPRI − anclaje (d)", d, 3 * complete)
        add(scope, "Distancia absoluta componentes ESSPRI − anclaje (d)", d.abs(), 3 * complete)
        add(scope, "Mayor separación ESSDAI–componente ESSPRI (d)", pd.Series(separations, dtype=float),
            int((frame["essdai_total"].notna() & frame["esspri_total_observed"].notna()).sum()))
        if labs is not None:
            aligned = labs.loc[labs["episode_index"].isin(frame.index)]
            lab_gap = (pd.to_datetime(aligned["measurement_date"]) -
                       aligned["episode_index"].map(visit["clinical_anchor_date"])).dt.days
            add(scope, "Muestra lab seleccionada − anclaje (d)", lab_gap)
            add(scope, "Distancia absoluta lab − anclaje (d)", lab_gap.abs())
            count(scope, "Muestra lab seleccionada después del baseline",
                  int(pd.to_datetime(aligned["measurement_date"]).gt(
                      aligned["episode_index"].map(visit["clinical_baseline_date"])).sum()), len(aligned))
            for label, field in (("Resultado", "result_date"), ("Informe", "report_date")):
                available = pd.to_datetime(aligned[field]) - pd.to_datetime(aligned["measurement_date"])
                add(scope, f"{label} de laboratorio − muestra (d)", available.dt.days)
            add(scope, "Separación ESSDAI–lab (d)", aligned["essdai_span"])
            add(scope, "Extensión ESSDAI–ESSPRI–lab (d)", aligned["joint_span"])
            counts = lab_counts.reindex(frame.index, fill_value=0)
            add(scope, "Analitos válidos por episodio", counts)
            for n_anal in sorted(counts.unique()):
                count(scope, f"Analitos válidos por episodio = {n_anal}", int(counts.eq(n_anal).sum()), len(counts))
            for window in COOBSERVATION:
                nearby = aligned.loc[aligned["essdai_span"].le(window)]
                nearby_counts = nearby.groupby("episode_index")["canonical_analyte"].nunique().reindex(
                    frame.index[frame["essdai_date"].notna()], fill_value=0,
                )
                add(scope, f"Analitos con ESSDAI ≤{window} d por episodio", nearby_counts)
        else:
            add(scope, "Analitos válidos por episodio", pd.Series(dtype=float), len(frame), status="not_evaluable")

    # Selected-value coincidence is a provenance diagnostic. Use one date only
    # when all source matches have the same observed collection date.
    by_modality: dict[tuple[str, str], list[float]] = {}
    indexed = visit.set_index(KEY)
    for name, group in catalog.items():
        if name not in source or name not in visit:
            continue
        observed = indexed.loc[measured(indexed[name], name),
                               [name, "clinical_anchor_date", "is_clinical_baseline"]]
        if observed.empty:
            continue
        raw = source.loc[measured(source[name], name), KEY + [name, "collection_date"]]
        matches = raw.merge(observed, left_on=KEY, right_index=True, suffixes=("_raw", "_selected"))
        left, right = matches[f"{name}_raw"], matches[f"{name}_selected"]
        same_text = left.astype("string").str.strip().eq(right.astype("string").str.strip())
        same_number = pd.to_numeric(left, errors="coerce").eq(pd.to_numeric(right, errors="coerce"))
        candidates = matches.loc[same_text | same_number].groupby(KEY)["collection_date"].agg(
            ["min", "max", "count", "size"],
        )
        exact_day = candidates["min"].where(
            candidates["min"].eq(candidates["max"]) & candidates["count"].eq(candidates["size"])
        ).reindex(observed.index)
        distances = (exact_day - observed["clinical_anchor_date"]).dt.days
        by_modality.setdefault(("visit", group), []).extend(distances.tolist())
        by_modality.setdefault(("baseline", group), []).extend(
            distances.loc[observed["is_clinical_baseline"]].tolist(),
        )
    for (scope, modality), distances in by_modality.items():
        series = pd.Series(distances, dtype=float)
        add(scope, f"{modality}: coincidencia de valor − anclaje (d)", series)
        add(scope, f"{modality}: distancia absoluta de coincidencia − anclaje (d)", series.abs())
        count(scope, f"{modality}: coincidencia ≥365 d después del anclaje", int(series.ge(365).sum()), len(series))
    return pd.DataFrame(rows)


def assignment_crosswalk(
    current: pd.DataFrame, candidate: Episodes, tokens: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compare episode memberships before pseudonymizing source and patient IDs."""
    links = current[["row_id_raw", "clinical_episode_id"]].rename(columns={"clinical_episode_id": "current_episode"})
    changes = candidate.row_map.merge(links, on="row_id_raw", validate="one_to_one", how="left", indicator=True)
    if len(changes) != len(current) or not changes["_merge"].eq("both").all():
        raise AssertionError("Crosswalk does not preserve exact source row coverage")
    changes = changes.drop(columns="_merge").merge(
        candidate.manifest[KEY + ["clinical_anchor_date", "visit_type", "clinical_visit",
                                  "episode_span_days", "possible_date_entry_error"]],
        on=KEY, validate="many_to_one",
    )
    edges = changes[["current_episode", "clinical_episode_id"]].drop_duplicates()
    source_size = edges.groupby("current_episode")["clinical_episode_id"].size()
    target_size = edges.groupby("clinical_episode_id")["current_episode"].size()
    split = changes["current_episode"].map(source_size).gt(1)
    merged = changes["clinical_episode_id"].map(target_size).gt(1)
    changes["membership_change"] = np.select(
        [split & merged, split, merged], ["split_and_merge", "split", "merge"], default="same_membership",
    )
    changes["relative_days"] = (changes["collection_date"] - changes["clinical_anchor_date"]).dt.days
    changes["absolute_days"] = changes["relative_days"].abs()
    if "anchor_rule" not in changes:
        changes["anchor_rule"] = "canonical_representative_date"
    changes["review_reason"] = changes["manual_review_reason"].fillna("")
    extreme = changes["absolute_days"].isin([365, 366])
    changes.loc[extreme & changes["review_reason"].eq(""), "review_reason"] = "source date ±365/366 days"
    changes.loc[changes["collection_date"].isna(), "review_reason"] = "missing source date"
    review = changes["manual_review_required"] | changes["possible_date_entry_error"] | extreme | changes["collection_date"].isna()
    changes.loc[review & changes["review_reason"].eq(""), "review_reason"] = "episode flagged for date review"
    changes["review_required"] = review
    changes = changes.merge(tokens, on=["row_id_raw", "patient_id"], validate="one_to_one")
    if len(changes) != len(current):
        raise AssertionError("Pseudonymous QC lost source rows")
    output = changes[[
        "row_token", "patient_token", "current_episode", "clinical_episode_id",
        "assignment_rule", "merge_stage", "anchor_rule", "visit_type", "clinical_visit", "episode_span_days",
        "relative_days", "absolute_days", "membership_change", "review_reason", "review_required",
    ]].rename(columns={"row_token": "row_id_raw", "patient_token": "patient_id",
                       "clinical_episode_id": "candidate_episode"})
    queue = output.loc[output["review_required"], [
        "row_id_raw", "patient_id", "candidate_episode", "visit_type", "relative_days", "review_reason",
    ]].copy()
    return output, queue, {
        "source_rows_reassigned": int((split | merged).sum()),
        "source_rows_split": int(split.sum()), "source_rows_merged": int(merged.sum()),
        "original_episodes_split": int(source_size.gt(1).sum()),
        "candidate_episodes_merged": int(target_size.gt(1).sum()),
        "rows_review": len(queue), "source_rows_undated_all": int(changes["collection_date"].isna().sum()),
    }


def baseline_comparison(
    reference: pd.DataFrame, experiment: pd.DataFrame, tokens: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Audit dates and membership and aggregate paired baseline categories."""
    local = reference.add_prefix("current_").join(experiment.add_prefix("candidate_"))
    current, candidate = local["current_baseline_date"], local["candidate_baseline_date"]
    local["shift_days"] = (candidate - current).dt.days
    local["baseline_change"] = np.select(
        [current.isna() & candidate.notna(), current.notna() & candidate.isna(),
         local["shift_days"].lt(0), local["shift_days"].gt(0), local["shift_days"].eq(0)],
        ["new", "lost", "earlier", "later", "same_date"], default="absent_both",
    )
    local["same_date_membership_change"] = (
        local["shift_days"].eq(0) & local["current_baseline_episode"].ne(local["candidate_baseline_episode"])
    )
    paired: dict[str, int | float] = {}
    for measure, val, origin in (("essdai", "essdai_total", "essdai_row"),
                                 ("esspri", "esspri_total_observed", "esspri_rows")):
        prior, updated = local[f"current_{val}"], local[f"candidate_{val}"]
        prior_src, updated_src = local[f"current_{origin}"], local[f"candidate_{origin}"]
        known = prior_src.notna() & updated_src.notna()
        if measure == "esspri":
            known &= prior_src.map(bool) & updated_src.map(bool)
        same = (prior_src.eq(updated_src) & known).fillna(False)
        category_masks = {"same_evaluation": same, "different_source": known & ~same, "indeterminate": ~known}
        for category, subset in category_masks.items():
            delta = (updated - prior).loc[subset]
            paired.update({f"{measure}_{category}_delta_{name}": value for name, value in summary_stats(delta).items()})
    transitions = pd.crosstab(local["current_baseline_pop"], local["candidate_baseline_pop"]).reindex(
        index=POP_LEVELS, columns=POP_LEVELS, fill_value=0,
    ).rename_axis(index="current_pop", columns="candidate_pop").stack().rename("n").reset_index()
    transitions["N"] = len(local)
    transitions["pct"] = 100 * transitions["n"] / len(local)
    summary = {f"baseline_{name}": int(local["baseline_change"].eq(name).sum())
               for name in ("new", "lost", "earlier", "later", "same_date", "absent_both")}
    summary.update(paired)
    for prefix in ("current_", "candidate_"):
        date, first = local[f"{prefix}baseline_date"], local[f"{prefix}first_date"]
        same_day = date.notna() & date.eq(first)
        same_episode = local[f"{prefix}baseline_episode"].eq(local[f"{prefix}first_episode"]).fillna(False)
        local[f"{prefix}first_baseline_same_day"] = same_day
        local[f"{prefix}first_baseline_same_episode"] = same_day & same_episode
        local[f"{prefix}first_baseline_state"] = np.select(
            [same_day & same_episode, same_day, date.notna() & first.notna()],
            ["same_episode", "separate_episodes_same_day", "different_days"], default="unavailable",
        )
        summary[f"{prefix}first_baseline_same_day_same_episode"] = int((same_day & same_episode).sum())
        summary[f"{prefix}first_baseline_same_day_distinct_episode"] = int((same_day & ~same_episode).sum())
    summary["baseline_same_date_membership_change"] = int(local["same_date_membership_change"].sum())
    summary.update({f"baseline_shift_{name}": value for name, value in summary_stats(local["shift_days"]).items()})
    summary.update({f"pop_baseline_delay_{name}": value for name, value in summary_stats(experiment["pop_baseline_delay_days"]).items()})
    local = local.drop(columns=[name for name in local if name.endswith((
        "essdai_total", "essdai_row", "esspri_total_observed", "esspri_rows",
    ))])
    local["patient_id"] = local.index.map(tokens.drop_duplicates("patient_id").set_index("patient_id")["patient_token"])
    if local["patient_id"].isna().any():
        raise AssertionError("Baseline QC is missing a pseudonymous patient ID")
    return local.reset_index(drop=True), transitions, summary
