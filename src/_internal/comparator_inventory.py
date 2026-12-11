"""Aggregate and render the private comparator inventory using offline Plotly."""

from __future__ import annotations

import json
import re
from pathlib import Path
from random import SystemRandom

import pandas as pd
from plotly.offline import get_plotlyjs

from _internal.comparator_cohorts import KNOWN_CODES, PROTOCOLS
from _internal.visit_review import patient_aliases

GROUPS = ["cohort_group", "selection_status"]
PROTOCOL_FILTERS = ("All", *PROTOCOLS, "Unknown")
TEMPLATE = Path(__file__).with_name("comparator_inventory.html.in")


def episode_protocols(values: tuple[str, ...]) -> tuple[str, ...]:
    """Return observed protocols or the unknown bucket."""
    return values or ("Unknown",)


def build_inventory(membership: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Count episodes in each scope and use complete histories for patient metrics."""
    rows = []
    for protocol in PROTOCOL_FILTERS:
        episodes = history
        if protocol != "All":
            episodes = history.loc[history["_protocols"].map(
                lambda values: protocol in episode_protocols(values)
            )]
        sizes = episodes.groupby("patient_id").size().rename("episodes")
        patients = membership.join(sizes, on="patient_id", how="inner")
        for (group, status), part in patients.groupby(GROUPS, sort=True):
            visits = part["n_clinical_visits"]
            follow_up = part["follow_up_status"]
            scope = {"protocol": protocol, "cohort_group": group, "selection_status": status}
            rows.append({
                **scope,
                "patients": len(part), "episodes": int(part["episodes"].sum()),
                "candidates": int((part["has_comparator_history"] & ~part["is_sjd_analytic_cohort"]).sum()),
                "visits_0": int(visits.eq(0).sum()), "visits_1": int(visits.eq(1).sum()),
                "visits_2_or_more": int(visits.ge(2).sum()),
                "baseline_available": int(part["reference_baseline_date"].notna().sum()),
                "follow_up_observed": int(follow_up.eq("observed").sum()),
                "follow_up_single_visit": int(follow_up.eq("single_clinical_visit").sum()),
                "follow_up_no_baseline": int(follow_up.eq("no_baseline").sum()),
                "follow_up_not_evaluable": int(follow_up.eq("not_evaluable").sum()),
                "criteria_2002_available": int(part["meets_2002"].notna().sum()),
                "criteria_2016_available": int(part["meets_2016"].notna().sum()),
                "criteria_unchecked": int(part["criteria_availability"].eq("unchecked").sum()),
                "criteria_partial": int(part["criteria_availability"].eq("partial").sum()),
                "criteria_discordance": int(part["criteria_discordance"].sum()),
                "classification_changed": int(part["classification_changed"].sum()),
                "classification_conflict": int(part["classification_conflict"].sum()),
                "unknown_classification": int(part["has_unknown_classification"].sum()),
                "sjd_comparator_overlap": int((part["is_sjd_analytic_cohort"] & part["has_comparator_history"]).sum()),
            })
    return pd.DataFrame(rows)


def _safe_codes(codes: tuple[str, ...]) -> str:
    known = [token for token in codes if token in KNOWN_CODES]
    if len(known) < len(codes):
        known.append("Unknown")
    return " | ".join(known) or "Unclassified"


def _safe_original(value: object) -> str | None:
    # Keep original number spellings when every token is a recognized code.
    # Free text in an unknown field could contain identifying information.
    if pd.isna(value):
        return None
    text = str(value)
    tokens = text.split("|")
    if all(re.fullmatch(r"\s*[+]?0*[1-8](?:\.0+)?\s*", token) for token in tokens):
        return text if len(text) <= 120 else None
    return None


def _events(history: pd.DataFrame) -> list[dict[str, object]]:
    dates = history["clinical_anchor_date"].combine_first(history["episode_start_date"])
    baseline = history.loc[history["is_reference_baseline"], "clinical_anchor_date"]
    zero = baseline.iloc[0] if len(baseline) else dates.min()
    events = []
    previous = None
    for row, day in zip(history.to_dict("records"), (dates - zero).dt.days):
        codes = _safe_codes(row["_codes"])
        changed = bool(row["_codes"] and previous is not None and codes != previous)
        events.append({
            "day": int(day) if pd.notna(day) else None,
            "codes": codes,
            "original": _safe_original(row["classification_original"]),
            "onAnchor": _safe_codes(row["_anchor_codes"]) if row["is_reference_baseline"] else None,
            "baseline": row["is_reference_baseline"], "status": row["classification_status"],
            "changed": changed, "clinical": row["clinical_visit"],
            "protocols": episode_protocols(row["_protocols"]),
        })
        if row["_codes"]:
            previous = codes
    return events


def report_payload(
    membership: pd.DataFrame, history: pd.DataFrame, inventory: pd.DataFrame,
) -> dict[str, object]:
    """Expose report-local aliases and relative dates with no original identifiers."""
    ids = membership["patient_id"].tolist()
    SystemRandom().shuffle(ids)
    aliases = patient_aliases(ids)
    histories = history.groupby("patient_id", sort=False)
    patients = []
    for row in membership.itertuples(index=False):
        events = _events(histories.get_group(row.patient_id))
        patients.append({
            "alias": aliases[row.patient_id], "group": row.cohort_group,
            "status": row.selection_status, "reason": row.selection_reason,
            "codes": _safe_codes(tuple((row.sjogrens_class_patient_values or "").split(" | "))
                                 if row.sjogrens_class_patient_values else ()),
            "visits": row.n_clinical_visits, "baseline": pd.notna(row.reference_baseline_date),
            "days": int(row.follow_up_days) if row.follow_up_status == "observed" else None,
            "protocols": sorted({protocol for event in events for protocol in event["protocols"]}),
            "events": events,
        })
    return {
        "patients": sorted(patients, key=lambda patient: patient["alias"]),
        "inventory": inventory.to_dict("records"),
        "protocols": PROTOCOL_FILTERS,
    }


def write_report(path: Path, payload: dict[str, object], *, consolidated: bool = False) -> None:
    """Write a standalone report with Plotly and safely embedded JSON."""
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = TEMPLATE.read_text(encoding="utf-8")
    extension = TEMPLATE.with_name("comparators").joinpath("pipeline_report.html.in")
    html = html.replace("<!-- PIPELINE_SECTION -->", extension.read_text(encoding="utf-8") if consolidated else "")
    if consolidated:
        html = html.replace("Comparator cohort inventory", "Comparator pipeline inventory")
    html = html.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", data)
    path.write_text(html, encoding="utf-8")
