"""Production episode grouping after explicit local adjudications.

Group remaining records by normalized interval, with Natural History/15D
identity and unique ordinary Optional attachments within 210 days. The historical assigner remains available for
the original temporal sensitivity experiment.
"""
from __future__ import annotations

from time import perf_counter

import pandas as pd

from .assignment import _clinical_evidence, _documented_independent, _date_stats
from .config import NATURAL_HISTORY
from .preparation import _display, _is_15d_optional, _is_optional, _stable_id


def interval_group_key(interval: str) -> str:
    """15D labels are source annotations within Natural History."""
    return NATURAL_HISTORY if _is_15d_optional(interval) else interval


OPTIONAL_ATTACH_DAYS = 210


def assign_by_interval(atomic_units: pd.DataFrame, include_pair_records: bool = True, *, protected_principals=()) -> pd.DataFrame:
    """Freeze deterministic interval groups; never alter source rows or dates."""
    del include_pair_records  # Group-level decisions are always retained in QC.
    started = perf_counter()
    result = atomic_units.reset_index(drop=True).copy()
    result.attrs = {}
    # Keep the established assignment schema, including when no residual rows remain.
    defaults = {
        "clinical_episode_id": "", "assignment_rule": "same_normalized_interval_all_dates",
        "merge_stage": "ordinary_interval", "merge_rule": "same_normalized_interval_all_dates",
        "manual_review_required": False, "manual_review_reason": "",
        "representative_interval": "", "representative_date": pd.NaT,
        "episode_precedence": 0, "optional_cluster_id": "",
        "optional_adjudication": "not_optional", "visit_type": "clinical_episode",
        "clinical_visit": False,
    }
    for column, value in defaults.items():
        result[column] = value
    groups = []
    named = result["interval_normalized"].fillna("").ne("")
    keys = result.loc[named, "interval_normalized"].map(interval_group_key)
    for (_, interval), rows in result.loc[named].groupby(
        [result.loc[named, "patient_id"], keys], sort=False
    ):
        groups.append((interval, rows))
    # Missing labels do not establish shared interval identity.
    groups.extend(("", result.loc[[idx]]) for idx in result.index[~named])
    audits = []
    for interval, rows in groups:
        ordered = rows.sort_values(["collection_date", "row_id_raw"], na_position="last")
        natural_rows = ordered.loc[ordered["interval_normalized"].eq(NATURAL_HISTORY)]
        fifteen = ordered["interval_normalized"].map(_is_15d_optional)
        reintegrated = interval == NATURAL_HISTORY and fifteen.any()
        # Prefer the original Natural History anchor; only use 15D when absent.
        anchor_pool = natural_rows if reintegrated and not natural_rows.empty else ordered
        dated_pool = anchor_pool.loc[anchor_pool["collection_date"].notna()]
        anchor = (dated_pool if not dated_pool.empty else anchor_pool).iloc[0]
        if reintegrated and pd.isna(anchor["collection_date"]):
            dated_all = ordered.loc[ordered["collection_date"].notna()]
            if not dated_all.empty:
                anchor = dated_all.iloc[0]
        if reintegrated:
            ordered = pd.concat([ordered.loc[[anchor.name]], ordered.drop(index=anchor.name)])
        indices = ordered.index
        dates = _date_stats(ordered)
        dated = pd.notna(dates["start"])
        optional = _is_optional(interval)
        evidence = _documented_independent(ordered) or _clinical_evidence(ordered)
        # Preserve the historical independent-Optional clinical evidence criterion,
        # without using it to determine membership. Undated/unnamed records cannot
        # establish a clinical visit. Explicit manual clinical status overrides this.
        clinical = bool(dated and interval and (not optional or evidence))
        if "ccgo" in interval and not evidence:
            clinical = False
        visit_type = ("optional_independent_clinical" if clinical else "optional_partial_unattached") if optional else (
            "clinical_episode" if clinical else "research_or_procedure_only_candidate"
        )
        rule = "same_normalized_interval_all_dates" if interval else "missing_interval_standalone"
        eid = _stable_id("EP_", anchor["patient_id"], ordered["row_id_raw"])
        reason = ("missing interval label" if not interval else
                  "missing source date" if not dated else
                  "partial Optional evidence" if optional and not clinical else
                  "nonclinical CCGO interval" if not clinical else "")
        result.loc[indices, "clinical_episode_id"] = eid
        result.loc[indices, "representative_interval"] = (natural_rows.iloc[0]["interval_name"] if reintegrated and not natural_rows.empty else "Natural History Protocol 478 Interval" if reintegrated else anchor["interval_name"])
        result.loc[indices, "representative_date"] = anchor["collection_date"]
        result.loc[indices, "episode_precedence"] = range(len(indices))
        result.loc[indices, "assignment_rule"] = rule
        result.loc[indices, "merge_rule"] = rule
        result.loc[indices, "merge_stage"] = "ordinary_interval" if interval else "standalone"
        result.loc[indices, "clinical_visit"] = clinical
        result.loc[indices, "visit_type"] = visit_type
        result.loc[indices, "manual_review_required"] = bool(reason)
        result.loc[indices, "manual_review_reason"] = reason
        if reintegrated:
            attached = ordered.index[fifteen.reindex(ordered.index)]
            result.loc[attached, "optional_adjudication"] = "attached_to_natural_15d"
            result.loc[indices, "assignment_rule"] = "natural_history_15d_equivalence"
            result.loc[indices, "merge_rule"] = "natural_history_15d_equivalence"
            result.loc[indices, "merge_stage"] = "15d_reintegration"
            rule = "natural_history_15d_equivalence"
        if optional:
            result.loc[indices, "optional_adjudication"] = (
                "independent_clinical" if clinical else "partial_unattached"
            )
        if len(rows) > 1:
            audits.append({
                "patient_id": anchor["patient_id"], "clinical_episode_id": eid,
                "row_ids": _display(ordered["row_id_raw"]),
                "intervals": _display(ordered["interval_name"]), "merge_rule": rule,
                "merged": True, "episode_span_days": dates["span"],
                "reason": "15D annotations belong to Natural History; no temporal constraint" if reintegrated else "same patient and normalized interval; no temporal constraint",
            })
    # Freeze original principal anchors before evaluating any Optional. No chaining.
    principal = {}
    optional_groups = []
    for (pid, eid), part in result.groupby(["patient_id", "clinical_episode_id"], sort=False):
        first = part.sort_values("episode_precedence").iloc[0]
        key = interval_group_key(first["interval_normalized"] or "")
        if _is_optional(key):
            optional_groups.append((pid, eid, part))
        elif key and bool(first["clinical_visit"]) and pd.notna(first["representative_date"]):
            principal.setdefault(pid, []).append((eid, first["representative_date"], first["representative_interval"], False))
    for pid, eid, date, label in protected_principals:
        if pd.notna(date):
            principal.setdefault(pid, []).append((eid, date, label, True))

    decisions = []
    attachments = {}
    for pid, eid, part in optional_groups:
        dates = part["collection_date"].dropna()
        candidates = []
        for target, anchor, label, protected in principal.get(pid, []):
            distances = (dates - anchor).dt.days.abs()
            if distances.le(OPTIONAL_ATTACH_DAYS).any():
                candidates.append((target, label, protected, bool(len(dates)==len(part) and distances.le(OPTIONAL_ATTACH_DAYS).all()), int(distances.min())))
        unique = len(candidates)==1 and candidates[0][3] and not candidates[0][2]
        if unique:
            target = candidates[0][0]
            attachments.setdefault((pid,target), []).append((eid, part.index.tolist()))
            outcome = "attached_to_main"
        else:
            outcome = ("competing_intervals" if len(candidates)>1 else
                       "protected_manual_target" if candidates and candidates[0][2] else
                       "incomplete_window" if candidates else "no_eligible_interval")
            if candidates:
                result.loc[part.index, "manual_review_required"] = True
                result.loc[part.index, "manual_review_reason"] = outcome
                result.loc[part.index, "optional_adjudication"] = outcome
        decisions.append(dict(patient_id=pid, optional_episode_id=eid,
            optional_interval=part["representative_interval"].iloc[0],
            optional_row_ids=_display(part["row_id_raw"]),
            candidate_count=len(candidates), candidate_intervals=_display([x[1] for x in candidates]),
            candidate_min_distances_days=_display([x[4] for x in candidates]),
            decision=outcome, target_episode_id=candidates[0][0] if unique else ""))

    for (pid,target), groups_to_attach in attachments.items():
        main_idx = result.index[result["clinical_episode_id"].eq(target)].tolist()
        main = result.loc[main_idx].sort_values("episode_precedence")
        first = main.iloc[0]
        opt_idx = [idx for _, indices in groups_to_attach for idx in indices]
        opts = result.loc[opt_idx].sort_values(["collection_date","row_id_raw"],na_position="last")
        combined = pd.concat([main,opts])
        new_id = _stable_id("EP_",pid,combined["row_id_raw"])
        result.loc[combined.index,"clinical_episode_id"] = new_id
        result.loc[combined.index,"episode_precedence"] = range(len(combined))
        for column in ("representative_interval","representative_date","clinical_visit","visit_type"):
            result.loc[opt_idx,column] = first[column]
        result.loc[opt_idx,"assignment_rule"] = "optional_to_unique_main_210d"
        result.loc[opt_idx,"merge_rule"] = "optional_to_unique_main_210d"
        result.loc[opt_idx,"merge_stage"] = "optional_reintegration"
        result.loc[opt_idx,"optional_adjudication"] = "attached_to_main"
        result.loc[opt_idx,"manual_review_required"] = False
        result.loc[opt_idx,"manual_review_reason"] = ""
        removed = {target, *(eid for eid,_ in groups_to_attach)}
        audits = [a for a in audits if a["clinical_episode_id"] not in removed]
        audits.append(dict(patient_id=pid,clinical_episode_id=new_id,
            row_ids=_display(combined["row_id_raw"]),intervals=_display(combined["interval_name"]),
            merge_rule="optional_to_unique_main_210d",merged=True,
            episode_span_days=_date_stats(combined)["span"],
            reason="unique original clinical anchor within 210 days of every Optional source date; no competing interval"))
        for d in decisions:
            if d["patient_id"]==pid and d["target_episode_id"]==target:
                d["target_episode_id"]=new_id
    decision_table = pd.DataFrame(decisions, columns=["patient_id","optional_episode_id","optional_interval",
        "optional_row_ids","candidate_count","candidate_intervals","candidate_min_distances_days","decision","target_episode_id"])
    result = result.sort_values(["patient_id", "row_id_raw"])
    result.attrs.update({
        "merge_decision_audit": pd.DataFrame(audits, columns=[
            "patient_id", "clinical_episode_id", "row_ids", "intervals", "merge_rule",
            "merged", "episode_span_days", "reason"
        ]),
        "merge_incompatibilities": pd.DataFrame(),
        "optional_pair_candidates": pd.DataFrame(),
        "optional_clusters": pd.DataFrame(),
        "optional_adjudication": decision_table,
        "unresolved_assignments": decision_table.loc[decision_table["decision"].isin(["competing_intervals","protected_manual_target","incomplete_window"])].copy(),
        "performance_metrics": {
            "assignment_policy": "manual_then_interval_15d_natural_optional_unique_210d",
            "optional_attach_days": OPTIONAL_ATTACH_DAYS,
            "optional_groups_attached": sum(len(v) for v in attachments.values()),
            "optional_groups_competing": sum(d["decision"]=="competing_intervals" for d in decisions),
            "optional_groups_protected": sum(d["decision"]=="protected_manual_target" for d in decisions),
            "metadata_signatures_seconds": 0.0,
            "episode_assignment_seconds": perf_counter() - started,
            "n_candidates_total": sum(d["candidate_count"] for d in decisions), "n_merges_total": len(result)-result["clinical_episode_id"].nunique(),
        },
    })
    return result
