"""Assign source activity to episodes using compact row signatures."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from time import perf_counter
from typing import Iterable

import pandas as pd
from tqdm import tqdm

from .config import (
    NATURAL_HISTORY,
    OPTIONAL_COMPATIBLE_DAYS,
    OPTIONAL_LONG_GAP_DAYS,
    OPTIONAL_NEAR_DAYS,
)
from .preparation import (
    _components,
    _data_columns,
    _display,
    has_information,
    _informative_columns,
    _is_15d_optional,
    _is_optional,
    _stable_id,
    _unique_values,
    get_episode_priority,
)


def episodes_are_complementary(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    """Return whether either unit contributes an informative field absent in the other."""
    return bool(_informative_columns(left) ^ _informative_columns(right))


def _documented_independent(rows: pd.DataFrame) -> bool:
    markers = ("documented_new_visit", "independent_visit", "distinct_clinical_event")
    return any(column in rows and has_information(rows[column]).any() and rows.loc[has_information(rows[column]), column].astype(str).str.casefold().isin({"1", "true", "yes", "y"}).any() for column in markers)


def _clinical_evidence(rows: pd.DataFrame) -> bool:
    components = _components(rows)
    physician = bool(components & {"essdai", "systems_review", "visit_summary", "physical_examination"})
    objective = bool(components & {"eye_examination", "salivary_flow", "oral_examination"})
    return len(components) >= 3 and physician and (objective or "esspri" in components)


def _date_stats(rows: pd.DataFrame) -> dict[str, object]:
    dates = sorted(rows["collection_date"].dropna().unique())
    start, end = (pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])) if dates else (pd.NaT, pd.NaT)
    span = (end - start).days if dates else pd.NA
    years = {date.year for date in dates}
    same_month_day = len(dates) > 1 and len({(date.month, date.day) for date in dates}) < len(dates)
    return {"start": start, "end": end, "span": span, "dates": dates, "cross_year": len(years) > 1, "possible_error": bool(span is not pd.NA and span >= 365 and same_month_day)}


@dataclass
class RowSignature:
    """Compact immutable matching metadata for one source row."""

    position: int
    patient_id: object
    row_id: object
    interval: str
    date: pd.Timestamp | None
    informative_mask: int
    component_mask: int
    independent: bool
    explicit_links: frozenset[tuple[str, str]]
    protocols: frozenset[str] = frozenset()
    samples_only: bool = False


@dataclass
class EpisodeState:
    """Mutable episode aggregate containing indices rather than clinical rows."""

    positions: list[int]
    informative_mask: int
    component_mask: int
    dates: list[pd.Timestamp] = field(default_factory=list)
    representative_interval: object = ""
    representative_date: object = pd.NaT

    def add(self, positions: Iterable[int], signatures: list[RowSignature]) -> None:
        """Add row positions and update compact aggregate signatures."""
        for position in positions:
            if position in self.positions:
                continue
            signature = signatures[position]
            self.positions.append(position)
            self.informative_mask |= signature.informative_mask
            self.component_mask |= signature.component_mask
            if signature.date is not None:
                self.dates.append(signature.date)
        self.dates.sort()


def _truthy_marker(value: object) -> bool:
    """Return whether a source value explicitly marks an independent visit."""
    return pd.notna(value) and str(value).strip().casefold() in {"1", "true", "yes", "y"}


def build_row_signatures(
    rows: pd.DataFrame, *, bounded: bool = False,
) -> tuple[list[RowSignature], list[str], dict[str, int]]:
    """Precompute compact per-row clinical and linkage signatures.

    Parameters
    ----------
    rows : pd.DataFrame
        Prepared atomic source rows.

    Returns
    -------
    tuple
        Row signatures, ordered clinical columns, and component bit positions.
    """
    clinical_columns = _data_columns(rows)
    presence = {
        column: has_information(rows[column]).to_numpy(dtype=bool)
        for column in clinical_columns
    }
    component_columns = sorted(column for column in rows if column.startswith("has_"))
    component_bits = {column: index for index, column in enumerate(component_columns)}
    link_columns = [
        str(column)
        for column in rows
        if any(
            term in str(column).casefold()
            for term in ("evaluation_id", "visit_id", "event_id", "encounter_id", "accession")
        )
    ]
    marker_columns = [
        column
        for column in ("documented_new_visit", "independent_visit", "distinct_clinical_event")
        if column in rows
    ]
    protocol_columns = [
        column for column in rows
        if str(column).split("__")[-1] in {"protocol", "source_protocol", "protocol_name"}
    ] if bounded else []
    signatures: list[RowSignature] = []
    for position in range(len(rows)):
        row = rows.iloc[position]
        informative_mask = 0
        for bit, column in enumerate(clinical_columns):
            if presence[column][position]:
                informative_mask |= 1 << bit
        component_mask = 0
        for column, bit in component_bits.items():
            if bool(row[column]):
                component_mask |= 1 << bit
        links = frozenset(
            (column, str(row[column]).strip())
            for column in link_columns
            if has_information(pd.Series([row[column]])).iloc[0]
        )
        raw_date = row["collection_date"]
        protocols = frozenset(
            str(row[column]).strip().casefold()
            for column in protocol_columns if has_information(pd.Series([row[column]])).iloc[0]
        )
        interval = row["interval_normalized"]
        signatures.append(
            RowSignature(
                position=position,
                patient_id=row["patient_id"],
                row_id=row["row_id_raw"],
                interval=interval,
                date=None if pd.isna(raw_date) else pd.Timestamp(raw_date),
                informative_mask=informative_mask,
                component_mask=component_mask,
                independent=any(_truthy_marker(row[column]) for column in marker_columns),
                explicit_links=links,
                protocols=protocols,
                samples_only=bounded and not component_mask and (
                    "ccgo" in interval or any("ccgo" in protocol for protocol in protocols)
                ),
            )
        )
    return signatures, clinical_columns, component_bits


def _signature_compatible(
    left: RowSignature, right: RowSignature
) -> tuple[bool, str, int | None]:
    """Evaluate Optional compatibility using compact signatures only."""
    days = None if left.date is None or right.date is None else abs((left.date - right.date).days)
    if left.independent or right.independent:
        return False, "documented distinct clinical event", days
    complementary = (left.informative_mask ^ right.informative_mask) != 0
    shared_component = (left.component_mask & right.component_mask) != 0
    if left.explicit_links & right.explicit_links and (complementary or shared_component):
        return True, "explicit same-evaluation linkage", days
    if days is None:
        return False, "missing date and insufficient explicit linkage", days
    if days >= OPTIONAL_LONG_GAP_DAYS:
        return False, "optional gap >=365 days", days
    if days <= OPTIONAL_NEAR_DAYS and (complementary or shared_component):
        return True, "nearby complementary activity", days
    if days <= OPTIONAL_COMPATIBLE_DAYS and complementary:
        return True, "compatible complementary activity", days
    if complementary and shared_component:
        return True, "strong component evidence across long optional gap", days
    return False, "insufficient evidence of same evaluation", days


def _candidate_signature_pairs(
    positions: list[int], signatures: list[RowSignature]
) -> tuple[list[tuple[int, int]], dict[str, int]]:
    """Generate sparse Optional candidate pairs without copying source rows."""
    dated = sorted(
        (position for position in positions if signatures[position].date is not None),
        key=lambda position: (signatures[position].date, str(signatures[position].row_id)),
    )
    candidates: list[tuple[int, int]] = []
    seen: set[frozenset[int]] = set()
    left = 0
    for right_index, right_position in enumerate(dated):
        right_date = signatures[right_position].date
        assert right_date is not None
        while left < right_index:
            left_date = signatures[dated[left]].date
            assert left_date is not None
            if (right_date - left_date).days < OPTIONAL_LONG_GAP_DAYS:
                break
            left += 1
        for prior_position in dated[left:right_index]:
            pair = frozenset((prior_position, right_position))
            seen.add(pair)
            candidates.append((prior_position, right_position))
    buckets: dict[tuple[object, ...], list[int]] = {}
    for position in positions:
        signature = signatures[position]
        if signature.date is not None:
            buckets.setdefault(("month_day", signature.date.month, signature.date.day), []).append(position)
        for link in signature.explicit_links:
            buckets.setdefault(("explicit", *link), []).append(position)
    for bucket in buckets.values():
        for index, first in enumerate(bucket):
            for second in bucket[index + 1 :]:
                pair = frozenset((first, second))
                if len(pair) < 2 or pair in seen:
                    continue
                seen.add(pair)
                candidates.append((first, second))
    theoretical = len(positions) * (len(positions) - 1) // 2
    return candidates, {
        "theoretical_pairs": theoretical,
        "candidate_pairs": len(candidates),
        "filtered_pairs": theoretical - len(candidates),
    }


def _event_identity(left: RowSignature, right: RowSignature) -> tuple[bool, bool]:
    """Return shared documented identity and evidence requiring separation."""
    left_links, right_links = dict(left.explicit_links), dict(right.explicit_links)
    shared = bool(left.explicit_links & right.explicit_links)
    separated = (
        left.independent or right.independent or left.samples_only or right.samples_only
        or any(left_links[key] != right_links[key] for key in left_links.keys() & right_links.keys())
        or bool(left.protocols and right.protocols and left.protocols.isdisjoint(right.protocols))
    )
    return shared, separated


def _fits_window(state: EpisodeState, dates: list[pd.Timestamp], window: int) -> bool:
    if not state.dates or not dates or pd.isna(state.representative_date):
        return False
    start, end = min(state.dates[0], dates[0]), max(state.dates[-1], dates[-1])
    return (
        (end - start).days <= window
        and max(abs((end - state.representative_date).days),
                abs((start - state.representative_date).days)) <= window
    )


def _principal_evidence(signature: RowSignature, physician: int) -> bool:
    scheduled = get_episode_priority(signature.interval).startswith("phase_") or (
        signature.interval.startswith(("baseline", "visit 1", "visit #1"))
    )
    return not signature.samples_only and bool(
        signature.independent or signature.component_mask & physician
        or scheduled and signature.component_mask
    )


def _identity_conflict(
    left: RowSignature, right: RowSignature, rows: pd.DataFrame, columns: list[str]
) -> bool:
    # Conflict resolution still belongs to 09c/09d when identity is documented.
    common = left.informative_mask & right.informative_mask
    while common:
        bit = common & -common
        common ^= bit
        column = columns[bit.bit_length() - 1]
        if column.startswith(("ids__", "_")) or "__" not in column:
            continue
        if len(_unique_values(rows[column].iloc[[left.position, right.position]])) > 1:
            return True
    return False


def _bounded_principals(
    positions: Iterable[int],
    rows: pd.DataFrame,
    signatures: list[RowSignature],
    clinical_columns: list[str],
    physician: int,
    metadata: dict[str, list[object]],
    window: int,
) -> list[EpisodeState]:
    """Build fixed-anchor principal groups using source event evidence."""
    groups: list[EpisodeState] = []
    ordered = sorted(positions, key=lambda p: (
        not _principal_evidence(signatures[p], physician),
        signatures[p].date or pd.Timestamp.max, str(signatures[p].row_id),
    ))
    for position in ordered:
        unit = signatures[position]
        clinical = _principal_evidence(unit, physician)
        candidates = []
        conflicted = False
        if unit.date is not None:
            for group in groups:
                if not _fits_window(group, [unit.date], window):
                    continue
                anchor = signatures[group.positions[0]]
                distance = abs((unit.date - group.representative_date).days)
                shared, separate = _event_identity(unit, anchor)
                if separate or any(_event_identity(unit, signatures[p])[1] for p in group.positions):
                    conflicted |= distance == 0
                    continue
                same_interval = bool(unit.interval) and unit.interval == anchor.interval
                ordinary_phases = all(get_episode_priority(s.interval).startswith("phase_") for s in (unit, anchor))
                if not shared and (ordinary_phases and not same_interval or distance and not same_interval):
                    continue
                complementary = bool(unit.informative_mask ^ group.informative_mask)
                if not shared and (not complementary or (clinical and _principal_evidence(anchor, physician)
                                   and (distance or unit.component_mask & group.component_mask))):
                    continue
                if not shared and any(
                    _identity_conflict(unit, signatures[p], rows, clinical_columns) for p in group.positions
                ):
                    conflicted = True
                    continue
                candidates.append(((not (shared and distance == 0), distance, not shared), group))
        candidates.sort(key=lambda candidate: candidate[0])
        tied = len(candidates) > 1 and candidates[0][0] == candidates[1][0]
        if candidates and not tied:
            group = candidates[0][1]
            group.add([position], signatures)
            anchor = signatures[group.positions[0]]
            if unit.interval == anchor.interval:
                rule = "bounded_normalized_interval"
            elif unit.date == anchor.date:
                rule = "same_day_complementary"
            else:
                rule = "bounded_documented_event"
            metadata["clinical_visit"][position] = metadata["clinical_visit"][anchor.position]
            metadata["visit_type"][position] = metadata["visit_type"][anchor.position]
        else:
            representative_date = unit.date if unit.date is not None else pd.NaT
            group = EpisodeState(
                [], 0, 0, representative_interval=rows["interval_name"].iloc[position],
                representative_date=representative_date,
            )
            group.add([position], signatures)
            groups.append(group)
            reason = (
                "missing source date" if unit.date is None else
                "ambiguous principal candidates" if tied else
                "incompatible source event" if conflicted else
                "sample-only event" if unit.samples_only else
                "insufficient principal evidence" if not clinical else ""
            )
            metadata["manual_review_required"][position] = bool(reason)
            metadata["manual_review_reason"][position] = reason
            metadata["clinical_visit"][position] = clinical and unit.date is not None and not tied
            metadata["visit_type"][position] = (
                "clinical_episode" if metadata["clinical_visit"][position] else
                "research_or_procedure_only_candidate" if unit.samples_only else
                "ambiguous" if tied or unit.date is None else "principal_partial_unattached"
            )
            rule = "bounded_standalone_principal"
        metadata["assignment_rule"][position] = rule
        metadata["merge_rule"][position] = rule
        metadata["merge_stage"][position] = "ordinary_interval"
    return groups


def _complete_link_position_clusters(
    positions: list[int],
    signatures: list[RowSignature],
    decision_counts: dict[str, int],
    pair_records: list[dict[str, object]],
    include_pair_records: bool,
    window: int | None = None,
    source: pd.DataFrame | None = None,
    clinical_columns: list[str] | None = None,
    physician: int = 0,
) -> tuple[list[list[int]], dict[str, int | float]]:
    """Cluster Optional row positions with cached complete-link compatibility."""
    generation_started = perf_counter()
    candidates, metrics = _candidate_signature_pairs(positions, signatures)
    metrics["optional_candidate_generation_seconds"] = perf_counter() - generation_started
    clustering_started = perf_counter()
    compatible: set[frozenset[int]] = set()
    for left, right in candidates:
        accepted, reason, days = _signature_compatible(signatures[left], signatures[right])
        if window is not None:
            first, second = signatures[left], signatures[right]
            shared, separate = _event_identity(first, second)
            two_assessments = all(
                sig.component_mask.bit_count() >= 3 and bool(sig.component_mask & physician)
                for sig in (first, second)
            )
            if days is None or days > window:
                accepted, reason = False, "outside experimental window or missing date"
            elif separate or (not shared and (two_assessments or _identity_conflict(
                first, second, source, clinical_columns
            ))):
                accepted, reason = False, "incompatible source event"
        decision_counts[reason] = decision_counts.get(reason, 0) + 1
        if accepted:
            compatible.add(frozenset((left, right)))
        if include_pair_records:
            pair_records.append(
                {
                "patient_id": signatures[left].patient_id,
                "row_id_a": signatures[left].row_id,
                "row_id_b": signatures[right].row_id,
                "days_apart": days,
                "decision": "merge_candidate" if accepted else "keep_separate",
                "reason": reason,
                "optional_cluster_id": "",
                }
            )
    clusters: list[list[int]] = []
    ordered = sorted(
        positions,
        key=lambda position: (
            pd.Timestamp.max if signatures[position].date is None else signatures[position].date,
            str(signatures[position].row_id),
        ),
    )
    for position in ordered:
        destinations = (
            cluster for cluster in clusters
            if all(frozenset((position, member)) in compatible for member in cluster)
        )
        if window is None:
            destination = next(destinations, None)
        else:
            unit = signatures[position]
            destination = min(destinations, default=None, key=lambda cluster: not any(
                unit.date == signatures[member].date for member in cluster
            ))
        if destination is None:
            clusters.append([position])
        else:
            destination.append(position)
    row_to_cluster: dict[object, str] = {}
    for cluster in clusters:
        cluster_id = _stable_id(
            "OC_", signatures[cluster[0]].patient_id, (signatures[p].row_id for p in cluster)
        )
        for position in cluster:
            row_to_cluster[signatures[position].row_id] = cluster_id
    recent_records = pair_records[-len(candidates) :] if include_pair_records and candidates else ()
    for record in recent_records:
        if row_to_cluster.get(record["row_id_a"]) == row_to_cluster.get(record["row_id_b"]):
            record["optional_cluster_id"] = row_to_cluster[record["row_id_a"]]
    metrics.update(
        {
            "evaluated_pairs": len(candidates),
            "clusters": len(clusters),
            "optional_clustering_seconds": perf_counter() - clustering_started,
        }
    )
    return clusters, metrics


def _nearest_signature_distance(cluster: EpisodeState, principal: EpisodeState) -> int | None:
    """Return minimum distance between two sorted episode date lists."""
    if not cluster.dates or not principal.dates:
        return None
    nearest: int | None = None
    for date in cluster.dates:
        position = bisect_left(principal.dates, date)
        for index in (position - 1, position):
            if 0 <= index < len(principal.dates):
                distance = abs((date - principal.dates[index]).days)
                nearest = distance if nearest is None else min(nearest, distance)
    return nearest


def assign_episodes(
    atomic_units: pd.DataFrame, include_pair_records: bool = True,
    *, max_episode_span_days: int | None = None,
) -> pd.DataFrame:
    """Freeze episode assignment from compact source signatures.

    Parameters
    ----------
    atomic_units : pd.DataFrame
        One atomic activity unit per raw row, with an unmodified collection date.
    include_pair_records : bool
        Materialize the optional-pair audit records.
    max_episode_span_days : int or None
        Enable experimental fixed-anchor, compatible merges bounded by this
        inclusive calendar-day ceiling. None uses the production rules.
    """
    window = max_episode_span_days
    if window is not None and window < 0:
        raise ValueError("The experimental episode window must be nonnegative")
    total_started = perf_counter()
    prepared = atomic_units.reset_index(drop=True)
    signature_started = perf_counter()
    signatures, clinical_columns, component_bits = build_row_signatures(prepared, bounded=window is not None)
    signature_seconds = perf_counter() - signature_started
    physician = sum(
        1 << component_bits[name]
        for name in ("has_essdai", "has_systems_review", "has_visit_summary", "has_physical_examination")
        if name in component_bits
    )
    n_rows = len(prepared)
    metadata: dict[str, list[object]] = {
        "assignment_rule": ["standalone_record"] * n_rows,
        "merge_stage": ["standalone"] * n_rows,
        "merge_rule": ["standalone_record"] * n_rows,
        "manual_review_required": [False] * n_rows,
        "manual_review_reason": [""] * n_rows,
        "representative_interval": [""] * n_rows,
        "representative_date": [pd.NaT] * n_rows,
        "episode_precedence": [0] * n_rows,
        "optional_cluster_id": [""] * n_rows,
        "optional_adjudication": ["not_optional"] * n_rows,
        "visit_type": ["clinical_episode"] * n_rows,
        "clinical_visit": [True] * n_rows,
        "clinical_episode_id": [""] * n_rows,
    }
    if window is not None:
        metadata["anchor_rule"] = [""] * n_rows
    patients: dict[object, list[int]] = {}
    for signature in signatures:
        patients.setdefault(signature.patient_id, []).append(signature.position)
    episodes: list[EpisodeState] = []
    pairs: list[dict[str, object]] = []
    clusters_qc: list[dict[str, object]] = []
    adjudications: list[dict[str, object]] = []
    unresolved: list[dict[str, object]] = []
    audits: list[dict[str, object]] = []
    decision_counts: dict[str, int] = {}
    optional_counts: list[int] = []
    timings = {
        "principal_grouping_seconds": 0.0,
        "natural_15d_seconds": 0.0,
        "optional_candidate_generation_seconds": 0.0,
        "optional_clustering_seconds": 0.0,
        "optional_main_assignment_seconds": 0.0,
    }
    pair_metrics = {key: 0 for key in ("theoretical_pairs", "candidate_pairs", "evaluated_pairs", "filtered_pairs", "clusters")}

    for patient_id in tqdm(sorted(patients, key=str), desc="Building clinical episodes"):
        positions = patients[patient_id]
        started = perf_counter()
        principal_groups: dict[str, list[int]] = {}
        optional_positions: list[int] = []
        for position in positions:
            signature = signatures[position]
            if _is_optional(signature.interval):
                optional_positions.append(position)
            else:
                principal_groups.setdefault(signature.interval, []).append(position)
        principals = [] if window is None else _bounded_principals(
            (p for group in principal_groups.values() for p in group), prepared,
            signatures, clinical_columns, physician, metadata, window,
        )
        for group_positions in principal_groups.values() if window is None else ():
            first = prepared.iloc[group_positions[0]]
            dates = sorted(signatures[p].date for p in group_positions if signatures[p].date is not None)
            state = EpisodeState(
                positions=list(group_positions),
                informative_mask=0,
                component_mask=0,
                dates=dates,
                representative_interval=first["interval_name"],
                representative_date=dates[0] if dates else pd.NaT,
            )
            for position in group_positions:
                state.informative_mask |= signatures[position].informative_mask
                state.component_mask |= signatures[position].component_mask
                metadata["assignment_rule"][position] = "same_normalized_interval_all_dates"
                metadata["merge_rule"][position] = "same_normalized_interval_all_dates"
                metadata["merge_stage"][position] = "ordinary_interval"
            principals.append(state)
        timings["principal_grouping_seconds"] += perf_counter() - started

        started = perf_counter()
        natural = next(
            (state for state in principals if signatures[state.positions[0]].interval == NATURAL_HISTORY),
            None,
        )
        eligible_fifteen = [
            position
            for position in optional_positions
            if window is None and _is_15d_optional(signatures[position].interval) and not signatures[position].independent
        ]
        eligible_set = set(eligible_fifteen)
        remaining = [position for position in optional_positions if position not in eligible_set]
        direct_fifteen: list[list[int]] = []
        if eligible_fifteen and natural is not None:
            baseline_mask = natural.informative_mask
            baseline_dates = list(natural.dates)
            natural.add(eligible_fifteen, signatures)
            for offset, position in enumerate(eligible_fifteen):
                cluster_id = _stable_id("OC_", patient_id, [signatures[position].row_id])
                metadata["optional_cluster_id"][position] = cluster_id
                metadata["optional_adjudication"][position] = "attached_to_natural_15d"
                metadata["assignment_rule"][position] = "15d_optional_to_natural_default"
                metadata["merge_rule"][position] = "15d_optional_to_natural_default"
                metadata["merge_stage"][position] = "15d_reintegration"
                adjudications.append(
                    {
                        "patient_id": patient_id,
                        "row_id_raw": signatures[position].row_id,
                        "optional_cluster_id": cluster_id,
                        "candidate_episode_ids": "Natural History",
                        "candidate_distances_days": _nearest_signature_distance(
                            EpisodeState([position], signatures[position].informative_mask, signatures[position].component_mask, [signatures[position].date] if signatures[position].date else []),
                            EpisodeState([], baseline_mask, natural.component_mask, baseline_dates),
                        ),
                        "new_fields": "",
                        "decision": "attached_to_natural_15d",
                        "justification": "15-D transversal default; no documented distinct event",
                        "confidence": "provisional",
                    }
                )
        elif eligible_fifteen:
            direct_fifteen.append(eligible_fifteen)
        timings["natural_15d_seconds"] += perf_counter() - started
        optional_counts.append(len(remaining))

        optional_clusters, cluster_metrics = _complete_link_position_clusters(
            remaining,
            signatures,
            decision_counts,
            pairs,
            include_pair_records, window, prepared, clinical_columns, physician,
        )
        optional_clusters.extend(direct_fifteen)
        for key in pair_metrics:
            pair_metrics[key] += int(cluster_metrics.get(key, 0))
        timings["optional_candidate_generation_seconds"] += float(cluster_metrics.get("optional_candidate_generation_seconds", 0.0))
        timings["optional_clustering_seconds"] += float(cluster_metrics.get("optional_clustering_seconds", 0.0))

        started = perf_counter()
        for cluster_positions in optional_clusters:
            cluster_mask = 0
            component_mask = 0
            cluster_dates: list[pd.Timestamp] = []
            independent = False
            for position in cluster_positions:
                signature = signatures[position]
                cluster_mask |= signature.informative_mask
                component_mask |= signature.component_mask
                independent |= signature.independent
                if signature.date is not None:
                    cluster_dates.append(signature.date)
            cluster_dates.sort()
            cluster = EpisodeState(cluster_positions, cluster_mask, component_mask, cluster_dates)
            cluster_id = _stable_id("OC_", patient_id, (signatures[p].row_id for p in cluster_positions))
            for position in cluster_positions:
                metadata["optional_cluster_id"][position] = cluster_id
            clinical = independent or (
                component_mask.bit_count() >= 3
                and any(
                    component_mask & (1 << component_bits.get(f"has_{name}", 10_000))
                    for name in ("essdai", "systems_review", "visit_summary", "physical_examination")
                    if f"has_{name}" in component_bits
                )
                and any(
                    component_mask & (1 << component_bits.get(f"has_{name}", 10_000))
                    for name in ("eye_examination", "salivary_flow", "oral_examination", "esspri")
                    if f"has_{name}" in component_bits
                )
            )
            candidates = []
            review_incompatible = False
            for index, principal in enumerate(principals):
                if window is None:
                    distance = _nearest_signature_distance(cluster, principal)
                    if distance is not None:
                        candidates.append((distance, index, principal, distance))
                    continue
                if not _fits_window(principal, cluster_dates, window):
                    continue
                if not metadata["clinical_visit"][principal.positions[0]]:
                    continue
                identity = [
                    _event_identity(signatures[p], signatures[q])
                    for p in cluster_positions for q in principal.positions
                ]
                shared = any(same for same, _ in identity)
                separate = any(distinct for _, distinct in identity)
                exact_documented = any(
                    signatures[p].date == principal.representative_date and
                    bool(signatures[p].explicit_links & signatures[q].explicit_links)
                    for p in cluster_positions for q in principal.positions
                )
                if separate or (not shared and any(
                    _identity_conflict(signatures[p], signatures[q], prepared, clinical_columns)
                    for p in cluster_positions for q in principal.positions
                )):
                    review_incompatible = True
                    continue
                if not shared and (clinical or not (cluster_mask ^ principal.informative_mask)):
                    continue
                distance = max(abs((date - principal.representative_date).days) for date in cluster_dates)
                candidates.append((distance, index, principal, (not exact_documented, distance, not shared)))
            candidates.sort(key=lambda item: (item[0], str(item[2].representative_interval)) if window is None else item[3])
            tied = len(candidates) > 1 and candidates[0][3] == candidates[1][3]
            complementary = bool(
                candidates and (window is not None or (cluster_mask ^ candidates[0][2].informative_mask))
            )
            attach = bool(
                candidates
                and not tied
                and not independent
                and complementary
                and (
                    candidates[0][0] <= OPTIONAL_COMPATIBLE_DAYS
                    or (candidates[0][0] < OPTIONAL_LONG_GAP_DAYS and component_mask)
                )
            )
            if attach:
                distance, _, principal, _ = candidates[0]
                precedence = len(principal.positions)
                principal.add(cluster_positions, signatures)
                decision = "attached_to_main"
                for offset, position in enumerate(cluster_positions):
                    metadata["optional_adjudication"][position] = decision
                    metadata["assignment_rule"][position] = "optional_cluster_to_main"
                    metadata["merge_rule"][position] = "optional_cluster_to_main"
                    metadata["merge_stage"][position] = "optional_to_main"
                    if window is not None:
                        metadata["clinical_visit"][position] = metadata["clinical_visit"][principal.positions[0]]
                        metadata["visit_type"][position] = metadata["visit_type"][principal.positions[0]]
                        if _is_15d_optional(signatures[position].interval):
                            metadata["merge_stage"][position] = "bounded_15d_reintegration"
                    metadata["episode_precedence"][position] = precedence + offset
            else:
                sample_only = window is not None and any(signatures[p].samples_only for p in cluster_positions)
                if window is not None and (tied or not cluster_dates or sample_only):
                    clinical = False
                decision = "independent_clinical" if clinical else (
                    "unresolved" if tied or not cluster_dates or review_incompatible else "partial_unattached"
                )
                visit_type = "optional_independent_clinical" if clinical else (
                    "optional_unresolved" if decision == "unresolved" else "optional_partial_unattached"
                )
                if sample_only:
                    visit_type = "research_or_procedure_only_candidate"
                if window is not None:
                    # Anchor an independent clinical evaluation on clinical documentation.
                    cluster_positions.sort(key=lambda p: (
                        not bool(signatures[p].component_mask & physician),
                        signatures[p].date or pd.Timestamp.max, str(signatures[p].row_id),
                    ))
                first = prepared.iloc[cluster_positions[0]]
                cluster.representative_interval = first["interval_name"]
                cluster.representative_date = (
                    signatures[cluster_positions[0]].date or pd.NaT if window is not None
                    else cluster_dates[0] if cluster_dates else pd.NaT
                )
                principals.append(cluster)
                reason = "ambiguous principal candidates" if tied else (
                    "missing source date" if not cluster_dates else
                    "sample-only event" if sample_only else
                    "incompatible source event" if review_incompatible else
                    "" if clinical and window is not None else "partial Optional evidence"
                )
                for offset, position in enumerate(cluster_positions):
                    metadata["optional_adjudication"][position] = decision
                    metadata["assignment_rule"][position] = decision
                    metadata["merge_rule"][position] = decision
                    metadata["merge_stage"][position] = "optional_residual"
                    metadata["episode_precedence"][position] = offset
                    metadata["visit_type"][position] = visit_type
                    metadata["clinical_visit"][position] = clinical
                    metadata["manual_review_required"][position] = not clinical or (window is not None and review_incompatible)
                    metadata["manual_review_reason"][position] = reason
                if decision == "unresolved":
                    unresolved.append(
                        {
                            "patient_id": patient_id,
                            "optional_cluster_id": cluster_id,
                            "row_ids": _display(signatures[p].row_id for p in cluster_positions),
                            "reason": reason,
                            "candidate_intervals": _display(item[2].representative_interval for item in candidates),
                        }
                    )
            destination = candidates[0][2].representative_interval if attach else ""
            clusters_qc.append(
                {
                    "patient_id": patient_id,
                    "optional_cluster_id": cluster_id,
                    "row_ids": _display(signatures[p].row_id for p in cluster_positions),
                    "source_dates": _display(cluster_dates),
                    "components": component_mask,
                    "clinical_potential": clinical,
                    "destination": destination,
                    "classification": "clinical" if clinical else ("ambiguous" if decision == "unresolved" else "complementary"),
                }
            )
            for position in cluster_positions:
                adjudications.append(
                    {
                        "patient_id": patient_id,
                        "row_id_raw": signatures[position].row_id,
                        "optional_cluster_id": cluster_id,
                        "candidate_episode_ids": _display(item[2].representative_interval for item in candidates),
                        "candidate_distances_days": _display(item[0] for item in candidates),
                        "new_fields": "",
                        "decision": decision,
                        "justification": metadata["assignment_rule"][position],
                        "confidence": "high" if clinical or attach else "review",
                    }
                )
        timings["optional_main_assignment_seconds"] += perf_counter() - started
        episodes.extend(principals)

    freeze_started = perf_counter()
    for episode in episodes:
        episode_id = _stable_id(
            "EP_", signatures[episode.positions[0]].patient_id, (signatures[p].row_id for p in episode.positions)
        )
        representative_interval = episode.representative_interval
        representative_date = episode.representative_date
        for precedence, position in enumerate(episode.positions):
            metadata["clinical_episode_id"][position] = episode_id
            metadata["representative_interval"][position] = representative_interval
            metadata["representative_date"][position] = representative_date
            if window is not None:
                first = episode.positions[0]
                metadata["anchor_rule"][position] = (
                    "missing_source_date" if pd.isna(representative_date) else
                    "physician_evaluation" if signatures[first].component_mask & physician else
                    "documented_clinical_event" if metadata["clinical_visit"][first] else
                    "first_source_collection"
                )
            if metadata["episode_precedence"][position] == 0:
                metadata["episode_precedence"][position] = precedence
        if len(episode.positions) > 1:
            episode_rows = prepared.iloc[episode.positions]
            stats = _date_stats(episode_rows)
            audits.append(
                {
                    "patient_id": signatures[episode.positions[0]].patient_id,
                    "clinical_episode_id": episode_id,
                    "row_ids": _display(signatures[p].row_id for p in episode.positions),
                    "intervals": _display(episode_rows["interval_name"]),
                    "merge_rule": _display(metadata["merge_rule"][p] for p in episode.positions),
                    "merged": True,
                    "episode_span_days": stats["span"],
                    "reason": "staged reconstruction",
                }
            )
    result = prepared.assign(**metadata).sort_values(["patient_id", "row_id_raw"])
    optional_series = pd.Series(optional_counts, dtype="int64")
    performance = {
        "episode_assignment_seconds": perf_counter() - total_started,
        "metadata_signatures_seconds": signature_seconds,
        "freeze_assignment_seconds": perf_counter() - freeze_started,
        "n_candidates_total": pair_metrics["candidate_pairs"],
        "n_merges_total": len(audits),
        "clinical_columns": len(clinical_columns),
        "decision_counts": decision_counts,
        **pair_metrics,
        **timings,
        "optional_per_patient_p50": float(optional_series.quantile(0.50)) if len(optional_series) else 0.0,
        "optional_per_patient_p95": float(optional_series.quantile(0.95)) if len(optional_series) else 0.0,
        "optional_per_patient_max": int(optional_series.max()) if len(optional_series) else 0,
    }
    result.attrs.update(
        {
            "merge_decision_audit": pd.DataFrame(audits),
            "merge_incompatibilities": pd.DataFrame(),
            "optional_pair_candidates": pd.DataFrame(pairs),
            "optional_clusters": pd.DataFrame(clusters_qc),
            "optional_adjudication": pd.DataFrame(adjudications),
            "unresolved_assignments": pd.DataFrame(unresolved),
            "performance_metrics": performance,
        }
    )
    return result


def propagate_episode_assignments(flagged_rows: pd.DataFrame, assigned_units: pd.DataFrame) -> pd.DataFrame:
    """Propagate assignment metadata without modifying original source values."""
    columns = ["row_id_raw", "clinical_episode_id", "assignment_rule", "merge_stage", "merge_rule", "manual_review_required", "manual_review_reason", "representative_interval", "representative_date", "episode_precedence", "optional_cluster_id", "optional_adjudication", "visit_type", "clinical_visit"]
    if "anchor_rule" in assigned_units:
        columns.append("anchor_rule")
    # Runtime audit DataFrames in attrs are not merge inputs.
    assignment_metadata = assigned_units.copy(deep=False)
    assignment_metadata.attrs = {}
    result = flagged_rows.merge(assignment_metadata[columns], on="row_id_raw", how="left", validate="one_to_one").sort_values("_source_order")
    result.attrs.update(assigned_units.attrs); return result
