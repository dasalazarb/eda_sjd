"""Link laboratory measurements to authoritative clinical episodes."""

from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from .config import ANCHOR_MATCH_DAYS, OPTIONAL_LAB_MATCH_DAYS
from .normalization import _normalize_patient_id, _resolve


def attach_clinical_context(
    labs: pd.DataFrame, spine: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach authoritative baseline fields and optional episode associations."""
    episodes = spine.copy()
    patient_source = _resolve(
        episodes.columns, ["patient_id", "ids__patient_record_number"]
    )
    if patient_source is None:
        raise KeyError("Clinical episode spine lacks patient_id")
    episodes["patient_id"] = _normalize_patient_id(episodes[patient_source])
    date_columns = [
        "episode_start_date",
        "clinical_anchor_date",
        "episode_end_date",
        "clinical_baseline_date",
    ]
    required = {"clinical_episode_id", "clinical_baseline_episode_id", *date_columns}
    if not required.issubset(episodes.columns):
        raise KeyError(
            f"Clinical episode spine missing: {sorted(required - set(episodes.columns))}"
        )
    for column in date_columns:
        episodes[column] = pd.to_datetime(
            episodes[column], errors="coerce"
        ).dt.normalize()
    baseline = episodes[
        ["patient_id", "clinical_baseline_episode_id", "clinical_baseline_date"]
    ].drop_duplicates()
    if baseline.duplicated("patient_id").any():
        raise ValueError("A patient has conflicting authoritative clinical baselines")
    out = labs.merge(baseline, how="left", on="patient_id", validate="many_to_one")
    out["has_clinical_baseline"] = (
        out["clinical_baseline_episode_id"].notna()
        & out["clinical_baseline_date"].notna()
    )
    out["days_from_clinical_baseline"] = (
        out["lab_date"] - out["clinical_baseline_date"]
    ).dt.days
    ambiguous_rows: list[dict[str, object]] = []
    matches: list[dict[str, object]] = []
    by_patient = {
        key: group for key, group in episodes.groupby("patient_id", sort=False)
    }
    empty = episodes.iloc[0:0]

    @lru_cache(maxsize=None)
    def match_date(patient_id, lab_date):
        # Clinical matching depends only on patient and date, not on analyte.
        candidates = by_patient.get(patient_id, empty)
        inside = candidates[
            (candidates["episode_start_date"] <= lab_date)
            & (lab_date <= candidates["episode_end_date"])
        ].copy()
        minimum = pd.NA

        if not inside.empty:
            # Being inside the authoritative episode window has priority over
            # anchor proximity. A single containing episode remains a valid
            # match even when its optional anchor is missing.
            inside["_distance"] = (
                inside["clinical_anchor_date"] - lab_date
            ).dt.days.abs()
            if len(inside) == 1:
                winners = inside.copy()
            else:
                valid_anchor = inside[inside["_distance"].notna()].copy()
                if valid_anchor.empty:
                    # With overlapping windows and no usable anchors there is
                    # no objective basis for selecting one episode.
                    winners = inside.copy()
                else:
                    minimum = valid_anchor["_distance"].min()
                    winners = valid_anchor[valid_anchor["_distance"].eq(minimum)].copy()
            eligible = True
        else:
            # Outside all windows, only a valid anchor within ±10 days can
            # provide the secondary episode association.
            pool = candidates.copy()
            pool["_distance"] = (
                pool["clinical_anchor_date"] - lab_date
            ).dt.days.abs()
            valid_anchor = pool[pool["_distance"].notna()].copy()
            if valid_anchor.empty:
                winners = valid_anchor
                eligible = False
            else:
                minimum = valid_anchor["_distance"].min()
                winners = valid_anchor[valid_anchor["_distance"].eq(minimum)].copy()
                eligible = minimum <= ANCHOR_MATCH_DAYS

        ambiguous = eligible and len(winners) > 1
        record = {}
        if ambiguous:
            for number, (_, candidate) in enumerate(winners.head(2).iterrows(), 1):
                record[f"candidate_episode_id_{number}"] = candidate[
                    "clinical_episode_id"
                ]
                record[f"candidate_anchor_date_{number}"] = candidate[
                    "clinical_anchor_date"
                ]
                record[f"candidate_distance_{number}"] = candidate["_distance"]
        winner = (
            winners.iloc[0]
            if eligible and not ambiguous and not winners.empty
            else None
        )
        method = (
            "ambiguous"
            if ambiguous
            else (
                "inside_episode_window"
                if winner is not None and not inside.empty
                else (
                    "closest_anchor_le10d" if winner is not None else "no_episode_match"
                )
            )
        )
        return {
                "matched_clinical_episode_id": (
                    winner["clinical_episode_id"] if winner is not None else pd.NA
                ),
                "matched_clinical_anchor_date": (
                    winner["clinical_anchor_date"] if winner is not None else pd.NaT
                ),
                "days_from_clinical_anchor": (
                    (lab_date - winner["clinical_anchor_date"]).days
                    if winner is not None and pd.notna(winner["clinical_anchor_date"])
                    else pd.NA
                ),
                "episode_match_method": method,
                "episode_match_ambiguous": ambiguous,
            }, record

    for patient_id, lab_date, order_name, cluster_name in zip(
        out["patient_id"], out["lab_date"], out["order_name"], out["cluster_name"]
    ):
        match, evidence = match_date(
            None if pd.isna(patient_id) else patient_id, lab_date
        )
        matches.append(match)
        if evidence:
            ambiguous_rows.append({
                "patient_id": patient_id, "lab_date": lab_date,
                "order_name": order_name, "cluster_name": cluster_name, **evidence,
            })
    match_date.cache_clear()
    columns = [
        "matched_clinical_episode_id", "matched_clinical_anchor_date",
        "days_from_clinical_anchor", "episode_match_method", "episode_match_ambiguous",
    ]
    matches_frame = pd.DataFrame(matches, columns=columns)
    return pd.concat([out.reset_index(drop=True), matches_frame], axis=1), pd.DataFrame(ambiguous_rows)


def recover_optional_episode_labs(labs: pd.DataFrame, spine: pd.DataFrame,
                                  max_days: int = OPTIONAL_LAB_MATCH_DAYS) -> pd.DataFrame:
    """Recover unassigned observations for missing patient/episode/analyte cells.

    Preserve every original match (including ambiguous records), never duplicate
    a source observation, and leave the authoritative episode spine unchanged.
    Multiple candidates may populate the same missing cell; Step 01 chooses the
    representative. Equidistant episode anchors remain unassigned.
    """
    out = labs.copy()
    if max_days < 0 or max_days > OPTIONAL_LAB_MATCH_DAYS:
        raise ValueError("Optional lab window must be between 0 and 180 days")
    if not max_days or out.empty:
        return out
    episodes = spine.copy()
    patient_source = _resolve(episodes.columns, ["patient_id", "ids__patient_record_number"])
    episodes["patient_id"] = _normalize_patient_id(episodes[patient_source])
    episodes["clinical_anchor_date"] = pd.to_datetime(
        episodes["clinical_anchor_date"], errors="coerce").dt.normalize()
    if "clinical_visit" in episodes:
        episodes = episodes.loc[episodes["clinical_visit"].eq(True)]
    episodes = episodes.dropna(subset=["clinical_anchor_date", "clinical_episode_id"])
    by_patient = {p: g for p, g in episodes.groupby("patient_id", sort=False)}

    def slug(value):
        return "" if pd.isna(value) else re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")

    def source_column(name):
        return out.get(name, pd.Series(pd.NA, index=out.index))

    def slugs(name):
        values = source_column(name)
        lookup = {value: slug(value) for value in values.dropna().unique()}
        return values.map(lookup).fillna("")

    order, cluster = slugs("order_name_original"), slugs("cluster_name_original")
    fallback = (order + "__" + cluster).where(order.ne("") & cluster.ne(""))
    canonical = source_column("canonical_analyte").astype("string")
    identities = canonical.where(canonical.notna(), fallback)
    valid = out["result_valid_for_analysis"].eq(True) & identities.notna()
    occupied = set(zip(out.loc[valid & out["matched_clinical_episode_id"].notna(), "patient_id"],
                       out.loc[valid & out["matched_clinical_episode_id"].notna(), "matched_clinical_episode_id"],
                       identities.loc[valid & out["matched_clinical_episode_id"].notna()]))
    optional = valid & out["episode_match_method"].eq("no_episode_match")
    optional &= out["matched_clinical_episode_id"].isna() & ~out["episode_match_ambiguous"].fillna(False)
    @lru_cache(maxsize=None)
    def optional_match(patient_id, date, analyte):
        pool = by_patient.get(patient_id)
        if pool is None or pd.isna(date):
            return None
        delta = (date.normalize() - pool["clinical_anchor_date"]).dt.days
        # Do not borrow records for an analyte already represented by a strict match.
        missing = ~pool["clinical_episode_id"].map(
            lambda episode: (patient_id, episode, analyte) in occupied)
        eligible = missing & delta.abs().le(max_days)
        if not eligible.any():
            return None
        nearest = delta.loc[eligible].abs()
        winners = nearest.index[nearest.eq(nearest.min())]
        if len(winners) != 1:
            return None
        winner = pool.loc[winners[0]]
        return (winner["clinical_episode_id"], winner["clinical_anchor_date"],
                int(delta.loc[winners[0]]))

    for idx, patient_id, raw_date, analyte in zip(
        out.index[optional], out.loc[optional, "patient_id"],
        out.loc[optional, "lab_date"], identities.loc[optional]
    ):
        date = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(date) or pd.isna(patient_id):
            continue
        match = optional_match(patient_id, date, analyte)
        if match is None:
            continue
        episode_id, anchor_date, distance = match
        out.at[idx, "matched_clinical_episode_id"] = episode_id
        out.at[idx, "matched_clinical_anchor_date"] = anchor_date
        out.at[idx, "days_from_clinical_anchor"] = distance
        out.at[idx, "episode_match_method"] = "extended_180d"
    optional_match.cache_clear()
    return out
