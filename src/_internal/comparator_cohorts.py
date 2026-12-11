"""Build patient membership and reference anchors from existing episode assignments."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from _internal.cohort_classification import (
    SJD_CLASS_COL,
    SJD_TARGET_CLASSES,
    sjogrens_class_tokens,
)

KEYS = ["patient_id", "clinical_episode_id"]
COMPARATOR_GROUPS = {"3": "EA Excluded", "5": "HV", "6": "RSSA", "7": "RSSU", "8": "Other"}
KNOWN_CODES = SJD_TARGET_CLASSES | COMPARATOR_GROUPS.keys()
CRITERIA = ("meets_2002", "meets_2016")
PROTOCOLS = ("11D", "15D")
TRUE_VALUES = {"true", "1", "1.0", "yes", "y", "t"}
FALSE_VALUES = {"false", "0", "0.0", "no", "n", "f"}
REFERENCE_COLUMNS = ["reference_baseline_episode_id", "reference_baseline_date"]
REQUIRED = {
    *KEYS, SJD_CLASS_COL, "clinical_visit", "episode_start_date",
    "clinical_anchor_date", "sjd_ever_1_2_4",
}


def validate_keys(frame: pd.DataFrame, keys: list[str], label: str) -> None:
    """Require nonempty, unique keys without logging their values."""
    if not set(keys).issubset(frame):
        raise ValueError(f"{label} is missing required key columns: {keys}")
    blank = frame[keys].apply(lambda column: column.astype("string").str.strip().eq(""))
    if frame[keys].isna().any().any() or blank.any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{label} contains missing or duplicate keys")


def boolean(series: pd.Series, label: str) -> pd.Series:
    """Parse explicit decisions, retaining missing values."""
    value = series.astype("string").str.strip().str.casefold()
    mapping = dict.fromkeys(TRUE_VALUES, True) | dict.fromkeys(FALSE_VALUES, False)
    invalid = value.notna() & value.ne("") & ~value.isin(mapping)
    if invalid.any():
        raise ValueError(f"{label} contains an invalid boolean decision")
    return value.map(mapping).astype("boolean")


def _tokens(values: Iterable[object]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(token for value in values for token in sjogrens_class_tokens(value)))


def _text(tokens: Iterable[str]) -> str | None:
    return " | ".join(tokens) or None


def _day(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="mixed", errors="coerce").dt.normalize()


def _historical_status(codes: tuple[str, ...]) -> str:
    if not codes:
        return "missing"
    if len(codes) > 1:
        return "conflict"
    return "single" if codes[0] in KNOWN_CODES else "unknown"


def _criteria_available(decisions: Iterable[object]) -> str:
    count = sum(pd.notna(value) for value in decisions)
    return ("unchecked", "partial", "available")[count]


def _selection(
    analytic: bool, codes: set[str], ever_sjd: bool, positive: bool,
) -> tuple[str, str, str]:
    comparators = codes & COMPARATOR_GROUPS.keys()
    if analytic:
        reason = "analytic_sjd_with_comparator_history" if comparators else "analytic_sjd"
        return "SjD", "sjd", reason

    group = "Indeterminate"
    if len(comparators) == 1 and not ever_sjd:
        group = COMPARATOR_GROUPS[next(iter(comparators))]
    # Retain every applicable reason when more than one rule requires review.
    reasons = []
    if ever_sjd:
        reasons.append("sjd_codes_outside_analytic_cohort")
    if len(comparators) > 1:
        reasons.append("multiple_comparator_categories")
    if codes - KNOWN_CODES:
        reasons.append("unknown_classification")
    if positive:
        reasons.append("documented_sjd_criteria")
    if reasons:
        return group, "review", " | ".join(reasons)
    if comparators:
        return group, "comparator", "one_comparator_category"
    return group, "no_classification", "no_documented_classification"


def _episode_history(episodes: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    history = episodes[[*KEYS, "_start", "_anchor", "_clinical", SJD_CLASS_COL]].rename(
        columns={
            "_start": "episode_start_date", "_anchor": "clinical_anchor_date",
            "_clinical": "clinical_visit", SJD_CLASS_COL: "classification_original",
        }
    )
    # The spine retains the collapsed values. Source rows also retain the exact
    # observation day, which is needed to exclude later evidence at baseline.
    source = source.merge(
        history[[*KEYS, "clinical_anchor_date"]], on=KEYS,
        how="left", validate="many_to_one",
    )
    source["collection_date"] = _day(source["collection_date"])
    on_anchor = source["collection_date"].eq(source["clinical_anchor_date"])
    source["protocol"] = source["source_protocol"].astype("string").str.strip().str.upper()
    protocols = (
        source.loc[source["protocol"].isin(PROTOCOLS)]
        .groupby(KEYS, sort=False)["protocol"].agg(lambda values: tuple(sorted(set(values))))
    )
    by_episode = source.groupby(KEYS, sort=False)[SJD_CLASS_COL].agg(_tokens)
    anchor_codes = source.loc[on_anchor].groupby(KEYS, sort=False)[SJD_CLASS_COL].agg(_tokens)
    history = history.join(by_episode.rename("_source_codes"), on=KEYS)
    history = history.join(anchor_codes.rename("_anchor_codes"), on=KEYS)
    history = history.join(protocols.rename("_protocols"), on=KEYS)
    for column in ("_source_codes", "_anchor_codes", "_protocols"):
        history[column] = history[column].map(lambda val: val if isinstance(val, tuple) else ())
    history["_codes"] = [
        tuple(dict.fromkeys((*sjogrens_class_tokens(original), *codes)))
        for original, codes in zip(history["classification_original"], history["_source_codes"])
    ]
    history["classification_normalized"] = history["_codes"].map(_text).astype("string")
    history["classification_status"] = history["_codes"].map(_historical_status)
    history["has_unknown_classification"] = history["_codes"].map(
        lambda codes: bool(set(codes) - KNOWN_CODES)
    )
    history["classification_on_anchor"] = history["_anchor_codes"].map(_text).astype("string")
    history["protocols"] = history["_protocols"].map(_text).astype("string")
    # Clean the dtype for a stable history schema, including all-missing inputs.
    history["classification_original"] = history["classification_original"].astype("string")
    return history.drop(columns="_source_codes")


def build_registry(
    spine: pd.DataFrame, source: pd.DataFrame, analytic_ids: set[object],
    criteria: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return membership, episode classification history, and a lossless comparator subset.

    The analytic IDs are determined by Step 00 inputs. The source rows carry
    existing episode keys and observed form values; no row is reassigned.
    """
    missing = REQUIRED - set(spine)
    if missing:
        raise ValueError(f"Complete spine missing required columns: {sorted(missing)}")
    validate_keys(spine, KEYS, "Complete spine")
    validate_keys(criteria, ["patient_id"], "Classification criteria")
    if set(map(tuple, source[KEYS].to_numpy())) != set(map(tuple, spine[KEYS].to_numpy())):
        raise ValueError("The source visits and complete spine cover different episode keys")
    if not analytic_ids.issubset(spine["patient_id"]):
        raise ValueError("Analytic cohort has patients absent from the complete spine")

    spine = spine.reset_index(drop=True)
    episodes = spine.assign(
        _start=_day(spine["episode_start_date"]), _anchor=_day(spine["clinical_anchor_date"]),
        _clinical=boolean(spine["clinical_visit"], "clinical_visit").fillna(False),
        _ever=boolean(spine["sjd_ever_1_2_4"], "sjd_ever_1_2_4").fillna(False),
    ).sort_values(["patient_id", "_start", "clinical_episode_id"], kind="stable")
    history = _episode_history(episodes, source)
    history["is_reference_baseline"] = False
    dated = history["clinical_visit"] & history["clinical_anchor_date"].notna()
    first = history.loc[dated].drop_duplicates("patient_id")
    history.loc[first.index, "is_reference_baseline"] = True

    # Verify Step 10's original baseline, when supplied, against its canonical
    # definition. Older snapshots can derive it directly from the same episodes.
    reference = first.set_index("patient_id")[["clinical_episode_id", "clinical_anchor_date"]]
    original = ("original_clinical_baseline_episode_id", "original_clinical_baseline_date")
    for stored, selected in zip(original, reference):
        if stored in episodes:
            expected = episodes["patient_id"].map(reference[selected])
            actual = _day(episodes[stored]) if stored == original[1] else episodes[stored]
            agrees = expected.eq(actual).fillna(False) | (expected.isna() & actual.isna())
            if not agrees.all():
                raise ValueError("Original Step 10 baseline disagrees with the complete spine")

    decisions = criteria.reindex(columns=["patient_id", *CRITERIA]).set_index("patient_id")
    decisions = decisions.apply(lambda col: boolean(col, str(col.name)))
    flag = episodes.groupby("patient_id", sort=False)["_ever"].any()
    rows = []
    for patient, visits in history.groupby("patient_id", sort=False):
        observed = [codes for codes in visits["_codes"] if codes]
        codes = tuple(dict.fromkeys(code for episode in observed for code in episode))
        known_signatures = {frozenset(episode) & KNOWN_CODES for episode in observed}
        known_signatures.discard(frozenset())
        base = visits.loc[visits["is_reference_baseline"]]
        clinical = visits.loc[visits["clinical_visit"]]
        has_base = not base.empty
        latest = clinical["clinical_anchor_date"].max()
        base_day = base["clinical_anchor_date"].iloc[0] if has_base else pd.NaT
        duration = (latest - base_day).days if has_base else None
        answers = decisions.loc[patient] if patient in decisions.index else (pd.NA, pd.NA)
        positive = any(pd.notna(value) and value for value in answers)
        availability = _criteria_available(answers)
        ever_sjd = bool(flag.at[patient] or set(codes) & SJD_TARGET_CLASSES)
        analytic = patient in analytic_ids
        group, status, reason = _selection(analytic, set(codes), ever_sjd, positive)
        rows.append({
            "patient_id": patient,
            "is_sjd_analytic_cohort": analytic,
            "sjd_ever_1_2_4": bool(flag.at[patient]),
            "sjogrens_class_patient_values": _text(codes),
            "classification_changed": len(known_signatures) > 1,
            "classification_conflict": bool(visits["classification_status"].eq("conflict").any()),
            "has_unknown_classification": bool(set(codes) - KNOWN_CODES),
            "has_comparator_history": bool(set(codes) & COMPARATOR_GROUPS.keys()),
            "cohort_group": group,
            "selection_status": status,
            "selection_reason": reason,
            "reference_baseline_episode_id": base["clinical_episode_id"].iloc[0] if has_base else None,
            "reference_baseline_date": base_day,
            "reference_baseline_reason": "first_dated_clinical_episode" if has_base else "no_dated_clinical_episode",
            "reference_baseline_classification": base["classification_on_anchor"].iloc[0] if has_base else None,
            "criteria_availability": availability,
            "criteria_discordance": bool(positive) if positive else (
                False if availability == "available" else pd.NA
            ),
            **dict(zip(CRITERIA, answers)),
            "n_episodes": len(visits),
            "n_clinical_visits": len(clinical),
            "n_dated_clinical_visits": int(clinical["clinical_anchor_date"].notna().sum()),
            "follow_up_days": duration,
            "follow_up_status": (
                "no_baseline" if not has_base else "single_clinical_visit" if len(clinical) == 1
                else "observed" if duration > 0 else "not_evaluable"
            ),
        })
    membership = pd.DataFrame(rows)
    for column in (*CRITERIA, "criteria_discordance"):
        membership[column] = membership[column].astype("boolean")
    # Positive criteria are discordant only against documented comparator history
    # outside the analytic cohort. Positive evidence still triggers review there.
    no_comparator_discordance = membership["is_sjd_analytic_cohort"] | ~membership["has_comparator_history"]
    membership.loc[no_comparator_discordance, "criteria_discordance"] = pd.NA
    membership["reference_baseline_episode_id"] = membership["reference_baseline_episode_id"].astype("string")
    membership["reference_baseline_date"] = pd.to_datetime(membership["reference_baseline_date"])
    membership["follow_up_days"] = membership["follow_up_days"].astype("Int64")
    selected = membership.loc[membership["selection_status"].eq("comparator")].set_index("patient_id")
    comparator = spine.loc[spine["patient_id"].isin(selected.index)].copy()
    for column in REFERENCE_COLUMNS:
        comparator[column] = comparator["patient_id"].map(selected[column])
    comparator["is_reference_baseline"] = comparator["clinical_episode_id"].eq(
        comparator["reference_baseline_episode_id"]
    ).fillna(False).astype(bool)
    return membership, history, comparator
