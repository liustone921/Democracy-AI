"""The feature dictionary, its bounds, the NRC masks and the feature manifest of 01_clean_data.ipynb."""

import re
from collections.abc import Callable
from enum import StrEnum
from typing import NamedTuple

import openpyxl
import pandas as pd

from .config import FEATURE_DICTIONARY, FIT_ROW
from .db import Connection, column_profile, write

FAMILY = {
    "A": "surface and punctuation",
    "B": "NRC VAD lexicon",
    "D": "GloVe embedding",
    "E": "word TF-IDF SVD",
    "F": "source-language cues",
    "G": "English cues",
    "H": "NRC context",
    "I": "character TF-IDF SVD",
}
NRC_FAMILIES = ("B", "H")
COMPUTED_ON = {
    "Cleaned source-language text": "source_text",
    "English text_en": "english_text",
    "English text + NRC VAD": "english_text",
    "English text + GloVe": "english_text",
    "English text_en (TRAIN-fitted)": "english_text_train_fitted",
}
ITALY_UNSUPPORTED = (
    "interruption_cue_present",
    "native_uncertainty_density",
    "native_applause_cue",
    "native_laughter_cue",
    "native_interruption_cue",
)
NO_HITS = "nrc_hit_count_log = 0"
NRC_UNMASKED = (
    "nrc_hit_count_log",
    "nrc_word_coverage",
    "ctx_emotional_word_density_first_third",
    "ctx_emotional_word_density_last_third",
    "ctx_emotional_first_last_gap",
)


class ConditionalFallback(NamedTuple):
    """With NRC hits, the feature still holds the dictionary's fallback `value` whenever `condition` holds."""

    condition: str
    value: float


CONDITIONAL_FALLBACK = {
    "ctx_arousal_mean_negative": ConditionalFallback("nrc_V_fraction_below_040 = 0", 0.5),
    "ctx_arousal_mean_positive": ConditionalFallback("nrc_V_fraction_above_060 = 0", 0.5),
    "ctx_valence_std_high_arousal": ConditionalFallback("ctx_high_arousal_fraction = 0", 0),
    "ctx_negation_scope_valence_mean": ConditionalFallback("ctx_negation_scope_hit_fraction = 0", 0.5),
    "ctx_negation_scope_arousal_mean": ConditionalFallback("ctx_negation_scope_hit_fraction = 0", 0.5),
    "ctx_intensifier_scope_magnitude_mean": ConditionalFallback("ctx_intensifier_scope_hit_fraction = 0", 0),
    "ctx_before_exclamation_arousal_mean": ConditionalFallback("en_exclamation_sentence_fraction = 0", 0.5),
    "ctx_after_question_valence_mean": ConditionalFallback("en_question_sentence_fraction = 0", 0.5),
    "ctx_valence_abs_adjacent_change": ConditionalFallback("nrc_hit_count_log < ln(3)", 0),
    "ctx_arousal_abs_adjacent_change": ConditionalFallback("nrc_hit_count_log < ln(3)", 0),
}
OBSERVED = {f"nrc_{a}_observed": f"CASE WHEN NOT ({NO_HITS}) THEN nrc_{a}_mean END" for a in "VAD"}
PUNCTUATION = re.compile(
    r"question|exclamation|ellipsis|period|comma|semicolon|colon|dash|quot|parenthesis|punctuation"
    r"|sentence|^log_n_sentences$"
)
STAGE_CUES = (
    "interruption_cue_present",
    "native_applause_cue",
    "native_laughter_cue",
    "native_interruption_cue",
    "native_bracketed_stage_density",
    "native_square_bracket_density",
)
CONTAMINATION: tuple[tuple[str, Callable[[str], object]], ...] = (  # the first reason whose test holds is kept
    ("stage_cue", STAGE_CUES.__contains__),
    ("punctuation", PUNCTUATION.search),
    ("capitalization", ("uppercase_word_fraction", "native_titlecase_word_fraction").__contains__),
    ("speaker_prefix", ("en_polite_address_density", "native_address_density").__contains__),
)
FALLBACK = re.compile(
    r"(?:fallback|default|returns?)[^.;]*?(?:0\.5|\b0\b)[^.;]*|\b0(?:\.5)? (?:if|when|with)[^.;]*"
    r"|\(0 when no match\)",
    re.IGNORECASE,
)
LEAK_R = 0.95
GAP_RATIO = 0.1


class Bounds(NamedTuple):
    low: float | None = None
    high: float | None = None


UNIT_BOUNDS: tuple[tuple[Callable[[str], bool], Bounds | None], ...] = (  # the first rule whose test holds decides
    (lambda u: "usually" in u, None),
    (lambda u: "[0,1]" in u or u.startswith(("Fraction", "Binary")), Bounds(0, 1)),
    (lambda u: "[0,0.5]" in u, Bounds(0, 0.5)),
    (lambda u: u.startswith("Per 100"), Bounds(0, 100)),
    (lambda u: u.startswith(("Log-count", "Characters", "Words /", "Tokens", "Passages")), Bounds(0)),
)


class Role(StrEnum):
    FEATURE = "feature"
    IDENTIFIER = "identifier"
    GROUPING = "grouping"
    CONTEXT = "context"
    AUDIT_FLAG = "audit_flag"
    TEXT = "text"


class ModelColumn(NamedTuple):
    """A model-view column that is not a dictionary feature."""

    column_name: str
    role: Role
    is_predictor: bool = False


META = (
    ModelColumn("record_key", Role.IDENTIFIER),
    ModelColumn("id", Role.IDENTIFIER),
    ModelColumn("dataset", Role.IDENTIFIER),
    ModelColumn("row_index_raw", Role.IDENTIFIER),
    ModelColumn("corpus_role", Role.IDENTIFIER),
    ModelColumn("split", Role.GROUPING),
    ModelColumn("dev_unseen", Role.GROUPING),
    ModelColumn("text_key", Role.GROUPING),
    ModelColumn("validation_group_key", Role.GROUPING),
    ModelColumn("text_occurrence_count", Role.GROUPING),
    ModelColumn("source", Role.CONTEXT),
    ModelColumn("date_parsed", Role.CONTEXT),
    ModelColumn("nrc_no_hits", Role.AUDIT_FLAG),
    ModelColumn("is_video_placeholder", Role.AUDIT_FLAG),
    ModelColumn("stage_only", Role.AUDIT_FLAG),
    ModelColumn("has_no_letters", Role.AUDIT_FLAG),
    ModelColumn("procedural_category", Role.AUDIT_FLAG),
    ModelColumn("text_spoken", Role.TEXT, is_predictor=True),
    # Raw text kept beside text_spoken: the organizers' scorer most likely read the transcript with its directions.
    ModelColumn("text_for_model", Role.TEXT, is_predictor=True),
    ModelColumn("speaker_prefix", Role.CONTEXT),
    ModelColumn("text_body", Role.TEXT),
)
MANIFEST_COLUMNS = [
    "position",
    "column_name",
    "role",
    "family",
    "family_name",
    "label",
    "computed_on",
    "delivered",
    "in_model_view",
    "is_predictor",
    "in_pooled_comparison",
    "italy_unsupported",
    "zero_in_sources",
    "coverage_gap_sources",
    "comparable_across_languages",
    "transcription_contaminated",
    "contamination_reason",
    "leak_prone_nrc_target",
    "r_valence_fit",
    "r_arousal_fit",
    "fallback",
    "mask_rule",
    "conditional_fallback",
    "units",
    "calculation",
]


def dictionary_sheet(index: int) -> pd.DataFrame:
    """One sheet of the organisers' feature dictionary with its own headers (0: English, 1: French)."""
    ws = openpyxl.load_workbook(FEATURE_DICTIONARY, read_only=True).worksheets[index]
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


def dictionary() -> pd.DataFrame:
    """The English sheet of the feature dictionary, one row per feature, under this notebook's column names."""
    df = dictionary_sheet(0)
    df.columns = ["position", "column_name", "family", "label", "meaning", "calculation", "resource", "units"]
    assert len(df) == 342 and df.column_name.is_unique
    return df


def delivered(con: Connection, d: pd.DataFrame) -> list[str]:
    """The dictionary features present in speech_raw, in dictionary order."""
    supplied = set(con.execute("SELECT column_name FROM (DESCRIBE speech_raw)").df().column_name)
    return [c for c in d.column_name if c in supplied]


def bounds(d: pd.DataFrame) -> dict[str, Bounds]:
    """Range each feature's dictionary unit allows, where the unit states one."""
    found = {c: next((b for test, b in UNIT_BOUNDS if test(str(u))), None) for c, u in zip(d.column_name, d.units)}
    return {c: b for c, b in found.items() if b is not None}


def mask_rule(col: str, family: str) -> str | None:
    """SQL condition under which the model views set this feature to NULL: NRC statistics on rows with no hit."""
    return NO_HITS if family in NRC_FAMILIES and col not in NRC_UNMASKED else None


def contamination(col: str) -> str | None:
    """Why a feature measures the transcript's conventions as much as the speech, if it does."""
    return next((reason for reason, test in CONTAMINATION if test(col)), None)


def coverage(con: Connection, columns: list[str]) -> pd.DataFrame:
    """feature_coverage: per feature and source, on fit rows, rows, non-zero share and mean."""
    stats = {"nonzero_share": lambda c: f'avg(("{c}" <> 0)::INT)', "mean": lambda c: f'avg("{c}")'}
    query = ("source, count(*) AS n_rows", f"FROM speech_raw WHERE {FIT_ROW} GROUP BY source")
    out = column_profile(con, columns, stats, query, ["column_name", "source", "n_rows"])
    write(con, "feature_coverage", out[["column_name", "source", "n_rows", "nonzero_share", "mean"]])
    return out


def coverage_gaps(cov: pd.DataFrame) -> pd.Series:
    """Per feature, the sources whose non-zero share is under a tenth of the other sources' median (itself 1% or more)."""
    share = cov.pivot(index="column_name", columns="source", values="nonzero_share")
    gaps = {}
    for src in share.columns:
        others = share.drop(columns=src).median(axis=1)
        gaps[src] = (share[src] < GAP_RATIO * others) & (others >= 0.01)
    flags = pd.DataFrame(gaps)
    return flags.apply(lambda row: ", ".join(src for src, gap in row.items() if gap) or None, axis=1)


def target_correlations(con: Connection, columns: list[str]) -> pd.DataFrame:
    """Pearson r of each feature with nrc_V_mean and nrc_A_mean on train fit rows with NRC hits."""
    stats = {
        "r_valence_fit": lambda c: f'corr("{c}", nrc_V_mean)',
        "r_arousal_fit": lambda c: f'corr("{c}", nrc_A_mean)',
    }
    query = ("", f"FROM speech_raw WHERE corpus_role = 'train' AND nrc_hit_count_log > 0 AND {FIT_ROW}")
    return column_profile(con, columns, stats, query, ["column_name"])


def describe(d: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """The manifest columns of each dictionary feature, read off the dictionary, the coverage and the correlations."""
    zero = cov[cov.nonzero_share == 0].groupby("column_name").source.agg(lambda s: ", ".join(sorted(s)))
    d["family_name"] = d.family.map(FAMILY)
    d["computed_on"] = d.resource.map(COMPUTED_ON)
    d["zero_in_sources"] = d.column_name.map(zero)
    d["coverage_gap_sources"] = d.column_name.map(coverage_gaps(cov))
    d["fallback"] = [m.group(0).strip() if (m := FALLBACK.search(str(c))) else None for c in d.calculation]
    d["mask_rule"] = [mask_rule(c, f) if dv else None for c, f, dv in zip(d.column_name, d.family, d.delivered)]
    d["conditional_fallback"] = d.column_name.map({c: f.condition for c, f in CONDITIONAL_FALLBACK.items()})
    d["italy_unsupported"] = d.column_name.isin(ITALY_UNSUPPORTED)
    d["in_pooled_comparison"] = d.delivered & ~d.italy_unsupported
    d["comparable_across_languages"] = d.computed_on.str.startswith("english_text")
    d["contamination_reason"] = d.column_name.map(contamination)
    d["transcription_contaminated"] = d.contamination_reason.notna()
    r = d[["r_valence_fit", "r_arousal_fit"]].abs().max(axis=1)
    d["leak_prone_nrc_target"] = d.family.isin(NRC_FAMILIES) | (r > LEAK_R)
    d["role"], d["in_model_view"], d["is_predictor"] = Role.FEATURE.value, d.delivered, d.delivered
    return d


def build_manifest(con: Connection) -> pd.DataFrame:
    """feature_manifest: the 342 dictionary features with their eligibility, then the non-feature model columns."""
    d = dictionary()
    columns = delivered(con, d)
    d["delivered"] = d.column_name.isin(columns)
    cov = coverage(con, columns)
    d = describe(d.merge(target_correlations(con, columns), on="column_name", how="left"), cov)
    meta = pd.DataFrame(
        [(m.column_name, m.role.value, m.is_predictor) for m in META], columns=["column_name", "role", "is_predictor"]
    ).assign(in_model_view=True, delivered=True)
    out = pd.concat([d, meta], ignore_index=True)[MANIFEST_COLUMNS]
    write(con, "feature_manifest", out)
    return out


def model_columns(con: Connection) -> list[str]:
    """The SQL select list of the model views: non-feature columns, then every delivered feature, masked by its rule."""
    m = con.execute("SELECT column_name, role, mask_rule FROM feature_manifest WHERE in_model_view").df()
    out = [f'"{c}"' for c in m.column_name[m.role != Role.FEATURE]]
    for c, rule in zip(m.column_name[m.role == Role.FEATURE], m.mask_rule[m.role == Role.FEATURE]):
        out.append(f'CASE WHEN {rule} THEN NULL ELSE "{c}" END AS "{c}"' if isinstance(rule, str) else f'"{c}"')
    return out


def fallback_check(con: Connection) -> pd.DataFrame:
    """For each conditional fallback, fit rows with NRC hits meeting its condition and the share holding the fallback."""
    rows = []
    for col, (rule, value) in CONDITIONAL_FALLBACK.items():
        n, same = con.execute(f"""SELECT count(*), count(*) FILTER (WHERE "{col}" = {value}) FROM speech_raw
            WHERE NOT ({NO_HITS}) AND ({rule}) AND {FIT_ROW}""").fetchone()
        rows.append((col, rule, value, n, round(100 * same / n, 2) if n else None))
    return pd.DataFrame(
        rows, columns=["column_name", "condition", "fallback_value", "rows_with_hits", "pct_at_fallback"]
    )


def pooled_checks(feats: pd.DataFrame) -> set[str]:
    """The features constant at zero in Italy, once they are the five unsupported ones and the pooled set is 209."""
    zero_in_italy = set(feats.column_name[feats.zero_in_sources.fillna("").str.contains("italia")])
    assert zero_in_italy == set(ITALY_UNSUPPORTED), zero_in_italy
    assert feats.in_pooled_comparison.sum() == 209 and not feats.loc[~feats.delivered, "in_model_view"].any()
    return zero_in_italy
