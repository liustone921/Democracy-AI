"""Section 16 of 01_clean_data.ipynb: the derived objects, built on the cleaned data.

Each object reuses its reference SQL in ../sql/ where its logic survives the cleaning; `adapted` swaps its inputs for
this database's tables, each swap checked to apply once.
"""

import re
import textwrap
from pathlib import Path

import pandas as pd

from . import breaks, features, themes
from . import text_rules as T
from .config import RESEARCH
from .db import Connection, verify, write
from .inputs import CHAMBER_ID, SPEECH_ID, load_template
from .procedural import CATEGORIES

TRANSFORMS = Path(__file__).resolve().parent.parent / "sql"
SPEAKER_ID = (
    "CASE WHEN source = 'us_congress' AND speaker_prefix IS NOT NULL THEN 'us-' || lower(regexp_replace("
    "trim(regexp_replace(speaker_prefix, '[^A-Za-z]+', ' ', 'g')), ' ', '-', 'g')) END"
)
DELIVERED_BY_FAMILY = "e.\"Family\" NOT IN ('E','I') AS is_delivered"
DELIVERED_BY_DATA = 'e."Exact column" IN (SELECT column_name FROM feature_manifest WHERE delivered) AS is_delivered'
LINKS = (  # table, column, target table
    ("speech", "chamber_id", "chamber"),
    ("chamber", "parliament_id", "parliament"),
    ("stage_direction", "speech_id", "speech"),
    ("speech_theme", "speech_id", "speech"),
    ("speech_theme", "theme_id", "theme"),
    ("speech", "sitting_id", "sitting"),
    ("speech", "speaker_id", "speaker"),
    ("record_break", "chamber_id", "chamber"),
    ("record_style_period", "chamber_id", "chamber"),
    ("gap_chamber", "chamber_id", "chamber"),
    ("gap_chamber", "gap_id", "emotion_gap"),
)
KEYS = {
    "chamber": "chamber_id",
    "parliament": "parliament_id",
    "companion_measure": "measure_id",
    "speech": "speech_id",
    "stage_direction": "direction_id",
    "theme": "theme_id",
    "sitting": "sitting_id",
    "speaker": "speaker_id",
    "record_break": "break_id",
    "record_style_period": "style_period_id",
    "emotion_gap": "gap_id",
}


def reference_sql(name: str) -> str:
    return (TRANSFORMS / f"{name}.sql").read_text(encoding="utf-8").strip()


def shown(name: str) -> str:
    """The reference transform as printed beside its table, wrapped."""
    return textwrap.fill(reference_sql(name), 118, break_long_words=False)


def adapted(name: str, swaps: dict[str, str]) -> str:
    """The reference transform with each swap applied; a swap that does not apply exactly once raises."""
    sql = reference_sql(name)
    for old, new in swaps.items():
        assert sql.count(old) == 1, f"{name}.sql: {old!r} found {sql.count(old)} times"
        sql = sql.replace(old, new)
    return sql


def build_chamber_parliament(con: Connection) -> pd.DataFrame:
    """chamber and parliament: the reference transforms over this database's chambers."""
    sources = f"WITH s AS (SELECT DISTINCT {CHAMBER_ID} AS source FROM speech_raw)"
    for name in ("chamber", "parliament"):
        sql = reference_sql(name)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS {sources} SELECT{sql.split(') SELECT', 1)[1]}")
    return con.execute("SELECT * FROM chamber JOIN parliament USING (parliament_id) ORDER BY chamber_id").df()


def build_companion_measure(con: Connection) -> pd.DataFrame:
    """companion_measure: the reference transform, is_delivered read from the data through feature_manifest."""
    con.register("_dict_en", features.dictionary_sheet(0))
    con.register("_dict_fr", features.dictionary_sheet(1))
    sql = adapted(
        "companion_measure",
        {
            "raw_features_dictionary_en_fr.english e": "_dict_en e",
            "raw_features_dictionary_en_fr.francais f": "_dict_fr f",
            DELIVERED_BY_FAMILY: DELIVERED_BY_DATA,
            "concat_ws(' — ',": "concat_ws(' ; ',",
        },
    )
    con.execute(f"CREATE OR REPLACE TABLE companion_measure AS {sql}")
    con.unregister("_dict_en")
    con.unregister("_dict_fr")
    return con.execute("""SELECT measure_family, count(*) AS measures, count(*) FILTER (WHERE is_delivered) AS delivered
        FROM companion_measure GROUP BY ALL ORDER BY ALL""").df()


def build_speech(con: Connection) -> pd.DataFrame:
    """speech: the ontology's properties computed as the reference does, on cleaned columns, plus the cleaning ones."""
    observed = ", ".join(f"r.{name}" for name in features.OBSERVED)
    con.execute(f"""CREATE OR REPLACE TABLE speech AS SELECT {SPEECH_ID} AS speech_id, date_parsed AS spoken_date,
        text_for_model AS speech_text, CAST(round(exp(log_n_words) - 1) AS BIGINT) AS word_count,
        CAST(round(exp(nrc_hit_count_log) - 1) AS BIGINT) AS matched_word_count,
        CASE WHEN round(exp(nrc_hit_count_log) - 1) > 0 THEN CAST(ctx_negative_high_arousal_fraction AS DECIMAL(38,9)) END
            AS anger_share, {CHAMBER_ID} AS chamber_id,
        CASE WHEN date_parsed IS NOT NULL THEN {CHAMBER_ID} || '-' || strftime(date_parsed, '%Y-%m-%d') END AS sitting_id,
        {SPEAKER_ID} AS speaker_id, record_key, dataset, row_index_raw, corpus_role, split,
        date_missing, date_invalid, is_video_placeholder, stage_only, procedural_category, speaker_prefix,
        text_key, validation_group_key, {observed}
        FROM speech_full r ORDER BY CASE corpus_role WHEN 'train' THEN 0 WHEN 'test' THEN 1 ELSE 2 END, row_index_raw""")
    return con.execute("""SELECT chamber_id, corpus_role, count(*) AS speeches, count(spoken_date) AS dated,
        count(anger_share) AS with_anger_share, count(speaker_id) AS with_speaker FROM speech
        GROUP BY ALL ORDER BY ALL""").df()


def reference_stage_direction(con: Connection) -> pd.DataFrame:
    """The reference stage_direction transform run on our speech texts, next to ours, per chamber and type."""
    sql = adapted(
        "stage_direction", {"FROM main.speech": "FROM speech", "x -> x IS NOT NULL": "lambda x: x IS NOT NULL"}
    )
    con.execute(f"CREATE OR REPLACE TEMP TABLE _reference_direction AS {sql}")
    return con.execute("""WITH p AS (SELECT s.chamber_id, d.marker_type, count(*) AS reference,
            count(*) FILTER (WHERE d.direction_id IN (SELECT direction_id FROM stage_direction)) AS same_id
            FROM _reference_direction d JOIN speech s USING (speech_id) GROUP BY ALL),
        o AS (SELECT s.chamber_id, d.marker_type, count(*) AS ours FROM stage_direction d JOIN speech s USING (speech_id)
            GROUP BY ALL)
        SELECT chamber_id, marker_type, coalesce(reference, 0) AS reference, coalesce(ours, 0) AS ours,
            coalesce(same_id, 0) AS reference_ids_kept FROM p FULL JOIN o USING (chamber_id, marker_type)
        ORDER BY ALL""").df()


def build_themes(con: Connection) -> pd.DataFrame:
    """theme (the reference transform over the dictionary sheets) and the speech_theme link from theme_match."""
    terms = [(th, t) for th, groups in themes.terms().items() for group in groups for t in group]
    con.register("_theme_terms", pd.DataFrame(terms, columns=["theme", "term"]))
    sql = re.sub(
        r"FROM raw_dictionnaire_thematiques_parlement\.(\w+)",
        r"FROM (SELECT * FROM _theme_terms WHERE theme = '\1')",
        reference_sql("theme"),
    )
    con.execute(f"CREATE OR REPLACE TABLE theme AS {sql}")
    con.unregister("_theme_terms")
    con.execute("""CREATE OR REPLACE TABLE speech_theme AS SELECT s.speech_id, m.theme_id, m.matched_terms,
        m.theme_id = a.theme_primary AS is_primary FROM theme_match m JOIN theme_assignment a USING (record_key)
        JOIN speech s USING (record_key) ORDER BY s.speech_id, m.theme_id""")
    return con.execute("""SELECT t.theme_id, t.theme_name, count(l.speech_id) AS linked_speeches,
        count(*) FILTER (WHERE l.is_primary) AS primary_for FROM theme t LEFT JOIN speech_theme l USING (theme_id)
        GROUP BY ALL ORDER BY linked_speeches DESC""").df()


def build_sitting_speaker(con: Connection) -> pd.DataFrame:
    """sitting (one per chamber and day of speech) and speaker (one per US prefix), both read off speech.

    Every speech keeps its sitting and speaker; their counts read research rows only, per turn and stage-direction type.
    """
    per_speech = ", ".join(f"count(*) FILTER (WHERE marker_type = '{m.type}') AS {m.count_column}" for m in T.MARKERS)
    turns = ", ".join(
        f"count(*) FILTER (WHERE {RESEARCH} AND procedural_category = '{c}') AS n_{c}" for c in CATEGORIES
    )
    stage = ", ".join(
        f"coalesce(sum(d.{m.count_column}) FILTER (WHERE {RESEARCH}), 0)::BIGINT AS {m.count_column}" for m in T.MARKERS
    )
    con.execute(f"""CREATE OR REPLACE TABLE sitting AS
        WITH d AS (SELECT record_key, {per_speech} FROM stage_direction GROUP BY record_key)
        SELECT s.sitting_id, c.chamber_name || ', ' || strftime(s.spoken_date, '%Y-%m-%d') AS sitting_label,
        s.spoken_date AS sitting_date, s.chamber_id, count(*) FILTER (WHERE {RESEARCH}) AS n_speeches, {turns}, {stage}
        FROM speech s JOIN chamber c USING (chamber_id) LEFT JOIN d USING (record_key)
        WHERE s.sitting_id IS NOT NULL GROUP BY ALL ORDER BY s.chamber_id, sitting_date""")
    con.execute(f"""CREATE OR REPLACE TABLE speaker AS SELECT speaker_id, mode(speaker_prefix) AS speaker_name,
        count(*) FILTER (WHERE {RESEARCH}) AS n_speeches FROM speech WHERE speaker_id IS NOT NULL
        GROUP BY speaker_id ORDER BY speaker_id""")
    return con.execute("""SELECT 'sitting' AS object, count(*) AS n,
        count(*) FILTER (WHERE n_speeches = 0) AS no_research_speech, round(avg(n_speeches), 1) AS mean_speeches
        FROM sitting UNION ALL SELECT 'speaker', count(*), count(*) FILTER (WHERE n_speeches = 0),
        round(avg(n_speeches), 1) FROM speaker""").df()


def build_record_breaks(con: Connection) -> pd.DataFrame:
    """record_break from the monthly change points of stage-cue rates on research rows; record_style_period from them."""
    found = breaks.detect(con, RESEARCH)
    write(con, "record_break", found)
    write(con, "record_style_period", breaks.periods(con, found, RESEARCH))
    return found


def reference_record_break(con: Connection) -> pd.DataFrame:
    """The reference hard-coded May 2013 transform, run on our speech and stage_direction tables."""
    sql = adapted(
        "record_break",
        {"FROM main.speech s LEFT JOIN main.stage_direction d": "FROM speech s LEFT JOIN stage_direction d"},
    )
    return con.execute(sql).df()[["break_id", "break_date", "marker_type", "rows_check_note"]]


def checks(con: Connection) -> pd.DataFrame:
    """Keys unique, every link resolving, every speech kept, the test in its official order."""
    load_template(con)
    out = {f"{t}.{k} unique": f"SELECT count(*) = count(DISTINCT {k}) FROM {t}" for t, k in KEYS.items()}
    for t, k, to in LINKS:
        out[f"{t}.{k} resolves"] = f"""SELECT count(*) = 0 FROM {t} WHERE {k} IS NOT NULL
            AND {k} NOT IN (SELECT {KEYS[to]} FROM {to})"""
    out["speech keeps every record"] = "SELECT count(*) = (SELECT count(*) FROM speech_raw) FROM speech"
    out["test speeches in the template's order"] = """SELECT count(*) = (SELECT count(*) FROM template)
        AND bool_and(t.id::VARCHAR = s.speech_id) FROM (SELECT speech_id, row_number() OVER (ORDER BY row_index_raw)
        AS n FROM speech WHERE corpus_role = 'test') s JOIN (SELECT id, rowid + 1 AS n FROM template) t USING (n)"""
    return verify(con, out)
