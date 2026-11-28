"""The text steps of 01_clean_data.ipynb: repairs, speaker prefixes, stage directions and video placeholders."""

import pandas as pd

from . import text_rules as T
from .config import RESEARCH_ROW
from .db import Connection, sql_list, write
from .inputs import SPEECH_ID

REPAIR_RULES = tuple(r.name for r in T.REPAIRS)
VIDEO_FORMS = {"notice_form": T.VIDEO, "parenthesized_form": T.VIDEO_PAREN}
TEXTS = "SELECT record_key, source, text_for_model FROM speech_raw JOIN speech_text USING (record_key)"


def video_form(form: str, column: str = "text_for_model") -> str:
    """SQL condition: the column is, in full and ignoring case, a video notice of this form."""
    return f"regexp_full_match({column}, '{VIDEO_FORMS[form]}', 'i')"


def normalize_texts(con: Connection) -> pd.DataFrame:
    """speech_text: text_for_model and its quality flags; text_repair: one row per changed record and rule."""
    df = con.execute("SELECT record_key, clean_text FROM speech_raw").df()
    done = [T.normalize(t) for t in df.clean_text]
    df["text_for_model"] = [t for t, _ in done]
    log = pd.DataFrame(
        [(k, rule, raw, t) for k, raw, (t, rules) in zip(df.record_key, df.clean_text, done) for rule in rules],
        columns=["record_key", "rule", "raw_text", "processed_text"],
    )
    flags = T.flags(df.clean_text, df.text_for_model)
    flags.insert(4, "mojibake_repaired", [any(r in REPAIR_RULES for r in rules) for _, rules in done])
    write(con, "speech_text", pd.concat([df[["record_key", "text_for_model"]], flags], axis=1))
    write(con, "text_repair", log)
    sums = ", ".join(f"count(*) FILTER (WHERE {c}) AS {c}" for c in flags.columns if flags[c].dtype == bool)
    return con.execute(f"""SELECT dataset, count(*) AS n_rows, {sums} FROM speech_raw JOIN speech_text USING (record_key)
        GROUP BY dataset ORDER BY dataset""").df()


def repair_examples(con: Connection, n: int = 8) -> pd.DataFrame:
    """Raw and processed context around the first change of each logged repair."""
    log = con.execute(f"""SELECT record_key, rule, raw_text, processed_text FROM text_repair
        WHERE rule IN {sql_list(REPAIR_RULES)} ORDER BY rule, record_key LIMIT {n}""").df()
    patterns = {r.name: r.pattern for r in T.REPAIRS}
    at = [patterns[rule].search(raw).start() for rule, raw in zip(log.rule, log.raw_text)]
    log["raw_context"] = [raw[max(i - 40, 0) : i + 40] for raw, i in zip(log.raw_text, at)]
    log["processed_context"] = [out[max(i - 40, 0) : i + 39] for out, i in zip(log.processed_text, at)]
    return log[["record_key", "rule", "raw_context", "processed_context"]]


def extract_speakers(con: Connection) -> pd.DataFrame:
    """speech_speaker: the speaker prefix (US names, Italian group labels), the presiding flag and text_body."""
    df = con.execute(TEXTS).df()
    out = pd.DataFrame([T.speaker(t, s) for t, s in zip(df.text_for_model, df.source)])
    out.insert(0, "record_key", df.record_key.values)
    write(con, "speech_speaker", out)
    return con.execute("""SELECT source, count(*) AS n_rows, count(speaker_prefix) AS with_prefix,
        round(100 * count(speaker_prefix) / count(*), 2) AS pct_with_prefix,
        count(*) FILTER (WHERE is_presiding_officer) AS presiding_officer,
        count(DISTINCT speaker_prefix) AS distinct_prefixes
        FROM speech_raw JOIN speech_speaker USING (record_key) GROUP BY source ORDER BY source""").df()


def extract_stage_directions(con: Connection) -> pd.DataFrame:
    """stage_direction: one row per recognized marker, keyed as the reference SQL; speech_spoken: text_spoken, stage_only.

    Markers are read on text_for_model, so passages are numbered as the reference SQL numbers them on the full text;
    text_spoken is the text without its recognized passages, then without its speaker prefix.
    """
    df = con.execute(TEXTS).df()
    markers, spoken, counts = [], [], []
    for key, source, text in zip(df.record_key, df.source, df.text_for_model):
        found, cut = T.stage_directions(text)
        markers += [(key, idx, *m) for idx, m in enumerate(found)]
        spoken.append(T.speaker(cut, source).text_body)
        counts.append(len(found))
    write(con, "_markers", pd.DataFrame(markers, columns=["record_key", "idx", *T.StageMarker._fields]))
    con.execute(f"""CREATE OR REPLACE TABLE stage_direction AS SELECT
        speech_id || '-' || passage || '-' || segment || '-' || marker_type AS direction_id, m.direction_text,
        m.marker_type, m.intensity_wording, m.extent_wording, speech_id, m.record_key, m.idx
        FROM _markers m JOIN (SELECT record_key, {SPEECH_ID} AS speech_id FROM speech_raw) USING (record_key)
        ORDER BY m.record_key, m.idx""")
    con.execute("DROP TABLE _markers")
    out = pd.DataFrame({"record_key": df.record_key, "text_spoken": spoken, "n_stage_markers": counts})
    out["stage_only"] = (out.n_stage_markers > 0) & ~out.text_spoken.str.contains(T.LETTER, regex=True)
    write(con, "speech_spoken", out)
    return con.execute("""SELECT r.source, d.marker_type, count(*) AS markers, count(DISTINCT d.record_key) AS records,
        count(d.intensity_wording) AS with_intensity, count(d.extent_wording) AS with_extent
        FROM stage_direction d JOIN speech_raw r USING (record_key) GROUP BY ALL ORDER BY ALL""").df()


def stage_rates(con: Connection) -> pd.DataFrame:
    """Per chamber and year, on research rows: rows, and markers per 1,000 rows of each type."""
    per_type = ", ".join(
        f"round(1000.0 * count(m.record_key) FILTER (WHERE m.marker_type = '{k.type}')"
        f' / count(DISTINCT r.record_key), 2) AS "{k.type}"'
        for k in T.MARKERS
    )
    return con.execute(f"""SELECT r.source, year(d.date_parsed) AS year, count(DISTINCT r.record_key) AS n_rows,
        round(100.0 * count(DISTINCT m.record_key) FILTER (WHERE m.marker_type IN {sql_list(T.REACTIONS)})
            / count(DISTINCT r.record_key), 2) AS pct_rows_with_reaction, {per_type}
        FROM speech_raw r JOIN speech_date d USING (record_key) LEFT JOIN stage_direction m USING (record_key)
        WHERE {RESEARCH_ROW} AND d.date_parsed IS NOT NULL GROUP BY ALL ORDER BY ALL""").df()


def flag_video(con: Connection) -> pd.DataFrame:
    """speech_video: is_video_placeholder, a case-insensitive full match of text_for_model on a known notice."""
    con.execute(f"""CREATE OR REPLACE TABLE speech_video AS SELECT record_key,
        {" OR ".join(video_form(f) for f in VIDEO_FORMS)} AS is_video_placeholder FROM speech_text""")
    forms = ", ".join(f"count(*) FILTER (WHERE {video_form(f, 't.text_for_model')}) AS {f}" for f in VIDEO_FORMS)
    return con.execute(f"""SELECT r.dataset, r.source, {forms},
        count(*) FILTER (WHERE v.is_video_placeholder) AS is_video_placeholder,
        count(*) FILTER (WHERE NOT v.is_video_placeholder AND t.text_for_model ILIKE '%disponible%en vid%')
            AS mentions_kept
        FROM speech_raw r JOIN speech_text t USING (record_key) JOIN speech_video v USING (record_key)
        GROUP BY ALL ORDER BY ALL""").df()
