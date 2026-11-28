"""Emotion gaps between the Assemblée and the Sénat under the skill's section 6 variants, and their decomposition."""

from typing import NamedTuple

import pandas as pd

from .config import ANALYSIS_WINDOW, RESEARCH, Window
from .db import Connection, sql_list, sql_strings, write
from .ontology import adapted
from .views import EXCLUDED_PROCEDURAL

REFERENCE_SCOPE = "présidence, procédure et interjections non séparées"
REFERENCE_ROWS = "'Apprentissage et test ;"
RESEARCH_ROWS = "'Apprentissage hors dev (fit et holdout_time) ;"


class Selection(NamedTuple):
    """The speeches a gap reads, and what speech_scope says of them."""

    rows: str
    scope: str


class Period(NamedTuple):
    """A span the gaps compare over; `before` names the period an « Après moins avant » gap sets it against."""

    name: str
    label: str
    days: Window
    before: str | None = None
    contrast_label: str | None = None


SELECTIONS = {
    "all_rows": Selection("true", REFERENCE_SCOPE),
    "without_chair_formula": Selection(
        f"NOT is_video_placeholder AND procedural_category NOT IN {sql_list(EXCLUDED_PROCEDURAL)}",
        "placeholders vidéo, présidence et formules d'avis exclus",
    ),
    "substantive": Selection(
        "procedural_category = 'substantive'", "parole de fond seule : ni présidence, ni formule, ni réaction"
    ),
}
# The event periods of the team's first gaps: from the 13th legislature (July 2007) to 2021, against 2022 to 7 June
# 2024, which holds the Assemblée elected in June 2022 up to its dissolution on 9 June 2024; and 2019 to that day.
EVENTS = (
    Period("2007-2021", "juillet 2007-2021", Window("2007-07-01", "2022-01-01")),
    Period("2022-2024", "2022-7 juin 2024", Window("2022-01-01", "2024-06-08"), "2007-2021", "2022 contre avant"),
    Period("2019-2024", "2019-7 juin 2024", Window("2019-01-01", "2024-06-08")),
)
WINDOW = Period(  # the analysis window of the views, so that one gap covers exactly the rows they keep
    f"{ANALYSIS_WINDOW.start[:4]}-{ANALYSIS_WINDOW.last_day[:4]}",
    f"{ANALYSIS_WINDOW.start[:4]}-{ANALYSIS_WINDOW.last_day[:4]}, fenêtre d'analyse",
    ANALYSIS_WINDOW,
)
PERIODS = (*EVENTS, WINDOW)
PERIOD_NAMES = f"[{sql_strings(p.name for p in PERIODS)}]"


def write_periods(con: Connection) -> pd.DataFrame:
    """gap_period: one row per period of PERIODS, its days inclusive as emotion_gap.sql reads them."""
    rows = [(p.name, p.label, p.days.start, p.days.last_day, p.before, p.contrast_label) for p in PERIODS]
    columns = ["period_id", "period_label", "first_day", "last_day", "before_period", "contrast_label"]
    write(con, "_periods", pd.DataFrame(rows, columns=columns))
    con.execute("""CREATE OR REPLACE TABLE gap_period AS SELECT period_id, period_label, first_day::DATE AS first_day,
        last_day::DATE AS last_day, before_period, contrast_label FROM _periods""")
    con.execute("DROP TABLE _periods")
    return con.execute("SELECT * FROM gap_period").df()


def gap_sql(speech: str, selection: Selection) -> str:
    """The reference emotion_gap SQL over `speech`, a query of speech rows, its scope said as `selection`'s."""
    return adapted(
        "emotion_gap",
        {
            "FROM main.speech": f"FROM ({speech})",
            REFERENCE_ROWS: RESEARCH_ROWS,
            REFERENCE_SCOPE: selection.scope.replace("'", "''"),
        },
    )


def build_emotion_gap(con: Connection) -> pd.DataFrame:
    """gap_period, then emotion_gap from the reference SQL on research rows, once per selection; gap_chamber."""
    write_periods(con)
    parts = []
    for name, selection in SELECTIONS.items():
        sql = gap_sql(f"SELECT * FROM speech WHERE {RESEARCH} AND {selection.rows}", selection)
        suffix = "" if name == "all_rows" else f" REPLACE (gap_id || '-{name}' AS gap_id)"
        parts.append(f"SELECT *{suffix}, '{name}' AS speech_selection FROM ({sql})")
    con.execute(f"CREATE OR REPLACE TABLE emotion_gap AS {' UNION ALL '.join(parts)}")
    gap_chamber = adapted("gap_chamber", {"FROM main.emotion_gap": "FROM emotion_gap"})
    con.execute(f"CREATE OR REPLACE TABLE gap_chamber AS {gap_chamber}")
    return con.execute(f"""SELECT gap_label, speech_selection, round(second_side_value * 100, 3) AS senat_points,
        round(gap_value * 100, 3) AS gap_points, round(interval_low * 100, 3) AS low,
        round(interval_high * 100, 3) AS high FROM emotion_gap WHERE gap_id LIKE 'france-an-moins-senat-%-toutes-%'
        ORDER BY period_start, gap_label, list_position([{sql_strings(SELECTIONS)}], speech_selection)""").df()


def gap_decomposition(con: Connection) -> pd.DataFrame:
    """The all-rows Assemblée minus Sénat anger gap of each period and weighting, split into its two parts.

    Composition is the part due to the chambers' shares of turn types, within the part due to their rates inside each
    type; the two sum to the gap, all speech lengths together.
    """
    return con.execute(f"""WITH p AS (SELECT period_id AS period, first_day AS d0, last_day AS d1 FROM gap_period),
        a AS (SELECT p.period, s.chamber_id, s.procedural_category AS turn, count(*)::DOUBLE AS n,
            sum(s.matched_word_count)::DOUBLE AS w, sum(s.anger_share::DOUBLE) AS sn,
            sum(s.anger_share::DOUBLE * s.matched_word_count) AS sw
            FROM speech s JOIN p ON s.spoken_date BETWEEN p.d0 AND p.d1
            WHERE {RESEARCH} AND s.chamber_id IN ('assemblee', 'senat') AND s.anger_share IS NOT NULL GROUP BY ALL),
        t AS (SELECT period, chamber_id, turn, unnest(['ligne', 'mot']) AS weighting, unnest([n, w]) AS den,
            unnest([sn, sw]) AS num FROM a),
        r AS (SELECT period, chamber_id, turn, weighting, num / den AS rate,
            den / sum(den) OVER (PARTITION BY period, chamber_id, weighting) AS share FROM t),
        x AS (SELECT period, weighting, coalesce(a.share, 0) AS share_a, coalesce(s.share, 0) AS share_s,
            coalesce(a.rate, s.rate) AS rate_a, coalesce(s.rate, a.rate) AS rate_s
            FROM (SELECT * FROM r WHERE chamber_id = 'assemblee') a
            FULL JOIN (SELECT * FROM r WHERE chamber_id = 'senat') s USING (period, weighting, turn))
        SELECT period, weighting, round(100 * sum(share_a * rate_a - share_s * rate_s), 3) AS gap_points,
            round(100 * sum((share_a - share_s) * (rate_a + rate_s) / 2), 3) AS composition_points,
            round(100 * sum((rate_a - rate_s) * (share_a + share_s) / 2), 3) AS within_points
        FROM x GROUP BY period, weighting ORDER BY list_position({PERIOD_NAMES}, period), weighting""").df()


ONE_DAY = """SELECT * FROM (VALUES ('assemblee', DATE '2010-03-02', 0.02, 10, 20), ('assemblee', DATE '2010-03-02', 0.03, 12, 25),
    ('senat', DATE '2010-03-02', 0.01, 8, 30)) t(chamber_id, spoken_date, anger_share, matched_word_count, word_count)"""


def missing_intervals(con: Connection) -> pd.DataFrame:
    """Gaps without an interval per selection; raises unless a contrast on one sitting day gets none, and says why."""
    one_day = con.execute(
        f"SELECT gap_id, gap_value, interval_low, interval_note FROM ({gap_sql(ONE_DAY, SELECTIONS['all_rows'])})"
    ).df()
    assert len(one_day) and one_day.interval_low.isna().all() and one_day.interval_note.notna().all(), one_day
    return con.execute("""SELECT speech_selection, count(*) AS gaps, count(*) FILTER (WHERE interval_low IS NULL)
        AS without_interval, min(day_count) AS fewest_days FROM emotion_gap GROUP BY ALL ORDER BY ALL""").df()
