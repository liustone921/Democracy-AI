"""Emotion gaps between the Assemblée and the Sénat under the skill's section 6 variants, and their decomposition."""

from typing import NamedTuple

import pandas as pd

from .config import RESEARCH
from .db import Connection, sql_list, sql_strings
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
    name: str
    first: str
    last: str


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
PERIODS = (  # the reference periods of emotion_gap.sql
    Period("2007-2021", "2007-07-01", "2021-12-31"),
    Period("2022-2024", "2022-01-01", "2024-06-07"),
    Period("2019-2024", "2019-01-01", "2024-06-07"),
)
PERIOD_NAMES = f"[{sql_strings(p.name for p in PERIODS)}]"
FIRST_DAYS = ", ".join(f"DATE '{p.first}'" for p in PERIODS)
LAST_DAYS = ", ".join(f"DATE '{p.last}'" for p in PERIODS)
PERIOD_TABLE = f"SELECT unnest({PERIOD_NAMES}) AS period, unnest([{FIRST_DAYS}]) AS d0, unnest([{LAST_DAYS}]) AS d1"


def build_emotion_gap(con: Connection) -> pd.DataFrame:
    """emotion_gap from the reference SQL on research rows, once per selection; gap_chamber over them all."""
    parts = []
    for name, selection in SELECTIONS.items():
        sql = adapted(
            "emotion_gap",
            {
                "FROM main.speech": f"FROM (SELECT * FROM speech WHERE {RESEARCH} AND {selection.rows})",
                REFERENCE_ROWS: RESEARCH_ROWS,
                REFERENCE_SCOPE: selection.scope.replace("'", "''"),
            },
        )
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
    return con.execute(f"""WITH p AS ({PERIOD_TABLE}),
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
