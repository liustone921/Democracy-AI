"""Keyword tagger for the 10 Hi!ckathon themes: FR, EN and IT terms of the organisers' dictionary.

The team's tagger (first written for the EDA figures), with matched-term counts and ambiguity flags added;
lib/theme_cache/ keeps its first assignments, computed on clean_text, as a point of comparison.
"""

from pathlib import Path
from typing import NamedTuple

import openpyxl
import pandas as pd

from .config import RESEARCH_ROW, THEME_DICTIONARY
from .db import Connection

CACHE = Path(__file__).parent / "theme_cache"
PROCEDURE = {
    "assemblée nationale",
    "sénat",
    "senate",
    "parliament",
    "national assembly",
    "parlamento",
    "senato",
    "parlement",
    "camera dei deputati",
    "ordine del giorno",
    "ordre du jour",
    "agenda",
    "emendamenti",
}
THEMES = [
    "economie_emploi",
    "finances_publiques",
    "retraites_social",
    "immigration_asile",
    "europe_souverainete",
    "climat_energie",
    "sante_crise_sanitaire",
    "institutions_democratie",
    "international_defense",
    "numerique_ia_info",
]


class ThemeTerms(NamedTuple):
    strict: set[str]
    acronyms: set[str]  # matched case-sensitively
    polysemous: set[str]  # half weight


def terms() -> dict[str, ThemeTerms]:
    """Per theme, its dictionary terms; procedural words dropped."""
    wb = openpyxl.load_workbook(THEME_DICTIONARY, read_only=True)
    out = {}
    for theme, ws in zip(THEMES, wb.worksheets):
        strict, acro, poly = set(), set(), set()
        for r in ws.iter_rows(values_only=True):
            if not isinstance(r[0], int):
                continue
            for t in r[1:4]:
                if not t:
                    continue
                t = str(t).strip()
                if t.lower() in PROCEDURE:
                    continue
                if len(t) <= 5 and t.upper() == t and any(ch.isalpha() for ch in t):
                    acro.add(t)
                elif r[5]:
                    poly.add(t.lower())
                else:
                    strict.add(t.lower())
        out[theme] = ThemeTerms(strict, acro - poly, poly - strict)
    return out


# RE2 has no lookaround, so a match consumes the boundary after it and the next word loses its own: « budget budget »
# counted 1. Doubling every non-alphanumeric character gives each match a boundary of its own on both sides.
DOUBLED = r"regexp_replace({}, '([^\pL\pN])', '\1\1', 'g')"


def literal(word: str) -> str:
    """A term as a regex over the doubled text: letters and digits as they are, every other character twice."""
    one = {"'": "['’]", **{c: "\\" + c for c in ".+*?()[]{}|^$\\-"}}
    return "".join(c if c.isalnum() else 2 * one.get(c, c) for c in word)


def pattern(words: set[str]) -> str:
    """A SQL regex literal matching any of the words between non-alphanumeric boundaries of the doubled text."""
    alt = "|".join(literal(w) for w in sorted(words, key=len, reverse=True))
    return rf"(?:^|[^\pL\pN])(?:{alt})(?:[^\pL\pN]|$)".replace("'", "''")


def counts_sql(text: str, lowered: str) -> str:
    """Per theme, SQL counts of firm matches (strict terms, acronyms) and polysemous matches; both columns doubled."""
    cols = []
    for th, t in terms().items():
        firm = [f"len(regexp_extract_all({lowered}, '{pattern(t.strict)}'))"]
        if t.acronyms:
            firm.append(f"len(regexp_extract_all({text}, '{pattern(t.acronyms)}'))")
        cols.append(f"({' + '.join(firm)}) AS {th}_firm")
        poly = f"len(regexp_extract_all({lowered}, '{pattern(t.polysemous)}'))" if t.polysemous else "0"
        cols.append(f"{poly} AS {th}_poly")
    return ", ".join(cols)


def counts_query(source_sql: str, key: str, column: str) -> str:
    """Per row of `source_sql`, its key as k and the counts of counts_sql on its doubled text."""
    doubled = f"SELECT {key} AS k, {DOUBLED.format(column)} AS d, {DOUBLED.format(f'lower({column})')} AS ld"
    return f"SELECT k, {counts_sql('d', 'ld')} FROM ({doubled} FROM ({source_sql}))"


ADJACENT = {  # text: its finances_publiques matches, every occurrence counted
    "budget budget": 2,
    "Le budget, le budget.": 2,
    "dette publique dette publique": 2,
    "l'ISF, l'ISF": 2,
    "budgets": 0,
}


def adjacent_counts(con: Connection) -> pd.DataFrame:
    """finances_publiques matches of hand-written texts through the tagger's SQL; raises unless each one counts."""
    quoted = [t.replace("'", "''") for t in ADJACENT]
    texts = " UNION ALL ".join(f"SELECT {i} AS i, '{t}' AS t" for i, t in enumerate(quoted))
    df = con.execute(f"""SELECT finances_publiques_firm + finances_publiques_poly AS counted
        FROM ({counts_query(texts, "i", "t")}) ORDER BY k""").df()
    df.insert(0, "text", list(ADJACENT))
    df.insert(1, "expected", list(ADJACENT.values()))
    assert (df.counted == df.expected).all(), df
    return df


def assign(con: Connection, source_sql: str, key: str, column: str) -> None:
    """Writes theme_assignment (one row per text) and theme_match (one row per text and theme scoring 1 or more).

    The primary theme is 'none' under a score of 1, the first of THEMES on a tie; a tie means several themes share
    the top score; polysemous-only means the top theme rests on polysemous terms alone.
    """
    con.execute(f"CREATE OR REPLACE TEMP TABLE _theme_counts AS {counts_query(source_sql, key, column)}")
    score = {th: f"({th}_firm + 0.5 * {th}_poly)" for th in THEMES}
    top = f"greatest({', '.join(score.values())})"
    first = "CASE " + " ".join(f"WHEN {s} = {top} THEN '{th}'" for th, s in score.items()) + " END"
    poly_only = "CASE " + " ".join(f"WHEN {s} = {top} THEN {th}_firm = 0" for th, s in score.items()) + " END"
    listing = (
        "list_filter(["
        + ", ".join(f"CASE WHEN {s} >= 1 THEN '{th}' END" for th, s in score.items())
        + "], lambda x: x IS NOT NULL)"
    )
    ties = " + ".join(f"({s} = {top})::INT" for s in score.values())
    matched = " + ".join(f"{th}_firm + {th}_poly" for th in THEMES)
    con.execute(f"""CREATE OR REPLACE TABLE theme_assignment AS SELECT k AS {key},
        CASE WHEN {top} >= 1 THEN {first} ELSE 'none' END AS theme_primary, {listing} AS themes,
        ({matched})::INTEGER AS theme_terms_matched, {top} >= 1 AND ({ties}) > 1 AS theme_is_tie,
        {top} >= 1 AND {poly_only} AS theme_is_polysemous_only FROM _theme_counts""")
    per_theme = " UNION ALL ".join(
        f"""SELECT k AS {key}, '{th}' AS theme_id, ({th}_firm + {th}_poly)::INTEGER AS matched_terms,
        {s} AS theme_score FROM _theme_counts WHERE {s} >= 1"""
        for th, s in score.items()
    )
    con.execute(f"CREATE OR REPLACE TABLE theme_match AS {per_theme}")
    con.execute("DROP TABLE _theme_counts")


def tag_themes(con: Connection) -> pd.DataFrame:
    """theme_assignment and theme_match on text_spoken for every row; outcomes per chamber on research rows."""
    assign(con, "SELECT record_key, text_spoken FROM speech_spoken", "record_key", "text_spoken")
    return con.execute(f"""SELECT source, count(*) AS n_rows,
        round(100.0 * count(*) FILTER (WHERE theme_primary = 'none') / count(*), 1) AS pct_unmatched,
        round(100.0 * count(*) FILTER (WHERE theme_is_tie) / count(*), 1) AS pct_tie,
        round(100.0 * count(*) FILTER (WHERE theme_is_polysemous_only) / count(*), 1) AS pct_polysemous_only,
        round(avg(theme_terms_matched), 2) AS mean_terms_matched,
        round(avg(len(themes)) FILTER (WHERE theme_primary <> 'none'), 2) AS mean_themes_when_matched
        FROM speech_raw JOIN theme_assignment USING (record_key) WHERE {RESEARCH_ROW}
        GROUP BY source ORDER BY source""").df()


def cache_agreement(con: Connection) -> pd.DataFrame:
    """Share of rows whose primary theme on text_spoken equals the cached one on clean_text, per corpus."""
    if not (CACHE / "themes_train.parquet").exists():
        return pd.DataFrame()
    con.execute(f"""CREATE OR REPLACE TEMP TABLE _cache AS
        SELECT r.record_key, c.theme FROM speech_raw r JOIN (SELECT k, theme FROM '{CACHE}/themes_train.parquet'
            UNION ALL SELECT k, theme FROM '{CACHE}/themes_test.parquet') c ON c.k = r.id
        UNION ALL SELECT r.record_key, c.theme FROM speech_raw r JOIN '{CACHE}/themes_it.parquet' c
            ON r.corpus_role = 'italia' AND c.k - 1 = r.row_index_raw""")
    return con.execute(f"""SELECT r.corpus_role, count(*) AS n_rows,
        round(100.0 * count(*) FILTER (WHERE c.theme = t.theme_primary) / count(*), 2) AS pct_same_primary,
        count(*) FILTER (WHERE c.theme <> 'none' AND t.theme_primary = 'none') AS lost_a_theme,
        count(*) FILTER (WHERE c.theme = 'none' AND t.theme_primary <> 'none') AS gained_a_theme
        FROM speech_raw r JOIN theme_assignment t USING (record_key) JOIN _cache c USING (record_key)
        WHERE {RESEARCH_ROW} GROUP BY ALL ORDER BY ALL""").df()
