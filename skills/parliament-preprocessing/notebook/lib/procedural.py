"""The validated procedural detector's flags, joined to every record and spot-checked against `rules.classify`."""

import sys
from pathlib import Path

import pandas as pd

from .config import PROCEDURAL, PROCEDURAL_FLAGS
from .db import Connection, scalar, sql_list
from .inputs import record_id

# The validated detector lives beside the notebook, in scripts/procedural, and imports its ruleset by that path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "procedural"))
import rules

CATEGORIES = rules.CATEGORIES
CLASSIFIED_AGAIN = 100  # one record in 100 goes through the detector again to prove the join
FLAGS = " UNION ALL ".join(
    f"SELECT '{d}' AS dataset, key::VARCHAR AS key, category, rule_id, candidate FROM read_parquet('{PROCEDURAL / f}')"
    for d, f in PROCEDURAL_FLAGS.items()
)


def join_procedural(con: Connection) -> pd.DataFrame:
    """speech_procedural from the detector's final flags, procedural/flags_*.parquet, exactly one flag per record.

    A flag is keyed by the official id for train and test, italia-<row_index_raw> for Italy. One record in
    CLASSIFIED_AGAIN goes through rules.classify again; its category and rule must equal the joined flag.
    """
    con.execute(f"""CREATE OR REPLACE TABLE speech_procedural AS SELECT r.record_key,
        f.category AS procedural_category, f.rule_id AS procedural_rule_id, f.candidate AS procedural_candidate
        FROM speech_raw r LEFT JOIN ({FLAGS}) f ON f.dataset = r.dataset AND f.key = {record_id("italia")}""")
    n, keys, missing, unknown = con.execute(f"""SELECT count(*), count(DISTINCT record_key),
        count(*) - count(procedural_category),
        count(*) FILTER (WHERE procedural_category NOT IN {sql_list(CATEGORIES)}) FROM speech_procedural""").fetchone()
    flagged = scalar(con, f"SELECT count(*) FROM ({FLAGS})")
    assert n == keys == flagged and missing == unknown == 0, (
        f"procedural flags: {n} rows, {keys} keys, {flagged} flags, {missing} unmatched, {unknown} unknown categories"
    )
    df = con.execute(f"""SELECT r.dataset, r.source, r.clean_text, p.procedural_category, p.procedural_rule_id
        FROM speech_raw r JOIN speech_procedural p USING (record_key)
        WHERE hash(r.record_key) % {CLASSIFIED_AGAIN} = 0""").df()
    again = [rules.classify(t, s) for t, s in zip(df.clean_text, df.source)]
    df["agrees"] = [
        (v.category, v.rule_id) == (c, r if isinstance(r, str) else None)
        for v, c, r in zip(again, df.procedural_category, df.procedural_rule_id)
    ]
    assert df.agrees.all(), df[~df.agrees].head()
    records = con.execute("SELECT dataset, count(*) AS records_flagged FROM speech_raw GROUP BY dataset").df()
    return records.merge(df.groupby("dataset").agrees.agg(classified_again="size", agreeing="sum").reset_index())


def reaction_check(con: Connection) -> pd.DataFrame:
    """The flags of the commonest reactions; raises if one is marked chair or formula."""
    reactions = con.execute("""SELECT t.text_for_model, p.procedural_category, count(*) AS n_rows
        FROM speech_text t JOIN speech_procedural p USING (record_key)
        WHERE t.text_for_model IN ('Très bien !', 'C''est vrai !', 'Bravo !', 'Hear, hear.')
        GROUP BY ALL ORDER BY ALL""").df()
    assert not reactions.procedural_category.isin(["chair_procedural", "formula_opinion"]).any(), (
        "a reaction marked procedural"
    )
    return reactions
