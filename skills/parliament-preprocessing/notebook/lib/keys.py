"""Repetition keys of every record, and the overlaps they measure between corpora."""

import pandas as pd

from . import text_rules as T
from .db import Connection, write

KEYS = {  # key name: its SQL on speech_raw r JOIN speech_key k
    "raw_exact": "sha256(r.clean_text)",
    "text_key": "k.text_key",
    "validation_group_key": "k.validation_group_key",
    "broad_key": "k.broad_key",
}
KEYED = "FROM speech_raw r JOIN speech_key k USING (record_key)"


def build_keys(con: Connection) -> pd.DataFrame:
    """speech_key: text_key, validation_group_key, broad_key (SHA-256) and text_occurrence_count."""
    df = con.execute(
        "SELECT record_key, text_for_model, text_spoken FROM speech_text JOIN speech_spoken USING (record_key)"
    ).df()
    keys = pd.DataFrame(
        {
            "record_key": df.record_key,
            "text_key": [T.digest(t) for t in df.text_for_model],
            "validation_group_key": [T.digest(T.group_text(t)) for t in df.text_for_model],
            "broad_key": [T.digest(T.broad_text(t)) for t in df.text_spoken],
        }
    )
    write(con, "_keys", keys)
    con.execute("""CREATE OR REPLACE TABLE speech_key AS SELECT k.*,
        count(*) OVER (PARTITION BY r.dataset, r.source, k.text_key) AS text_occurrence_count
        FROM _keys k JOIN speech_raw r USING (record_key)""")
    con.execute("DROP TABLE _keys")
    return con.execute("""SELECT r.dataset, count(*) AS n_rows, count(DISTINCT text_key) AS text_keys,
        count(DISTINCT validation_group_key) AS validation_groups, count(DISTINCT broad_key) AS broad_keys,
        max(text_occurrence_count) AS max_occurrences FROM speech_key JOIN speech_raw r USING (record_key)
        GROUP BY ALL ORDER BY ALL""").df()


def overlap(con: Connection, left: str, right: str) -> pd.DataFrame:
    """Rows of `right` whose key appears among `left` rows, under each key; both are SQL conditions on speech_raw r."""
    rows = []
    for name, expr in KEYS.items():
        n, hit = con.execute(f"""SELECT count(*), count(*) FILTER (WHERE {expr} IN
            (SELECT {expr} {KEYED} WHERE {left})) {KEYED} WHERE {right}""").fetchone()
        rows.append((name, n, hit, round(100 * hit / n, 2)))
    return pd.DataFrame(rows, columns=["key", "rows", "rows_with_key_in_left", "pct"])


def overlap_examples(con: Connection, key: str, finer: str, n: int = 5) -> pd.DataFrame:
    """Test rows matching a train row under `key` but not under the finer key, with one matching train text."""
    return con.execute(f"""WITH k AS (SELECT r.corpus_role, r.clean_text, k.* {KEYED}),
        tr AS (SELECT {key}, any_value(clean_text) AS train_text FROM k WHERE corpus_role = 'train' GROUP BY {key})
        SELECT k.clean_text AS test_text, tr.train_text FROM k JOIN tr USING ({key})
        WHERE k.corpus_role = 'test' AND k.{finer} NOT IN (SELECT {finer} FROM k WHERE corpus_role = 'train')
        ORDER BY length(k.clean_text) DESC, k.record_key LIMIT {n}""").df()
