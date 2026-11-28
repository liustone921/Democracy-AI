"""The splits: each record's split (team id lists for train, its own rule for Italy), dev_unseen and the file checks."""

import pandas as pd

from .config import ITALIA_HOLDOUT_FROM, SPLITS, Split
from .db import Connection, verify

TRAIN_SPLITS = (Split.FIT, Split.DEV, Split.HOLDOUT_TIME)  # each one an id list, splits/<split>.parquet
ITALIA_TEXT_SPLITS = (Split.FIT, Split.DEV)  # each one a text list, splits/italia_<split>.parquet


def assign_splits(con: Connection) -> pd.DataFrame:
    """speech_split: each record's split; train by the team's id lists, Italy by its own rule, test rows 'test'.

    Italy's holdout_time is every row from ITALIA_HOLDOUT_FROM, its dev the texts of splits/italia_dev.parquet.
    mark_dev_unseen adds dev_unseen, which needs the text keys.
    """
    lists = " UNION ALL ".join(
        f"SELECT id, '{s}' AS split FROM read_parquet('{SPLITS}/{s}.parquet')" for s in TRAIN_SPLITS
    )
    con.execute(f"""CREATE OR REPLACE TABLE speech_split AS SELECT r.record_key,
        CASE WHEN r.corpus_role = 'test' THEN 'test' WHEN r.corpus_role = 'train' THEN s.split
             WHEN d.date_parsed >= DATE '{ITALIA_HOLDOUT_FROM}' THEN 'holdout_time'
             WHEN r.clean_text IN (SELECT clean_text FROM read_parquet('{SPLITS}/italia_dev.parquet')) THEN 'dev'
             ELSE 'fit' END AS split
        FROM speech_raw r JOIN speech_date d USING (record_key)
        LEFT JOIN ({lists}) s ON r.corpus_role = 'train' AND s.id = r.id""")
    return con.execute("""SELECT corpus_role, split, count(*) AS n_rows FROM speech_split
        JOIN speech_raw USING (record_key) GROUP BY ALL ORDER BY ALL""").df()


def mark_dev_unseen(con: Connection) -> pd.DataFrame:
    """speech_split gains dev_unseen: a dev row whose text_key and validation_group_key never occur in its corpus's fit."""
    con.execute("""CREATE OR REPLACE TEMP TABLE _split AS SELECT s.record_key, s.split, r.corpus_role
        FROM speech_split s JOIN speech_raw r USING (record_key)""")
    con.execute("""CREATE OR REPLACE TABLE speech_split AS WITH f AS (SELECT s.corpus_role, k.text_key,
            k.validation_group_key FROM _split s JOIN speech_key k USING (record_key) WHERE s.split = 'fit')
        SELECT s.record_key, s.split, s.split = 'dev'
            AND k.text_key NOT IN (SELECT text_key FROM f WHERE f.corpus_role = s.corpus_role)
            AND k.validation_group_key NOT IN (SELECT validation_group_key FROM f WHERE f.corpus_role = s.corpus_role)
            AS dev_unseen
        FROM _split s JOIN speech_key k USING (record_key)""")
    con.execute("DROP TABLE _split")
    return con.execute("""SELECT r.corpus_role, s.split, count(*) AS n_rows, count(*) FILTER (WHERE dev_unseen)
        AS dev_unseen FROM speech_split s JOIN speech_raw r USING (record_key) GROUP BY ALL ORDER BY ALL""").df()


def split_rows(corpus_role: str, split: Split) -> str:
    return f"""FROM speech_split JOIN speech_raw USING (record_key)
        WHERE corpus_role = '{corpus_role}' AND split = '{split}'"""


def split_file_checks(con: Connection) -> pd.DataFrame:
    """Each split equals its file: train ids, Italy texts with their multiplicity; holdout files counted, never read."""
    checks = {}
    for split in TRAIN_SPLITS:
        ids = f"read_parquet('{SPLITS}/{split}.parquet')"
        checks[f"train {split} = splits/{split}.parquet ids"] = f"""SELECT count(*) = (SELECT count(*) FROM {ids})
            AND count(*) = count(*) FILTER (WHERE id IN (SELECT id FROM {ids})) {split_rows("train", split)}"""
    for split in ITALIA_TEXT_SPLITS:
        mine = f"SELECT clean_text, count(*) AS n {split_rows('italia', split)} GROUP BY 1"
        theirs = f"SELECT clean_text, count(*) AS n FROM read_parquet('{SPLITS}/italia_{split}.parquet') GROUP BY 1"
        checks[f"italia {split} = splits/italia_{split}.parquet texts"] = f"""SELECT count(*) = 0 FROM ({mine}) a
            FULL JOIN ({theirs}) b USING (clean_text) WHERE a.n IS DISTINCT FROM b.n"""
    checks["italia holdout_time count = its file"] = f"""SELECT count(*) = (SELECT count(*) FROM
        read_parquet('{SPLITS}/italia_holdout_time.parquet')) {split_rows("italia", Split.HOLDOUT_TIME)}"""
    checks["every row has one split"] = (
        "SELECT count(*) = count(split) AND count(*) = count(DISTINCT record_key) FROM speech_split"
    )
    checks["test rows split test only"] = """SELECT bool_and((corpus_role = 'test') = (split = 'test'))
        FROM speech_split JOIN speech_raw USING (record_key)"""
    return verify(con, checks)
